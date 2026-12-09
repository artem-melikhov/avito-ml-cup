"""Build a query-scoped collaborative cosine index and aligned ranking features.

The saved source contains only pairs requested by the frozen CatBoost/val/test
feeds. This is not a global top-K neighbour index for arbitrary future queries.
No labels or original display positions are read during feature generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from avito_data import CompetitionData
from avito_features import _ragged


FEATURE_NAMES = (
    "iknn_max", "iknn_sum", "iknn_top3_mean", "iknn_recency_sum",
    "iknn_links", "iknn_link_share", "iknn_history_empty", "iknn_item_missing",
)
ORIGINAL_FEATURE_NUMBERS = (1, 2, 3, 4, 7, 8, 13, 11)
QUERY_COLUMNS = ["feed_id", "item_id", "history__item_id"]
FORMAT_VERSION = 1


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def publish(path: Path, overwrite: bool = False) -> Iterator[Path]:
    """Publish a complete file; existing artifacts are protected by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: dict, overwrite: bool = False) -> None:
    with publish(path, overwrite) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@njit(cache=True)
def _slot(key, size):
    value = key ^ (key >> np.uint64(30))
    value *= np.uint64(0xbf58476d1ce4e5b9)
    value ^= value >> np.uint64(27)
    value *= np.uint64(0x94d049bb133111eb)
    value ^= value >> np.uint64(31)
    return np.int64(value & np.uint64(size - 1))


@njit(cache=True)
def _insert(keys, scores, counts, table_keys, table_scores, table_counts):
    mask = np.int64(len(table_keys) - 1)
    for row in range(len(keys)):
        key = keys[row]
        position = _slot(key, len(table_keys))
        while table_keys[position] != 0:
            position = (position + 1) & mask
        table_keys[position] = key
        table_scores[position] = scores[row]
        table_counts[position] = counts[row]


@njit(cache=True)
def _lookup_pair(left, right, keys, scores, counts):
    if left <= 0 or right <= 0 or left == right:
        return 0.0, 0
    key = ((np.uint64(min(left, right)) << np.uint64(32))
           | np.uint64(max(left, right)))
    position = _slot(key, len(keys))
    mask = np.int64(len(keys) - 1)
    while keys[position] != 0:
        if keys[position] == key:
            return float(scores[position]), int(counts[position])
        position = (position + 1) & mask
    return 0.0, 0


@njit(cache=True)
def _item_support(item, ids, users):
    position = np.searchsorted(ids, item)
    if position < len(ids) and ids[position] == item:
        return int(users[position])
    return 0


@dataclass(frozen=True)
class ItemKNNIndex:
    """Persistent pair lookup with source-only cosine and item marginals."""

    keys: np.ndarray
    cosine: np.ndarray
    common_users: np.ndarray
    item_ids: np.ndarray
    item_users: np.ndarray
    history_width: int
    shrinkage: float

    def save(self, path: Path, overwrite: bool = False) -> None:
        with publish(Path(path), overwrite) as temporary, temporary.open("wb") as handle:
            np.savez(
                handle, format_version=np.int32(FORMAT_VERSION), keys=self.keys,
                cosine=self.cosine, common_users=self.common_users,
                item_ids=self.item_ids, item_users=self.item_users,
                history_width=np.int32(self.history_width), shrinkage=np.float64(self.shrinkage),
            )

    @classmethod
    def load(cls, path: Path) -> ItemKNNIndex:
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["format_version"]) != FORMAT_VERSION:
                raise ValueError("Unsupported itemKNN index format")
            return cls(
                archive["keys"], archive["cosine"], archive["common_users"],
                archive["item_ids"], archive["item_users"],
                int(archive["history_width"]), float(archive["shrinkage"]),
            )


def _integers(values: np.ndarray, name: str, maximum: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if len(array) and (array.min() <= 0 or array.max() > maximum):
        raise ValueError(f"Invalid {name}")
    return array


def make_index(
    item_ids: np.ndarray,
    item_users: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    common_users: np.ndarray,
    history_width: int = 32,
    shrinkage: float = 10.0,
) -> ItemKNNIndex:
    """Construct cosine = shared_users / sqrt(users_left * users_right)."""
    if not isinstance(history_width, int) or not 1 <= history_width <= 256:
        raise ValueError("history_width must be between 1 and 256")
    if not math.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("shrinkage must be finite and nonnegative")
    limit = np.iinfo(np.int32).max
    ids = _integers(item_ids, "item IDs", limit).astype(np.int32)
    users = _integers(item_users, "item support", np.iinfo(np.uint32).max).astype(np.uint32)
    a = _integers(left, "left IDs", limit).astype(np.int32)
    b = _integers(right, "right IDs", limit).astype(np.int32)
    counts = _integers(common_users, "pair support", np.iinfo(np.uint32).max).astype(np.uint32)
    if len(ids) != len(users) or not len(a) == len(b) == len(counts):
        raise ValueError("Mismatched index arrays")
    order = np.argsort(ids)
    ids, users = ids[order], users[order]
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError("Duplicate item IDs")
    if np.any(a >= b):
        raise ValueError("Expected canonical edges with left < right")
    ai, bi = np.searchsorted(ids, a), np.searchsorted(ids, b)
    if np.any(ai >= len(ids)) or np.any(bi >= len(ids)):
        raise ValueError("Missing endpoint support")
    if np.any(ids[ai] != a) or np.any(ids[bi] != b):
        raise ValueError("Missing endpoint support")
    if np.any(counts > np.minimum(users[ai], users[bi])):
        raise ValueError("Pair support exceeds endpoint support")
    packed = (a.astype(np.uint64) << np.uint64(32)) | b.astype(np.uint64)
    ordered = np.sort(packed)
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Duplicate item pairs")
    scores = (counts.astype(np.float64)
              / np.sqrt(users[ai].astype(np.float64) * users[bi].astype(np.float64))).astype(np.float32)
    size = 8
    while size < 2 * len(packed):
        size *= 2
    keys = np.zeros(size, dtype=np.uint64)
    cosine = np.zeros(size, dtype=np.float32)
    shared = np.zeros(size, dtype=np.uint32)
    _insert(packed, scores, counts, keys, cosine, shared)
    return ItemKNNIndex(keys, cosine, shared, ids, users, history_width, float(shrinkage))


@njit(cache=True)
def _aggregate(off, items, hoff, history, keys, cosine, common_users,
               item_ids, item_users, width):
    output = np.zeros((len(items), len(FEATURE_NAMES)), dtype=np.float32)
    for row in range(len(off) - 1):
        seeds = np.empty(width, dtype=np.int32)
        ranks = np.empty(width, dtype=np.int32)
        count = 0
        for position in range(hoff[row], min(hoff[row + 1], hoff[row] + width)):
            item = history[position]
            if item <= 0:
                continue
            seen = False
            for previous in range(count):
                if seeds[previous] == item:
                    seen = True
                    break
            if not seen:
                seeds[count] = item
                ranks[count] = position - hoff[row]
                count += 1
        for position in range(off[row], off[row + 1]):
            item = items[position]
            users = _item_support(item, item_ids, item_users)
            first = second = third = total = recent = 0.0
            links = 0
            for seed in range(count):
                score, shared = _lookup_pair(item, seeds[seed], keys, cosine, common_users)
                if shared == 0:
                    continue
                links += 1
                total += score
                recent += score / (1 + ranks[seed])
                if score >= first:
                    third, second, first = second, first, score
                elif score >= second:
                    third, second = second, score
                elif score > third:
                    third = score
            output[position, 0] = first
            output[position, 1] = total
            output[position, 2] = (first + second + third) / min(3, count) if count else 0
            output[position, 3] = recent
            output[position, 4] = links
            output[position, 5] = links / count if count else 0
            output[position, 6] = int(count == 0)
            output[position, 7] = int(users == 0)
    return output


def features_for_table(table: pa.Table, index: ItemKNNIndex) -> pa.Table:
    """Return keys plus features, preserving supplied feed and candidate order."""
    offsets, items = _ragged(table["item_id"])
    history_offsets, history = _ragged(table["history__item_id"])
    matrix = _aggregate(
        offsets, items, history_offsets, history, index.keys, index.cosine,
        index.common_users, index.item_ids, index.item_users,
        index.history_width,
    )
    result = {
        "feed_id": np.repeat(table["feed_id"].to_numpy(), np.diff(offsets)).astype(np.int32),
        "item_id": items.astype(np.int32, copy=False),
    }
    result.update({name: matrix[:, column] for column, name in enumerate(FEATURE_NAMES)})
    return pa.table(result)


def verified_source(source: Path, archive: Path) -> dict:
    """Verify the frozen source artifacts and the archive shard fingerprint."""
    checksums = json.loads((source / "artifact_checksums.json").read_text())
    for relative, expected in checksums.items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source.resolve()) or sha256(path) != expected:
            raise ValueError(f"Invalid source artifact: {relative}")
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Source selection/counting is incomplete")
    with ZipFile(archive) as handle:
        members = [(x.filename, x.CRC, x.file_size, x.compress_size)
                   for x in handle.infolist()
                   if "/impressions/" in x.filename and x.filename.endswith(".parquet")]
    fingerprint = hashlib.sha256(json.dumps(sorted(members), separators=(",", ":")).encode()).hexdigest()
    if fingerprint != manifest["impression_members_fingerprint_sha256"]:
        raise ValueError("Competition archive differs from the frozen source")
    return manifest


def build_index(source: Path, manifest: dict, shrinkage: float) -> ItemKNNIndex:
    dictionary = pq.read_table(source / "item_dictionary.parquet",
                               columns=["item_id", "early_positive_user_count", "query_roles"])
    support = dictionary["early_positive_user_count"].to_numpy()
    requested = dictionary["query_roles"].to_numpy() != 0
    keep = requested & (support > 0)
    tables = [pq.read_table(path) for path in sorted((source / "item_knn_nonzero_pairs").glob("*.parquet"))]
    if not tables:
        raise ValueError("Missing source pair files")
    pairs = pa.concat_tables(tables)
    if len(pairs) != manifest["item_knn"]["requested_pairs_with_nonzero_cointeraction"]:
        raise ValueError("Source pair count mismatch")
    return make_index(
        dictionary["item_id"].to_numpy()[keep], support[keep],
        pairs["item_left"].to_numpy(), pairs["item_right"].to_numpy(),
        pairs["users_both"].to_numpy(),
        history_width=int(manifest["history"]["width"]), shrinkage=shrinkage,
    )


def query_tables(data: CompetitionData, source: Path, part: str,
                 columns: list[str] | None = None) -> Iterator[pa.Table]:
    columns = QUERY_COLUMNS if columns is None else columns
    if "feed_id" not in columns:
        raise ValueError("Query columns must include feed_id")
    if part != "catboost":
        for _, table in data.iter_shards(part, columns):
            yield table
        return
    selection = pq.read_table(source / "catboost_feeds.parquet",
                              columns=["feed_id", "shard", "row_in_shard"])
    by_shard: dict[str, list[tuple[int, int]]] = {}
    for name, row, feed in zip(selection["shard"].to_pylist(),
                               selection["row_in_shard"].to_numpy(),
                               selection["feed_id"].to_numpy()):
        by_shard.setdefault(name, []).append((int(row), int(feed)))
    for name in sorted(by_shard):
        rows = sorted(by_shard[name])
        table = data.read_shard(name, columns).take(pa.array([x[0] for x in rows]))
        if not np.array_equal(table["feed_id"].to_numpy(), np.array([x[1] for x in rows])):
            raise ValueError("Saved feed locations differ from the archive")
        yield table


def update_key_digest(digest, table: pa.Table) -> None:
    keys = np.column_stack([table[name].to_numpy() for name in ("feed_id", "item_id")])
    digest.update(keys.astype("<i4", copy=False).tobytes())


def write_features(data: CompetitionData, source: Path, output: Path, part: str,
                   index: ItemKNNIndex, manifest: dict, overwrite: bool) -> dict:
    path = output / f"{part}_features.parquet"
    expected_digest = hashlib.sha256()
    seen_feeds: set[int] = set()
    rows = linked = missing = 0
    minima = np.full(len(FEATURE_NAMES), np.inf)
    maxima = np.full(len(FEATURE_NAMES), -np.inf)
    with publish(path, overwrite) as temporary:
        writer = None
        try:
            for table in query_tables(data, source, part):
                for feed in table["feed_id"].to_numpy():
                    if int(feed) in seen_feeds:
                        raise ValueError(f"Repeated feed in {part}")
                    seen_feeds.add(int(feed))
                off, items = _ragged(table["item_id"])
                for begin, end in zip(off[:-1], off[1:]):
                    ordered = np.sort(items[begin:end])
                    if np.any(ordered[1:] == ordered[:-1]):
                        raise ValueError("Duplicate candidate within a feed")
                features = features_for_table(table, index)
                matrix = np.column_stack([features[name].to_numpy() for name in FEATURE_NAMES])
                if not np.isfinite(matrix).all() or np.any(matrix < 0):
                    raise ValueError("Nonfinite or negative itemKNN features")
                if np.any(matrix[:, 0] > 1.000001) or np.any(matrix[:, 5:] > 1):
                    raise ValueError("Invalid cosine, fraction or missing flag range")
                rows += len(features)
                linked += int(np.count_nonzero(matrix[:, FEATURE_NAMES.index("iknn_links")] > 0))
                missing += int(np.count_nonzero(matrix[:, FEATURE_NAMES.index("iknn_item_missing")]))
                minima = np.minimum(minima, matrix.min(axis=0))
                maxima = np.maximum(maxima, matrix.max(axis=0))
                # Construct expected keys independently from the generated table.
                expected_keys = pa.table({
                    "feed_id": np.repeat(table["feed_id"].to_numpy(), np.diff(off)),
                    "item_id": items,
                })
                update_key_digest(expected_digest, expected_keys)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, features.schema, compression="zstd")
                writer.write_table(features)
        finally:
            if writer is not None:
                writer.close()
        expected = manifest["queries"][part]
        if rows != expected["candidate_rows"] or len(seen_feeds) != expected["feeds"]:
            raise ValueError(f"Incomplete key coverage for {part}")
        if linked != manifest["coverage"][part]["item_knn_rows_with_nonzero_history_link"]:
            raise ValueError(f"Link coverage differs from audited counts for {part}")
        actual_digest = hashlib.sha256()
        actual_rows = 0
        for batch in pq.ParquetFile(temporary).iter_batches(columns=["feed_id", "item_id"]):
            update_key_digest(actual_digest, pa.Table.from_batches([batch]))
            actual_rows += len(batch)
        if actual_rows != rows or actual_digest.digest() != expected_digest.digest():
            raise ValueError(f"Saved keys differ from input for {part}")
    return {
        "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
        "feeds": len(seen_feeds), "rows": rows, "linked_rows": linked,
        "linked_fraction": linked / rows, "missing_item_rows": missing,
        "ordered_keys_sha256": expected_digest.hexdigest(),
        "feature_min": dict(zip(FEATURE_NAMES, minima.tolist())),
        "feature_max": dict(zip(FEATURE_NAMES, maxima.tolist())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/aux_selection_65536"))
    parser.add_argument("--output", type=Path, default=Path("runs/item_knn_65536"))
    parser.add_argument("--archive", type=Path, default=Path("competition.zip"))
    parser.add_argument("--shrinkage", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    paths = ["index.npz", "manifest.json", "REPORT.md"] + [
        f"{part}_features.parquet" for part in ("catboost", "val", "test")
    ]
    if not args.overwrite and any((args.output / name).exists() for name in paths):
        raise FileExistsError("Output exists; choose a fresh directory or --overwrite")
    manifest = verified_source(args.source, args.archive)
    index = build_index(args.source, manifest, args.shrinkage)
    index_path = args.output / "index.npz"
    index.save(index_path, args.overwrite)
    index = ItemKNNIndex.load(index_path)
    metadata = {
        "format_version": FORMAT_VERSION, "status": "building_features",
        "source": str(args.source), "source_manifest_sha256": sha256(args.source / "manifest.json"),
        "selection_sha256": manifest["selection"]["file_sha256"],
        "training_cutoff": manifest["split"]["cutoff_timestamp"],
        "history_width": index.history_width, "feature_set_version": 2,
        "retained_original_feature_numbers": list(ORIGINAL_FEATURE_NUMBERS),
        "pairs": int(np.count_nonzero(index.keys)), "hash_slots": len(index.keys),
        "supported_items": len(index.item_ids), "index_file": index_path.name,
        "index_sha256": sha256(index_path), "index_bytes": index_path.stat().st_size,
        "scope": "Only frozen CatBoost selection, val and test; no global top-K pruning.",
        "cosine": "common_users / sqrt(users_left * users_right)",
        "recency_weight": "1 / (1 + original zero-based history event position)",
        "top3_mean": "sum of top 3 similarities, including zero links, divided by min(3, distinct seeds)",
        "deduplication": "First history_width events, then unique positive item IDs; keep first event position.",
        "feature_names": list(FEATURE_NAMES), "outputs": {},
    }
    data = CompetitionData(args.archive)
    for part in ("catboost", "val", "test"):
        result = write_features(data, args.source, args.output, part, index, manifest, args.overwrite)
        metadata["outputs"][part] = result
        print(json.dumps({"part": part, "rows": result["rows"],
                          "linked_fraction": result["linked_fraction"]}), flush=True)
    metadata["status"] = "complete"
    write_json(args.output / "manifest.json", metadata, args.overwrite)
    lines = [
        "# Признаки itemKNN\n", "Индекс и признаки построены по замороженным ранним счётчикам.\n",
        f"Пар: {metadata['pairs']:,}; история: {index.history_width} событий; признаков: {len(FEATURE_NAMES)}.\n",
        "Сходство: common_users / sqrt(users_left * users_right).\n",
        "События истории сначала ограничиваются окном, затем повторные item_id объединяются с сохранением самой недавней позиции.\n",
        "Индекс ограничен заранее зарегистрированными запросами; глобальный top-K не применялся.\n",
        "## Файлы\n", "| Часть | Ленты | Строки | Есть связь |\n|---|---:|---:|---:|\n",
    ]
    for part, result in metadata["outputs"].items():
        lines.append(f"| {part} | {result['feeds']:,} | {result['rows']:,} | {result['linked_fraction']:.2%} |\n")
    lines += [
        "\nКлючи: feed_id, item_id. Все признаки float32; присоединять по обоим ключам. Меток и исходной позиции показа в файлах нет.\n",
        "## Признаки\n", *[f"- `{name}`\n" for name in FEATURE_NAMES],
        "\nДополнительно сохранены количество и доля связей, флаг отсутствия ранней опоры кандидата и флаг пустой истории.\n",
        "\nПроверены конечность признаков, временная привязка исходных счётчиков, точные ключи, отсутствие повторных кандидатов и совпадение покрытия с независимым подсчётом.\n",
    ]
    with publish(args.output / "REPORT.md", args.overwrite) as temporary:
        temporary.write_text("\n".join(lines))
    print(json.dumps({"status": "complete", "output": str(args.output),
                      "features": len(FEATURE_NAMES)}), flush=True)


if __name__ == "__main__":
    main()
