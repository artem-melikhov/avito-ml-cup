"""Prepare the three requested history-wide action shares for frozen feed sets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from avito_data import CompetitionData
from avito_features import HISTORY_TYPE_FEATURES, history_type_shares
from avito_item_knn import publish, query_tables, sha256, verified_source, write_json


def write_history_types(data: CompetitionData, source: Path, output: Path,
                        part: str, manifest: dict) -> dict:
    """Store one row per feed; join on feed_id to repeat values for candidates."""
    path = output / f"{part}_features.parquet"
    seen: set[int] = set()
    expected_digest = hashlib.sha256()
    empty = audited = 0
    minimum = np.full(3, np.inf)
    maximum = np.full(3, -np.inf)
    with publish(path) as temporary:
        writer = None
        try:
            for table in query_tables(data, source, part, columns=["feed_id", "history__event_type"]):
                feed_ids = table["feed_id"].to_numpy().astype(np.int32)
                for feed in feed_ids:
                    if int(feed) in seen:
                        raise ValueError(f"Duplicate feed in {part}")
                    seen.add(int(feed))
                shares = history_type_shares(table["history__event_type"])
                if (not np.isfinite(shares).all() or np.any(shares < 0)
                        or np.any(shares > 1) or np.any(shares.sum(axis=1) > 1.000001)):
                    raise ValueError("Invalid action-type shares")
                # Direct counting independently checks a sample of raw histories.
                sample = table["history__event_type"].slice(0, max(0, 32 - audited)).to_pylist()
                for index, events in enumerate(sample):
                    expected = [events.count(t) / len(events) if events else 0 for t in (1, 2, 3)]
                    np.testing.assert_allclose(shares[index], expected, rtol=1e-6, atol=1e-8)
                    audited += 1
                lengths = pc.list_value_length(table["history__event_type"]).to_numpy()
                empty += int(np.count_nonzero(lengths == 0))
                minimum = np.minimum(minimum, shares.min(axis=0))
                maximum = np.maximum(maximum, shares.max(axis=0))
                expected_digest.update(feed_ids.astype("<i4", copy=False).tobytes())
                result = pa.table({"feed_id": feed_ids, **{
                    name: shares[:, index] for index, name in enumerate(HISTORY_TYPE_FEATURES)}})
                if writer is None:
                    writer = pq.ParquetWriter(temporary, result.schema, compression="zstd")
                writer.write_table(result)
        finally:
            if writer is not None:
                writer.close()
        if len(seen) != manifest["queries"][part]["feeds"]:
            raise ValueError(f"Incomplete feed coverage for {part}")
        actual = pq.read_table(temporary, columns=["feed_id"])["feed_id"].to_numpy()
        if (len(actual) != len(seen)
                or hashlib.sha256(actual.astype("<i4", copy=False).tobytes()).digest() != expected_digest.digest()):
            raise ValueError("Saved feed IDs differ from source")
    return {
        "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
        "feeds": len(seen), "empty_histories": empty, "audited_histories": audited,
        "candidate_rows_after_join": manifest["queries"][part]["candidate_rows"],
        "min": dict(zip(HISTORY_TYPE_FEATURES, minimum.tolist())),
        "max": dict(zip(HISTORY_TYPE_FEATURES, maximum.tolist())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/aux_selection_65536"))
    parser.add_argument("--output", type=Path, default=Path("runs/history_types_65536"))
    parser.add_argument("--archive", type=Path, default=Path("competition.zip"))
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    paths = ["manifest.json", "REPORT.md"] + [f"{p}_features.parquet" for p in ("catboost", "val", "test")]
    if any((args.output / name).exists() for name in paths):
        raise FileExistsError("Output exists; choose a fresh directory")
    manifest = verified_source(args.source, args.archive)
    data = CompetitionData(args.archive)
    report = {
        "status": "building", "source_manifest_sha256": sha256(args.source / "manifest.json"),
        "selection_sha256": manifest["selection"]["file_sha256"],
        "feature_names": list(HISTORY_TYPE_FEATURES), "join_keys": ["feed_id"],
        "definition": "count(history__event_type == t) / number of all supplied history events, t in {1,2,3}",
        "history_window": "All supplied events, up to 256; no deduplication or truncation to 32.",
        "empty_history": "All three shares are zero.",
        "other_codes": "Types outside 1,2,3, including unknown code 0, remain in the denominator.",
        "labels_read": False, "outputs": {},
    }
    for part in ("catboost", "val", "test"):
        info = write_history_types(data, args.source, args.output, part, manifest)
        report["outputs"][part] = info
        print(json.dumps({"part": part, "feeds": info["feeds"]}), flush=True)
    report["status"] = "complete"
    write_json(args.output / "manifest.json", report)
    lines = [
        "# Доли типов действий во всей истории\n",
        "Три признака: hist_event_type1_share, hist_event_type2_share, hist_event_type3_share.\n",
        "Каждый равен числу событий соответствующего типа, делённому на число всех событий предоставленной истории. Повторы и остальные типы, включая код 0, остаются в знаменателе. Используется вся история до 256 событий. Для пустой истории все значения нулевые.\n",
        "Пример [1, 2, 1, 3, 4] даёт 0.4, 0.2, 0.2.\n",
        "Файлы содержат одну строку на ленту. Присоединять по feed_id: значения одинаковы для всех кандидатов ленты.\n",
        "Это общие доли типов событий, а не имеющиеся доли категории кандидата внутри каждого типа.\n",
        "В стандартном генераторе avito_rank.py новые колонки включаются флагом --history-types для prepare и train. Старые схемы сохранены по умолчанию.\n",
        "| Часть | Ленты | Строк кандидатов после присоединения |\n|---|---:|---:|\n",
    ]
    for part, info in report["outputs"].items():
        lines.append(f"| {part} | {info['feeds']:,} | {info['candidate_rows_after_join']:,} |\n")
    with publish(args.output / "REPORT.md") as temporary:
        temporary.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
