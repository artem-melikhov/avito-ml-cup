"""Train the 51-feature CatBoost on a seeded subset of the frozen late feeds."""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from numba import njit
from threadpoolctl import threadpool_limits

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_features import HISTORY_TYPE_FEATURES, _ragged, build_features, feature_names, required_columns
from avito_item_knn import FEATURE_NAMES as KNN_FEATURES
from avito_item_knn import publish, query_tables, sha256, verified_source, write_json
from avito_prior import FEATURE_NAMES as PRIOR_FEATURES
from avito_rank import CUTOFF, META, labeled_predictions, make_pool, summarize


KEYS = ["feed_id", "item_id"]
BASE_FEATURES = feature_names("context")
EXCLUDED_FEATURES = {"hist_item_count", "hist_item_last_rank", "iknn_history_empty"}
FEATURES = [name for name in (
    BASE_FEATURES + list(PRIOR_FEATURES) + list(KNN_FEATURES) + list(HISTORY_TYPE_FEATURES)
) if name not in EXCLUDED_FEATURES]
# Frozen QuerySoftMax recipe, also used by the current 66-feature baseline.
# Import avito_catboost_current for its full feature list and accepted reference.
PARAMETERS = dict(
    iterations=175, learning_rate=0.16, depth=6, l2_leaf_reg=5,
    loss_function="QuerySoftMax", eval_metric="NDCG:type=Base",
    thread_count=6, random_seed=666, max_ctr_complexity=1,
    one_hot_max_size=64, allow_writing_files=False, boosting_type="Plain", task_type="CPU",
)


def select_feeds(parent: pa.Table, count: int, seed: int) -> pa.Table:
    """Uniform whole-feed subset, independent of labels and parent row order."""
    if not 0 < count <= len(parent):
        raise ValueError("Invalid feed budget")
    ids = parent["feed_id"].to_numpy()
    order = np.argsort(ids)
    if np.any(ids[order][1:] == ids[order][:-1]):
        raise ValueError("Parent selection contains duplicate feeds")
    chosen = order[np.random.default_rng(seed).choice(len(order), count, replace=False)]
    times = parent["timestamp"].to_numpy()
    chosen = chosen[np.lexsort((ids[chosen], times[chosen]))]
    return parent.take(pa.array(chosen))


@njit(cache=True)
def _accumulate(ids, categories, labels, lookup, shows, positives, cat_shows, cat_pos):
    for row in range(len(ids)):
        category = categories[row]
        cat_shows[category] += 1
        cat_pos[category] += int(labels[row] > 0)
        item = ids[row]
        if 0 < item < len(lookup):
            address = lookup[item]
            if address >= 0:
                shows[address] += 1
                positives[address] += int(labels[row] > 0)


@dataclass
class FrozenPriors:
    item_ids: np.ndarray
    shows: np.ndarray
    positives: np.ndarray
    category_shows: np.ndarray
    category_positives: np.ndarray
    total_shows: int
    total_positives: int
    source_feeds: int
    cutoff: int

    def score(self, items: np.ndarray, categories: np.ndarray) -> np.ndarray:
        categories = np.asarray(categories, dtype=np.int64)
        if np.any(categories < 0) or np.any(categories >= len(self.category_shows)):
            raise ValueError("Unexpected category ID")
        items = np.asarray(items)
        address = np.searchsorted(self.item_ids, items)
        found = address < len(self.item_ids)
        found[found] &= self.item_ids[address[found]] == items[found]
        shows = np.zeros(len(items), dtype=np.float64)
        positives = np.zeros_like(shows)
        shows[found] = self.shows[address[found]]
        positives[found] = self.positives[address[found]]
        base = self.total_positives / self.total_shows if self.total_shows else 0.0
        category_count = self.category_shows[categories]
        category_rate = (self.category_positives[categories] + 100 * base) / (category_count + 100)
        item_rate = (positives + 20 * category_rate) / (shows + 20)
        return np.column_stack((np.log1p(shows), item_rate,
                                np.log1p(category_count), category_rate)).astype(np.float32)

    def save(self, path: Path) -> None:
        with publish(path) as temporary, temporary.open("wb") as handle:
            np.savez_compressed(handle, **vars(self))

    @classmethod
    def load(cls, path: Path) -> FrozenPriors:
        with np.load(path, allow_pickle=False) as archive:
            values = {name: archive[name] for name in archive.files}
        for name in ("total_shows", "total_positives", "source_feeds", "cutoff"):
            values[name] = int(values[name])
        return cls(**values)


def fit_frozen_priors(data, item_ids: np.ndarray, cutoff: int) -> FrozenPriors:
    """Use all early impressions; never use any label at/after the cutoff."""
    ids = np.asarray(item_ids, dtype=np.int32)
    if not len(ids) or np.any(ids <= 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Prior IDs must be positive, unique and sorted")
    lookup = np.full(int(ids[-1]) + 1, -1, dtype=np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    shows = np.zeros(len(ids), dtype=np.uint32)
    positives = np.zeros_like(shows)
    category_shows = np.zeros(54, dtype=np.int64)
    category_pos = np.zeros_like(category_shows)
    total_shows = total_pos = feeds = 0
    columns = ["timestamp", "item_id", "category_id", "target"]
    for number, (_, table) in enumerate(data.iter_shards("train", columns), 1):
        table = table.filter(pa.array(table["timestamp"].to_numpy() < cutoff))
        _, items = _ragged(table["item_id"])
        _, cats = _ragged(table["category_id"])
        _, labels = _ragged(table["target"])
        if len(cats) and (cats.min() < 0 or cats.max() >= 54):
            raise ValueError("Unexpected category ID")
        if np.any((labels != 0) & (labels != 1)):
            raise ValueError("Nonbinary training labels")
        _accumulate(items, cats, labels, lookup, shows, positives, category_shows, category_pos)
        total_shows += len(items)
        total_pos += int(np.count_nonzero(labels))
        feeds += len(table)
        if number % 64 == 0:
            print(json.dumps({"stage": "early_priors", "shards": number, "feeds": feeds}), flush=True)
    # Unknown category falls back to the population rate, including its impressions.
    category_shows[0] = category_pos[0] = 0
    return FrozenPriors(ids, shows, positives, category_shows, category_pos,
                        total_shows, total_pos, feeds, cutoff)


def attach_features(base: pl.DataFrame, knn: pl.DataFrame, types: pl.DataFrame,
                    prior: FrozenPriors) -> pl.DataFrame:
    """Exact keyed joins; do not silently impute missing auxiliary rows."""
    scores = prior.score(base["item_id"].to_numpy(), base["category_id"].to_numpy())
    frame = base.with_columns(*[pl.Series(name, scores[:, i]) for i, name in enumerate(PRIOR_FEATURES)])
    frame = frame.join(knn.select(KEYS + list(KNN_FEATURES)), on=KEYS, how="left", validate="1:1")
    frame = frame.join(types.select(["feed_id", *HISTORY_TYPE_FEATURES]),
                       on="feed_id", how="left", validate="m:1")
    if any(frame.select(FEATURES).null_count().row(0)):
        raise ValueError("missing feature values after auxiliary joins")
    if len(frame) != len(base):
        raise ValueError("Feature joins changed candidate count")
    return frame.select(META + ["target"] + FEATURES).with_columns(
        pl.col("category_id").cast(pl.Int16),
        *[pl.col(name).cast(pl.Float32) for name in FEATURES if name != "category_id"],
    ).sort(KEYS)


def _verify_blocks(parent: Path, knn: Path, types: Path) -> tuple[dict, dict]:
    expected = sha256(parent / "catboost_feeds.parquet")
    manifests = []
    for root, names in [(knn, list(KNN_FEATURES)), (types, list(HISTORY_TYPE_FEATURES))]:
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["selection_sha256"] != expected:
            raise ValueError("Auxiliary block uses a different parent selection")
        if manifest["feature_names"] != names:
            raise ValueError("Unexpected auxiliary feature set")
        for part in ("catboost", "val"):
            info = manifest["outputs"][part]
            if sha256(root / info["file"]) != info["sha256"]:
                raise ValueError("Auxiliary block checksum mismatch")
        manifests.append(manifest)
    return manifests[0], manifests[1]


def prepare(args) -> None:
    started = time.monotonic()
    source_manifest = verified_source(args.parent, args.archive)
    _verify_blocks(args.parent, args.knn, args.types)
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Run already exists; choose a fresh output directory")
    parent = pq.read_table(args.parent / "catboost_feeds.parquet")
    selected = select_feeds(parent, args.feeds, args.seed)
    cutoff = source_manifest["split"]["cutoff_timestamp"]
    if np.any(selected["timestamp"].to_numpy() < cutoff):
        raise ValueError("Selected feed precedes the auxiliary cutoff")
    args.output.mkdir(parents=True, exist_ok=True)
    with publish(args.output / "catboost_feeds.parquet") as temporary:
        pq.write_table(selected, temporary, compression="zstd")
    run = {
        "status": "preparing", "seed": args.seed, "train_feeds": len(selected),
        "train_rows": int(selected["candidate_count"].to_numpy().sum()),
        "features": FEATURES, "parent": str(args.parent),
        "parent_selection_sha256": sha256(args.parent / "catboost_feeds.parquet"),
        "selection_sha256": sha256(args.output / "catboost_feeds.parquet"),
        "auxiliary_cutoff": cutoff,
        "prior_policy": "One frozen snapshot from all impressions with timestamp < auxiliary_cutoff; same snapshot for train/val/test.",
        "source_manifest_sha256": sha256(args.parent / "manifest.json"),
        "knn_manifest_sha256": sha256(args.knn / "manifest.json"),
        "history_types_manifest_sha256": sha256(args.types / "manifest.json"),
    }
    write_json(args.output / "manifest.json", run)
    print(json.dumps({"stage": "selection", "feeds": run["train_feeds"], "rows": run["train_rows"]}), flush=True)
    dictionary = pq.read_table(args.parent / "item_dictionary.parquet", columns=["item_id", "query_roles"])
    wanted = dictionary["item_id"].to_numpy()[(dictionary["query_roles"].to_numpy() & 21) != 0]
    data = CompetitionData(args.archive)
    prior = fit_frozen_priors(data, wanted, cutoff)
    if prior.source_feeds != source_manifest["split"]["early_auxiliary_feeds"]:
        raise ValueError("Incorrect prior source window")
    prior.save(args.output / "early_prior.npz")
    run["prior_source"] = {"feeds": prior.source_feeds, "shows": prior.total_shows,
                            "positives": prior.total_positives, "requested_items": len(prior.item_ids)}
    del dictionary, wanted
    print(json.dumps({"stage": "compact_embeddings", "seconds": time.monotonic()-started}), flush=True)
    bank = data.embeddings("train")
    index_columns = ["feed_id", "item_id__embedding_idx", "history__item_id__embedding_idx"]
    compact = compact_embeddings(bank, query_tables(data, args.output, "catboost", index_columns))
    print(json.dumps({"stage": "embeddings_ready", "seconds": time.monotonic()-started}), flush=True)
    scratch = args.output / ".scratch"
    scratch.mkdir()
    base_path = scratch / "train_base.parquet"
    columns = list(dict.fromkeys(META + ["target"] + required_columns("context")))
    count_feeds = count_rows = 0
    with publish(base_path) as temporary:
        writer = None
        try:
            for table in query_tables(data, args.output, "catboost", columns):
                for batch in table.to_batches(max_chunksize=128):
                    off, items = _ragged(batch["item_id"])
                    sizes = np.diff(off)
                    matrix, names = build_features(batch, compact, "context")
                    values = {name: np.repeat(batch[name].to_numpy(), sizes)
                              for name in ("feed_id", "user_id", "timestamp")}
                    values["item_id"] = items
                    values["target"] = _ragged(batch["target"])[1]
                    values.update({name: matrix[:, i] for i, name in enumerate(names)})
                    values["category_id"] = values["category_id"].astype(np.int16)
                    result = pa.table(values)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, result.schema, compression="zstd")
                    writer.write_table(result)
                    count_feeds += len(batch)
                    count_rows += len(result)
                if count_feeds // 4096 != (count_feeds-len(table)) // 4096:
                    print(json.dumps({"stage": "train_base", "feeds": count_feeds,
                                      "rows": count_rows, "seconds": time.monotonic()-started}), flush=True)
        finally:
            if writer:
                writer.close()
    del compact, bank, data
    gc.collect()
    if count_feeds != args.feeds or count_rows != run["train_rows"]:
        raise ValueError("Prepared training rows differ from selected feeds")
    selected_ids = selected["feed_id"].to_pylist()
    knn = pl.read_parquet(args.knn / "catboost_features.parquet").filter(pl.col("feed_id").is_in(selected_ids))
    types = pl.read_parquet(args.types / "catboost_features.parquet")
    frame = attach_features(pl.read_parquet(base_path), knn, types, prior)
    with publish(args.output / "train.parquet") as temporary:
        frame.write_parquet(temporary, compression="zstd")
    del frame, knn, types
    base_path.unlink()
    scratch.rmdir()
    gc.collect()
    base = pl.concat([pl.read_parquet(args.cache / f"{part}_fullprior.parquet",
                                    columns=META + ["target"] + BASE_FEATURES)
                      for part in ("dev", "holdout")])
    validation = attach_features(base, pl.read_parquet(args.knn / "val_features.parquet"),
                                 pl.read_parquet(args.types / "val_features.parquet"), prior)
    expected_val = source_manifest["queries"]["val"]
    if len(validation) != expected_val["candidate_rows"] or validation["feed_id"].n_unique() != expected_val["feeds"]:
        raise ValueError("Validation cache does not match the frozen val keys")
    with publish(args.output / "val.parquet") as temporary:
        validation.write_parquet(temporary, compression="zstd")
    run["datasets"] = {name: {"file": f"{name}.parquet", "sha256": sha256(args.output / f"{name}.parquet"),
                               "rows": pq.ParquetFile(args.output / f"{name}.parquet").metadata.num_rows}
                       for name in ("train", "val")}
    run["preparation_seconds"] = round(time.monotonic()-started, 2)
    run["status"] = "prepared"
    write_json(args.output / "manifest.json", run, overwrite=True)
    print(json.dumps({"stage": "prepared", "rows": count_rows, "features": len(FEATURES),
                      "seconds": run["preparation_seconds"]}), flush=True)


def train(args) -> None:
    manifest_path = args.output / "manifest.json"
    run = json.loads(manifest_path.read_text())
    if run["status"] != "prepared" or run["features"] != FEATURES:
        raise ValueError("Run is not ready to train")
    for info in run["datasets"].values():
        if sha256(args.output / info["file"]) != info["sha256"]:
            raise ValueError("Prepared dataset checksum mismatch")
    started = time.monotonic()
    training = pq.read_table(args.output / "train.parquet", columns=FEATURES + ["feed_id", "target"])
    if len(training) != run["train_rows"]:
        raise ValueError("Training row count mismatch")
    train_pool = make_pool(training, FEATURES, labels=True)
    del training
    validation = pl.read_parquet(args.output / "val.parquet")
    dev = validation.filter(pl.col("timestamp") < CUTOFF)
    holdout = validation.filter(pl.col("timestamp") >= CUTOFF)
    if dev["feed_id"].n_unique() != 7543 or holdout["feed_id"].n_unique() != 6880:
        raise ValueError("Unexpected validation periods")
    dev_pool = make_pool(dev.to_arrow(), FEATURES, labels=True)
    params = {**PARAMETERS, "random_seed": run["seed"], "iterations": args.iterations}
    model = CatBoostRanker(**params)
    print(json.dumps({"stage": "fit", "train_feeds": run["train_feeds"], "train_rows": run["train_rows"],
                      "features": len(FEATURES), "parameters": params}), flush=True)
    model.fit(train_pool, eval_set=dev_pool, early_stopping_rounds=32, use_best_model=True, verbose=25)
    del train_pool, dev_pool
    gc.collect()
    with publish(args.output / "model.cbm") as temporary:
        model.save_model(str(temporary))
    scores = model.predict(make_pool(validation.to_arrow(), FEATURES), thread_count=6)
    predictions = labeled_predictions(validation.to_arrow(), scores)
    with publish(args.output / "val_scores.parquet") as temporary:
        predictions.write_parquet(temporary)
    metrics = {"dev": summarize(predictions.filter(pl.col("timestamp") < CUTOFF)),
               "holdout": summarize(predictions.filter(pl.col("timestamp") >= CUTOFF)),
               "all_val": summarize(predictions)}
    report = {"train_feeds": run["train_feeds"], "train_rows": run["train_rows"],
              "features": FEATURES, "parameters": params, "trees": model.tree_count_,
              "best_iteration": model.get_best_iteration(), "metrics": metrics,
              "training_and_evaluation_seconds": round(time.monotonic()-started, 2),
              "preparation_seconds": run["preparation_seconds"],
              "selection_sha256": run["selection_sha256"], "prior_source": run["prior_source"]}
    write_json(args.output / "metrics.json", report)
    importance = model.get_feature_importance(type="PredictionValuesChange", thread_count=6)
    write_json(args.output / "feature_importance.json", {
        "type": "PredictionValuesChange",
        "values": dict(sorted(zip(FEATURES, importance.tolist()), key=lambda pair: pair[1], reverse=True)),
    })
    run["status"] = "complete"
    run["model_sha256"] = sha256(args.output / "model.cbm")
    run["scores_sha256"] = sha256(args.output / "val_scores.parquet")
    write_json(manifest_path, run, overwrite=True)
    text = [f"# CatBoost: {run['train_feeds']:,} лент, {len(FEATURES)} признаков\n",
            f"Обучено на {run['train_feeds']:,} лентах и {run['train_rows']:,} строках. Seed: {run['seed']}. Деревьев: {model.tree_count_}.\n",
            "Выборка — случайное подмножество зафиксированных 65 536 поздних лент. Все кандидаты выбранных лент сохранены.\n",
            f"{len(FEATURES)} признак: {sum(name in FEATURES for name in BASE_FEATURES)} базовых, 4 статистических, {sum(name in FEATURES for name in KNN_FEATURES)} признаков item_knn, 3 общие доли типов действий. Статистика показов заморожена на раннем блоке; поздние обучающие метки в неё не входят.\n",
            "Ранняя val использовалась для early stopping; поздняя — только для итоговой оценки.\n",
            "| Период | Ленты | NDCG | NDCG@10 | NDCG@30 |\n|---|---:|---:|---:|---:|\n"]
    for part, result in metrics.items():
        metric = result["all"]
        text.append(f"| {part} | {metric['feeds']:,} | {metric['ndcg']:.6f} | {metric['ndcg_at_10']:.6f} | {metric['ndcg_at_30']:.6f} |\n")
    with publish(args.output / "REPORT.md") as temporary:
        temporary.write_text("\n".join(text))
    print(json.dumps({"stage": "complete", "trees": model.tree_count_,
                      "metrics": {key: value["all"] for key, value in metrics.items()},
                      "seconds": report["training_and_evaluation_seconds"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "train", "all"], default="all")
    parser.add_argument("--parent", type=Path, default=Path("runs/aux_selection_65536"))
    parser.add_argument("--knn", type=Path, default=Path("runs/item_knn_65536"))
    parser.add_argument("--types", type=Path, default=Path("runs/history_types_65536"))
    parser.add_argument("--output", type=Path, default=Path("runs/catboost_32256_51"))
    parser.add_argument("--archive", type=Path, default=Path("competition.zip"))
    parser.add_argument("--cache", type=Path, default=Path(".avito_cache"))
    parser.add_argument("--feeds", type=int, default=32256)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--iterations", type=int, default=175)
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=1):
        if args.stage in {"prepare", "all"}:
            prepare(args)
        if args.stage in {"train", "all"}:
            train(args)


if __name__ == "__main__":
    main()
