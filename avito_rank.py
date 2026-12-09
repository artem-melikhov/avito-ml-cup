"""Prepare complete feeds from the archive, train a CPU CatBoost ranker, predict."""
import argparse
import json
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_eval import per_feed_ndcg, summarize_metrics, validate_submission
from avito_features import build_features, feature_names, required_columns


FEATURE_GROUPS = ("baseline", "history", "semantic", "context")
META = ["feed_id", "item_id", "user_id", "timestamp"]
MOSCOW = timezone(timedelta(hours=3))
CUTOFF = int(datetime(2026, 9, 24, tzinfo=MOSCOW).timestamp())


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    handle.close()
    temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def select_shards(names, split, budget, seed):
    if split != "train" or not budget:
        return [(name, None) for name in names]
    # Random shards spread reads across the corpus; sample complete rows inside
    # each shard. Shards contain interleaved dates. Large budgets use all shards.
    count = min(len(names), budget, max(16, (budget + 1999) // 2000))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(names), size=count, replace=False))
    return [(names[int(index)], budget // count + int(i < budget % count))
            for i, index in enumerate(chosen)]


def selected_tables(data, plan, seed, part, columns):
    rng = np.random.default_rng(seed + 1)
    for name, count in plan:
        table = data.read_shard(name, columns)
        if part in ("dev", "holdout"):
            times = table["timestamp"].to_numpy()
            table = table.filter(pa.array(times < CUTOFF if part == "dev" else times >= CUTOFF))
        if count is not None and len(table) > count:
            table = table.take(np.sort(rng.choice(len(table), count, replace=False)))
        yield table


def flat_list(column):
    return column.flatten().to_numpy(zero_copy_only=False)


def prepare(args):
    data = CompetitionData(args.archive, args.cache)
    split = "val" if args.part in ("dev", "holdout") else args.part
    embeddings = data.embeddings(split)
    history_types = getattr(args, "history_types", False)
    cols = list(dict.fromkeys(META + required_columns(args.features, include_history_types=history_types)
                             + ([] if split == "test" else ["target"])))
    plan = select_shards(data.shards(split), split, args.feeds, args.seed)
    if args.prior:
        from avito_prior import TemporalPrior
        prior = TemporalPrior.load(args.prior)
    else:
        prior = None
    started = time.monotonic()
    if args.compact and args.part == "train" and args.feeds:
        from avito_compact import compact_embeddings
        index_cols = [c for c in cols if c.endswith("__embedding_idx")]
        index_tables = selected_tables(data, plan, args.seed, args.part, index_cols)
        embeddings = compact_embeddings(embeddings, index_tables)
        print(f"Training embedding lookup prepared in {time.monotonic()-started:.1f}s", flush=True)
    feeds = rows = 0
    dates = {}
    with atomic_output(args.output) as temporary:
        writer = None
        try:
            for table in selected_tables(data, plan, args.seed, args.part, cols):
                for batch in table.to_batches(max_chunksize=128):
                    if not len(batch):
                        continue
                    times = batch["timestamp"].to_numpy()
                    days, counts = np.unique((times.astype("int64") + 10800) // 86400, return_counts=True)
                    for day, count in zip(days, counts):
                        key = str(np.datetime64(int(day), "D"))
                        dates[key] = dates.get(key, 0) + int(count)
                    lengths = np.diff(batch["item_id"].offsets.to_numpy())
                    keys = {k: np.repeat(batch[k].to_numpy(), lengths)
                            for k in ["feed_id", "user_id", "timestamp"]}
                    keys["item_id"] = flat_list(batch["item_id"])
                    if split != "test":
                        keys["target"] = flat_list(batch["target"])
                    matrix, names = build_features(
                        batch, embeddings, args.features, include_history_types=history_types)
                    keys.update({k: matrix[:, j] for j, k in enumerate(names)})
                    keys["category_id"] = keys["category_id"].astype(np.int16)
                    if prior is not None:
                        extras = prior.features(batch, split)
                        keys.update({k: extras[:, j] for j, k in enumerate(prior.feature_names)})
                    result = pa.table(keys)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, result.schema, compression="zstd",
                                                  use_dictionary=["category_id"])
                    writer.write_table(result)
                    feeds += len(batch)
                    rows += len(result)
            if not rows:
                raise ValueError("No feeds selected")
        finally:
            if writer is not None:
                writer.close()
    print(json.dumps(dict(output=str(args.output), feeds=feeds, rows=rows, days=dates,
                          seconds=round(time.monotonic()-started, 2))), flush=True)


def make_pool(table, names, labels=False):
    # Column-major Arrow -> pandas retains native int category and float features.
    frame = table.select(names).to_pandas(split_blocks=True)
    kwargs = {}
    if labels:
        kwargs = dict(label=table["target"].to_numpy(), group_id=table["feed_id"].to_numpy())
    return Pool(frame, cat_features=["category_id"], **kwargs)


def labeled_predictions(table, scores):
    result = pl.from_arrow(table.select(META+["target"]))
    return result.with_columns(pl.Series("score", scores, dtype=pl.Float32))


def summarize(frame):
    per_feed = per_feed_ndcg(frame["feed_id"], frame["target"], frame["score"])
    metadata = frame.select("feed_id", "timestamp").unique("feed_id")
    day = pl.from_epoch(pl.col("timestamp").cast(pl.Int64)+10800, time_unit="s")
    metadata = metadata.with_columns(day.dt.strftime("%Y-%m-%d").alias("day"))
    half = metadata.with_columns(pl.concat_str([day.dt.strftime("%Y-%m-%d"), pl.when(day.dt.hour()<12)
                                               .then(pl.lit(" AM")).otherwise(pl.lit(" PM"))]).alias("day"))
    summary = summarize_metrics(per_feed, metadata)
    summary["by_half_day"] = summarize_metrics(per_feed, half)["by_day"]
    return summary


def train(args):
    started = time.monotonic()
    names = feature_names(args.features, include_history_types=getattr(args, "history_types", False))
    if args.use_prior:
        from avito_prior import FEATURE_NAMES
        names += list(FEATURE_NAMES)
    train_table = pq.read_table(args.train, columns=names+["feed_id", "target"])
    train_rows = len(train_table)
    train_feeds = np.count_nonzero(np.diff(train_table["feed_id"].to_numpy())) + 1
    train_pool = make_pool(train_table, names, labels=True)
    del train_table
    val_table = pq.read_table(args.dev, columns=names+META+["target"])
    if np.any(val_table["timestamp"].to_numpy() >= CUTOFF):
        raise ValueError("The development file includes held-out feeds")
    val_pool = make_pool(val_table, names, labels=True)
    optional = {"one_hot_max_size": args.one_hot_max_size} if args.one_hot_max_size is not None else {}
    model = CatBoostRanker(iterations=args.iterations, learning_rate=args.rate, depth=args.depth,
                           loss_function=args.loss, eval_metric=args.metric, l2_leaf_reg=5,
                           random_seed=args.seed, thread_count=args.threads, task_type="CPU",
                           allow_writing_files=False, boosting_type="Plain", max_ctr_complexity=1, **optional)
    model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=args.patience,
              use_best_model=True, verbose=25)
    del train_pool
    predictions = labeled_predictions(val_table, model.predict(val_pool, thread_count=args.threads))
    args.output.mkdir(parents=True, exist_ok=True)
    with atomic_output(args.output / "model.cbm") as temp:
        model.save_model(str(temp))
    with atomic_output(args.output / "dev.parquet") as temp:
        predictions.write_parquet(temp)
    report = dict(train_feeds=int(train_feeds), train_rows=train_rows, trees=model.tree_count_,
                  features=names, parameters=model.get_params(), metrics=summarize(predictions),
                  seconds=round(time.monotonic()-started, 2),
                  train=str(args.train), dev=str(args.dev))
    with atomic_output(args.output / "metrics.json") as temp:
        temp.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"]), flush=True)


def predict(args):
    model = CatBoostRanker()
    model.load_model(str(args.model))
    names = model.feature_names_
    has_target = "target" in pq.ParquetFile(args.input).schema_arrow.names
    labelled = has_target and not args.scores_only
    wanted = META + ["target"] if labelled else ["feed_id", "item_id"]
    with atomic_output(args.output) as temp:
        writer = None
        try:
            for batch in pq.ParquetFile(args.input).iter_batches(batch_size=65536, columns=wanted+names):
                table = pa.Table.from_batches([batch])
                scores = model.predict(make_pool(table, names), thread_count=args.threads)
                result = table.select(wanted).append_column("score", pa.array(scores.astype(np.float32)))
                if writer is None:
                    writer = pq.ParquetWriter(temp, result.schema, compression="zstd")
                writer.write_table(result)
        finally:
            if writer is not None:
                writer.close()
        if labelled:
            print(json.dumps(summarize(pl.read_parquet(temp))), flush=True)
        else:
            print(validate_submission(temp, args.input if has_target else args.template), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("part", choices=["train", "dev", "holdout", "test"])
    p.add_argument("--archive", default="competition.zip")
    p.add_argument("--cache", default=".avito_cache")
    p.add_argument("--features", choices=FEATURE_GROUPS, default="context")
    p.add_argument("--history-types", action="store_true", help="Append three history-wide action-type shares")
    p.add_argument("--feeds", type=int, default=8192, help="Train feed budget; 0 uses all shards and feeds")
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--prior", type=Path)
    p.add_argument("--compact", action="store_true", help="Read sampled train vectors in disk order")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(action=prepare)
    p = sub.add_parser("train")
    p.add_argument("--features", choices=FEATURE_GROUPS, default="context")
    p.add_argument("--history-types", action="store_true", help="Use the three history-wide action-type shares")
    p.add_argument("--use-prior", action="store_true")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--iterations", type=int, default=180)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--one-hot-max-size", type=int, default=None)
    p.add_argument("--rate", type=float, default=0.16)
    p.add_argument("--metric", default="NDCG:type=Base")
    p.add_argument("--loss", default="YetiRank", help="CatBoost ranking objective")
    p.set_defaults(action=train)
    p = sub.add_parser("predict")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
    p.add_argument("--scores-only", action="store_true", help="Skip reading labels from validation features")
    p.add_argument("--threads", type=int, default=5)
    p.set_defaults(action=predict)
    args = parser.parse_args()
    if getattr(args,"feeds",0) < 0:
        parser.error("--feeds must be nonnegative")
    with threadpool_limits(limits=1):
        args.action(args)


if __name__ == "__main__":
    main()
