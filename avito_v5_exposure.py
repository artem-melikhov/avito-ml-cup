"""Fit a ranker within small display-position strata, then rank complete unseen feeds."""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_final import DEV_END, DEV_START, file_id, write_json, write_new
from avito_position import training_positions
from avito_rank import make_pool, summarize

KEYS = ["feed_id", "item_id"]
CACHE = Path(".avito_cache")


def training_sample(path, window, mode):
    keys = pq.ParquetFile(path).read(columns=KEYS + ["target"], use_threads=False)
    position = training_positions(keys, CompetitionData(), 65536, 666).to_numpy()
    feeds = keys["feed_id"].to_numpy()
    target = keys["target"].to_numpy()
    start = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    length = np.diff(np.r_[start, len(feeds)])
    if len(start) != 65536 or np.any(np.maximum.reduceat(target, start) != 1):
        raise ValueError("Training sample differs from the cached 65536 clicked feeds")
    if mode == "window":
        # Keep one local ranking problem per clicked display window. An item's
        # display position controls the comparisons, never the model inputs.
        block = np.repeat(np.arange(len(start), dtype=np.int64), length) * (1 + int(position.max()) // window)
        block += position // window
        n = np.bincount(block)
        positives = np.bincount(block[target == 1], minlength=len(n))
        rows = np.flatnonzero(((positives > 0) & (positives < n))[block])
        rows = rows[np.argsort(block[rows], kind="stable")]
        groups = block[rows]
    else:
        last = np.maximum.reduceat(np.where(target == 1, position, -1), start)
        keep = position <= np.repeat(last + window, length)
        has_neg = np.add.reduceat(keep & (target == 0), start) > 0
        rows = np.flatnonzero(keep & np.repeat(has_neg, length))
        groups = feeds[rows]
    meta = dict(rows=int(len(rows)), queries=int(len(np.unique(groups))),
                original_feeds=int(len(np.unique(feeds[rows]))), positives=int(target[rows].sum()),
                full_rows=len(keys), full_positives=int(target.sum()))
    return rows, groups, meta


def training_pool(path, names, rows, groups):
    # Read one input column at a time to bound peak memory on the local Mac.
    parquet = pq.ParquetFile(path)
    table = {}
    take = pa.array(rows)
    for name in [*names, "target"]:
        column = parquet.read(columns=[name], use_threads=False)[name]
        table[name] = column.take(take)
    table["feed_id"] = pa.array(groups)
    return make_pool(pa.table(table), names, labels=True)


def predict(model, part, out):
    path = CACHE / f"{part}_fullprior.parquet"
    parquet = pq.ParquetFile(path)
    names = model.feature_names_
    def write(tmp):
        schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())])
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for batch in parquet.iter_batches(columns=KEYS + names, batch_size=65536, use_threads=False):
                table = pa.Table.from_batches([batch])
                score = model.predict(make_pool(table, names), thread_count=2).astype(np.float32)
                if not np.isfinite(score).all():
                    raise ValueError("Non-finite model scores")
                writer.write_table(table.select(KEYS).append_column("score", pa.array(score)).cast(schema))
    write_new(out / f"{part}.parquet", write)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", default="window", choices=["prefix", "window"])
    cli.add_argument("--window", type=int, default=16)
    cli.add_argument("--output", type=Path, default=Path("runs/v5exposure"))
    cli.add_argument("--iterations", type=int, default=175)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    path = CACHE / "train65536_fullprior.parquet"
    ref = json.loads(Path("runs/fullprior/metrics.json").read_text())
    names = ref["features"]
    dev = pq.ParquetFile(CACHE / "dev_fullprior.parquet").read(
        columns=names + KEYS + ["target", "timestamp"], use_threads=False)
    timestamp = dev["timestamp"].to_numpy()
    if timestamp.min() < DEV_START or timestamp.max() >= DEV_END:
        raise ValueError("Unexpected early-validation dates")
    dev_pool = make_pool(dev, names, labels=True)
    del dev
    rows, groups, meta = training_sample(path, args.window, args.mode)
    print(json.dumps(meta), flush=True)
    pool = training_pool(path, names, rows, groups)
    del rows, groups
    gc.collect()
    params = dict(ref["parameters"], thread_count=2, iterations=args.iterations, border_count=64)
    model = CatBoostRanker(**params)
    model.fit(pool, eval_set=dev_pool, early_stopping_rounds=35, use_best_model=True, verbose=25)
    del pool, dev_pool
    gc.collect()
    write_new(args.output / "model.cbm", lambda p: model.save_model(str(p)))
    for part in ("dev", "holdout", "test"):
        predict(model, part, args.output)
        if part == "dev":
            truth = pl.read_parquet(CACHE / "dev_fullprior.parquet", columns=KEYS + ["target", "timestamp"])
            result = truth.join(pl.read_parquet(args.output / "dev.parquet"), on=KEYS, validate="1:1")
            metric = summarize(result)["all"]
            print("dev", metric, flush=True)
        print(part, "ready", flush=True)
    write_json(args.output / "report.json", dict(**meta, mode=args.mode, window=args.window, dev=metric,
               model=file_id(args.output / "model.cbm"), trees=model.tree_count_, parameters=params,
               seconds=round(time.monotonic()-start, 2)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
