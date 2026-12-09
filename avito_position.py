"""Pointwise CatBoost with train-only display position, marginalized at inference."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_eval import validate_submission
from avito_features import feature_names
from avito_prior import FEATURE_NAMES
from avito_rank import (CUTOFF, META, atomic_output, make_pool, select_shards,
                        selected_tables, summarize)


POSITION = "train_display_position"
# Same exposure mixture for every candidate and every feed. Fixed before
# measuring either model on development data; input row order is irrelevant.
REFERENCE_POSITIONS = (0, 8, 32, 96)


def training_positions(train, data, feeds, seed):
    plan = select_shards(data.shards("train"), "train", feeds, seed)
    positions = np.empty(len(train), dtype=np.int16)
    start = 0
    for table in selected_tables(data, plan, seed, "train", ["feed_id", "item_id", "pos"]):
        counts = pc.list_value_length(table["item_id"]).to_numpy()
        if not np.array_equal(counts, pc.list_value_length(table["pos"]).to_numpy()):
            raise ValueError("Position counts differ from candidate counts")
        items = pc.list_flatten(table["item_id"]).to_numpy()
        stop = start + len(items)
        window = train.slice(start, len(items))
        if (not np.array_equal(window["item_id"].to_numpy(), items)
                or not np.array_equal(window["feed_id"].to_numpy(), np.repeat(table["feed_id"].to_numpy(), counts))):
            raise ValueError("Cached train candidate keys differ from the sampled source")
        positions[start:stop] = pc.list_flatten(table["pos"]).to_numpy()
        start = stop
    if start != len(train) or np.any(positions < 0):
        raise ValueError("Training positions missing or misaligned")
    return pa.array(positions)


def score(model, table, threads):
    names = model.feature_names_
    if POSITION not in names:
        return model.predict_proba(make_pool(table, names), thread_count=threads)[:, 1].astype(np.float32)
    probabilities = np.zeros(len(table), dtype=np.float64)
    for pos in REFERENCE_POSITIONS:
        fixed = table.append_column(POSITION, pa.array(np.full(len(table), pos, dtype=np.int16)))
        probabilities += model.predict_proba(make_pool(fixed, names), thread_count=threads)[:, 1]
    return (probabilities / len(REFERENCE_POSITIONS)).astype(np.float32)


def write_predictions(model, source, output, threads, *, dev_only=False):
    parquet = pq.ParquetFile(source)
    labeled = "target" in parquet.schema_arrow.names
    keys = META + ["target"] if labeled else ["feed_id", "item_id"]
    if dev_only and not labeled:
        raise ValueError("Development data has no labels")
    features = [n for n in model.feature_names_ if n != POSITION]
    with atomic_output(output) as tmp:
        writer = None
        try:
            for batch in parquet.iter_batches(batch_size=65536, columns=keys + features):
                table = pa.Table.from_batches([batch])
                if dev_only and np.any(table["timestamp"].to_numpy() >= CUTOFF):
                    raise ValueError("Development file includes held-out rows")
                result = table.select(keys).append_column("score", pa.array(score(model, table, threads)))
                if writer is None:
                    writer = pq.ParquetWriter(tmp, result.schema, compression="zstd")
                writer.write_table(result)
            if writer is None:
                raise ValueError("No input rows")
        finally:
            if writer is not None:
                writer.close()
    return labeled


def train(args):
    features = feature_names("context") + list(FEATURE_NAMES)
    modes = ["position", "control"] if args.mode == "both" else [args.mode]
    for mode in modes:
        started = time.monotonic()
        biased = mode == "position"
        table = pq.read_table(args.train, columns=features + ["feed_id", "item_id", "target"])
        train_rows = len(table)
        names = features + ([POSITION] if biased else [])
        if biased:
            data = CompetitionData(args.archive, args.cache)
            pos = training_positions(table, data, args.feeds, args.seed)
            table = table.append_column(POSITION, pos)
            del data, pos
        model = CatBoostClassifier(loss_function="Logloss", iterations=args.iterations,
                                   depth=6, learning_rate=0.16, l2_leaf_reg=5, random_seed=args.seed,
                                   thread_count=args.threads, task_type="CPU", allow_writing_files=False,
                                   boosting_type="Plain", max_ctr_complexity=1)
        pool = make_pool(table, names, labels=True)
        del table
        model.fit(pool, verbose=50)
        del pool
        directory = args.output if biased else args.output / "control"
        directory.mkdir(parents=True, exist_ok=True)
        with atomic_output(directory / "model.cbm") as tmp:
            model.save_model(str(tmp))
        write_predictions(model, args.dev, directory / "dev.parquet", args.threads, dev_only=True)
        metrics = summarize(pl.read_parquet(directory / "dev.parquet"))
        report = dict(mode=mode, model=model.get_params(), features=names, train=str(args.train),
                      dev=str(args.dev), sample_seed=args.seed, train_feeds=args.feeds, train_rows=train_rows,
                      reference_positions=REFERENCE_POSITIONS if biased else None, metrics=metrics,
                      seconds=round(time.monotonic()-started, 2))
        with atomic_output(directory / "metrics.json") as tmp:
            tmp.write_text(json.dumps(report, indent=2) + "\n")
        print(mode, metrics["all"], flush=True)


def predict(args):
    model = CatBoostClassifier()
    model.load_model(str(args.model))
    labeled = write_predictions(model, args.input, args.output, args.threads)
    if not labeled:
        print(validate_submission(args.output, args.template), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--feeds", type=int, required=True)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--iterations", type=int, default=140)
    p.add_argument("--mode", choices=("both", "position", "control"), default="both")
    p.add_argument("--archive", default="competition.zip")
    p.add_argument("--cache", default=".avito_cache")
    p.add_argument("--threads", type=int, default=2)
    p.set_defaults(action=train)
    p = sub.add_parser("predict")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--template", default="sample_submission.parquet")
    p.add_argument("--threads", type=int, default=2)
    p.set_defaults(action=predict)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        args.action(args)


if __name__ == "__main__":
    main()
