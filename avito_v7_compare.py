"""Measure whether a candidate ranker adds information to the accepted v6 stack."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from avito_final import file_id, scores, write_json
from avito_rank import atomic_output
from avito_v6_stack import (
    Batch, DIR, Inputs, KEYS, METRIC, PriorFeatures, add_features, complete_batches,
    fold_predictions, merge, quantile_scores, report,
)


RUN = Path("runs/v7slate")


def with_signal(batch, signal):
    aligned = batch.meta.select(KEYS).join(
        signal, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if aligned["score"].null_count():
        raise ValueError("Candidate predictions have missing keys")
    values = aligned["score"].to_numpy()
    old = batch.design[:, batch.names.index("neural")]
    q = ndtri(quantile_scores(batch.meta, np.column_stack([values, old]), ["new", "old"]))
    difference = q[:, 0] - q[:, 1]
    long = batch.meta.select((pl.len().over("feed_id") > 150).alias("long")).to_series().to_numpy()
    cold = batch.design[:, batch.names.index("zero_prior")]
    columns = [batch.design, values, q[:, 0], difference, difference * long, q[:, 0] * cold]
    names = batch.names + [
        "v7_raw", "v7_rank", "v7_neural_difference", "v7_difference_long", "v7_rank_cold",
    ]
    extras = [name for name in aligned.columns if name not in KEYS + ["score"]]
    if extras:
        raw = aligned.select(extras).to_numpy(order="c")
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite embedding features")
        normalized = ndtri(quantile_scores(batch.meta, raw, extras))
        columns.extend([raw, normalized])
        names.extend([f"v7_{name}" for name in extras] + [f"v7_{name}_rank" for name in extras])
    return Batch(batch.meta, np.column_stack(columns), batch.base, names)


def inputs(period, state):
    priors = PriorFeatures()
    semantic = pl.read_parquet(METRIC / f"{period}_metric.parquet")
    for block in complete_batches(period, state):
        yield add_features(block, "prior_semantic", priors=priors, metric=semantic)


def user_folds(meta):
    users = meta["user_id"].to_numpy().astype(np.int64)
    feeds = meta["feed_id"].to_numpy().astype(np.int64)
    return pl.Series(np.where(users > 0, users, -(feeds + 1))).hash(seed=129).to_numpy() % 3


def reproduce_reference(base, output):
    folds = user_folds(base.meta)
    prediction = np.empty(len(base.meta), np.float32)
    for index in range(3):
        fold_predictions(base, folds == index, prediction)
    frame = base.meta.select(KEYS).with_columns(pl.Series("score", prediction))
    with atomic_output(output) as path:
        frame.write_parquet(path, compression="zstd")


def evaluate(path, ref, base, *, predictions_path=None):
    candidate = pl.read_parquet(path)
    batch = with_signal(base, candidate)
    fold = user_folds(batch.meta)
    oof = np.empty(len(batch.meta), np.float32)
    for index in range(3):
        fold_predictions(batch, fold == index, oof)
    times = batch.meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    later = batch.meta["timestamp"].to_numpy() >= np.median(times)
    original = np.empty_like(oof)
    updated = np.empty_like(oof)
    fold_predictions(base, later, original)
    fold_predictions(batch, later, updated)
    if predictions_path is not None:
        frame = batch.meta.select(KEYS).with_columns(pl.Series("score", oof))
        with atomic_output(predictions_path) as output:
            frame.write_parquet(output, compression="zstd")
    return {
        "signal": file_id(path), "baseline_oof": file_id(ref),
        "oof": metrics(batch.meta, ref_scores(batch.meta, ref), oof),
        "forward": metrics(batch.meta.filter(later), original[later], updated[later]),
    }


def metrics(meta, reference, challenger):
    result = report(meta, reference, challenger, n_boot=1000)
    result["reference"] = result.pop("v5")
    result["challenger"] = result.pop("v6")
    return result


def ref_scores(meta, path):
    return meta.select(KEYS).join(
        scores(path), on=KEYS, how="left", validate="1:1", maintain_order="left"
    )["score"]


def select(args, state):
    base = merge(list(inputs("dev", state)))
    reference = args.run / "v6_dev.parquet"
    if args.build_reference:
        reproduce_reference(base, reference)
    if not args.signal:
        return
    results = []
    for path in args.signal:
        result = evaluate(path, reference, base)
        name = path.stem
        results.append(result)
        print(json.dumps({"model": name, **result}, indent=2), flush=True)
    write_json(args.run / args.report, results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--signal", type=Path, action="append")
    cli.add_argument("--report", default="stack_trials.json")
    cli.add_argument("--build-reference", action="store_true")
    args = cli.parse_args()
    if not args.signal and not args.build_reference:
        cli.error("Provide --signal or --build-reference")
    args.run.mkdir(parents=True, exist_ok=True)
    with np.load(DIR / "counts.npz") as snapshot, threadpool_limits(limits=2):
        select(args, Inputs(snapshot))


if __name__ == "__main__":
    main()
