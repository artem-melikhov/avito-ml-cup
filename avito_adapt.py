"""Train a small query ranker on temporally earlier randomized validation feeds."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool

from avito_eval import paired_bootstrap, per_feed_ndcg, validate_submission
from avito_features import feature_names


KEYS = ["feed_id", "item_id"]
MOSCOW = timezone(timedelta(hours=3))
START = int(datetime(2026, 9, 22, tzinfo=MOSCOW).timestamp())
STOP = int(datetime(2026, 9, 24, tzinfo=MOSCOW).timestamp())


def fit_ranker(train, names, threads):
    # QuerySoftMax uses the sum of positive gains within each feed. Equalize
    # the total positive weight across feeds when one feed has more positives.
    group = train["feed_id"].to_numpy()
    label = train["target"].to_numpy()
    starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1]
    if len(starts) != np.unique(group).size:
        raise ValueError("Training rows must be grouped contiguously by feed.")
    positive = np.add.reduceat(label, starts, dtype=np.int64)
    counts = np.diff(np.r_[starts, len(group)])
    group_weight = np.repeat(1.0 / np.maximum(positive, 1), counts)
    pool = Pool(
        train.select(names).to_pandas(split_blocks=True),
        label=label, group_id=group, group_weight=group_weight, cat_features=["category_id"],
    )
    model = CatBoostRanker(
        loss_function="QuerySoftMax", iterations=96, depth=5, learning_rate=0.1,
        l2_leaf_reg=8, random_seed=628, thread_count=threads, task_type="CPU",
        one_hot_max_size=255, allow_writing_files=False, verbose=False,
    )
    model.fit(pool)
    return model


def standalone(model, table, threads):
    names = model.feature_names_
    pool = Pool(table.select(names).to_pandas(split_blocks=True), cat_features=["category_id"])
    prediction = model.predict(pool, thread_count=threads).astype(np.float32)
    return pl.from_arrow(table.select(KEYS)).with_columns(pl.Series("adapted", prediction))


def blend(adapted, reference):
    """Join exact candidate keys and average within-feed midranks."""
    if len(adapted) != len(reference):
        raise ValueError("Adapted and reference predictions have different row counts.")
    joined = reference.join(adapted, on=KEYS, how="left", validate="1:1")
    for name in ("score", "adapted"):
        if joined[name].null_count() or not joined[name].is_finite().all():
            raise ValueError(f"Missing or invalid values in {name}. Check prediction keys.")
    original_rank = pl.col("score").rank().over("feed_id")
    adapted_rank = pl.col("adapted").rank().over("feed_id")
    size = pl.len().over("feed_id")
    mean_rank = (original_rank + adapted_rank) / 2
    # Mean midranks have a minimum nonzero step of 0.25. Break equal
    # averages by the original ordering, without reversing distinct averages.
    tie_break = 0.125 * original_rank / size
    return joined.with_columns(((mean_rank + tie_break) / size).cast(pl.Float32).alias("blend"))


def train(args):
    names = feature_names("context")
    if args.use_prior:
        from avito_prior import FEATURE_NAMES
        names += list(FEATURE_NAMES)
    features = pq.read_table(args.dev, columns=[*KEYS, "timestamp", "user_id", "target", *names])
    date = features["timestamp"].to_numpy()
    if not len(date) or (date < START).any() or (date >= STOP).any():
        raise ValueError("Adaptation requires only working Sep 22–23 MSK validation feeds.")
    meta = pl.from_arrow(features.select(["feed_id", "timestamp", "user_id"])).unique()
    if meta["feed_id"].n_unique() != len(meta):
        raise ValueError("Inconsistent time/user within a feed.")
    boundary = int(meta.sort("timestamp")["timestamp"][len(meta) // 2])
    early = features.filter(pa.array(date < boundary))
    late = features.filter(pa.array(date >= boundary))
    if not len(early) or not len(late):
        raise ValueError("Temporal split needs at least two distinct feed timestamps.")
    args.output.mkdir(parents=True, exist_ok=True)
    staged = args.output / "late_standalone.parquet"
    # Baseline and context predictions may finish at different times. The
    # early-only forecast is independent of either reference.
    snapshot = f"{args.dev.resolve()}:{args.dev.stat().st_size}:{args.dev.stat().st_mtime_ns}"
    signature = hashlib.sha256(Path(__file__).read_bytes() + snapshot.encode()).hexdigest().encode()
    metadata = pq.read_schema(staged).metadata if staged.is_file() else {}
    if (metadata or {}).get(b"adaptation_signature") == signature:
        adapted = pl.read_parquet(staged)
    else:
        model = fit_ranker(early, names, args.threads)
        adapted = standalone(model, late, args.threads)
        table = adapted.to_arrow().replace_schema_metadata({b"adaptation_signature": signature})
        temporary = staged.with_suffix(".parquet.tmp")
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, staged)
    del early
    if args.reference_dev is None:
        print(json.dumps({"late_forecast": str(staged), "rows": len(adapted), "boundary": boundary}))
        return
    reference = pl.read_parquet(args.reference_dev, columns=[*KEYS, "score"])
    if len(reference) != len(features):
        raise ValueError("Working-set reference has a different number of rows.")
    labeled = pl.from_arrow(late.select([*KEYS, "user_id", "target", "timestamp"]))
    reference = labeled.join(reference, on=KEYS, how="left", validate="1:1")
    comparison = blend(adapted, reference)
    scores = {
        name: per_feed_ndcg(comparison["feed_id"], comparison["target"], comparison[column])
        for name, column in (("original", "score"), ("adapted", "adapted"), ("blend", "blend"))
    }
    mean = {name: float(frame["ndcg"].mean()) for name, frame in scores.items()}
    delta = {name: paired_bootstrap(scores["original"], scores[name], meta)
             for name in ("adapted", "blend")}
    # The shortlist contains the original, standalone, and fixed 50/50 blend.
    # Keep the strongest late-block result; verify on the separate final date.
    chosen = max(mean, key=mean.get)
    promote = chosen != "original"
    selected_score = {"original": "score", "adapted": "adapted", "blend": "blend"}[chosen]
    out = comparison.select([*KEYS, "user_id", "timestamp", "target", pl.col(selected_score).alias("score")])
    out.write_parquet(args.output / "late.parquet")
    full_path = args.output / "model.cbm"
    refit = promote or args.fit_full
    if refit:
        full = fit_ranker(features, names, args.threads)
        temp = full_path.with_suffix(".cbm.tmp")
        full.save_model(str(temp))
        os.replace(temp, full_path)
    report = {
        "boundary_msk": datetime.fromtimestamp(boundary, MOSCOW).isoformat(),
        "early_feeds": int((meta["timestamp"] < boundary).sum()),
        "late_feeds": int((meta["timestamp"] >= boundary).sum()),
        "late_rows": len(late), "working_rows": len(features),
        "late_ndcg": mean, "minus_original": delta, "choice": chosen,
        "working_data": str(args.dev), "reference": str(args.reference_dev),
        "full_model": str(full_path) if refit else None, "model": "QuerySoftMax, depth 5, 96 trees",
        "use_prior": args.use_prior, "features": names,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def predict(args):
    model = CatBoostRanker()
    model.load_model(str(args.model))
    # Batch the high-dimensional input. Keep only keys and scores for raw
    # model outputs in RAM so groups spanning Parquet batches rank correctly.
    source = pq.ParquetFile(args.input)
    chunks = [
        standalone(model, pa.Table.from_batches([batch]), args.threads)
        for batch in source.iter_batches(batch_size=65536, columns=KEYS + model.feature_names_)
    ]
    adapted = pl.concat(chunks)
    mode = args.mode
    if mode == "auto":
        cfg = json.loads((args.model.parent / "metrics.json").read_text())
        mode = cfg["choice"]
    if mode == "adapted":
        result = adapted.rename({"adapted": "score"})
    elif mode == "blend":
        if not args.reference:
            raise ValueError("Blended prediction requires --reference.")
        reference = pl.read_parquet(args.reference, columns=KEYS + ["score"])
        result = blend(adapted, reference).select(*KEYS, pl.col("blend").alias("score"))
    else:
        raise ValueError("Original model won the dry run; its own prediction file is the selected output.")
    if "target" not in source.schema_arrow.names:
        validate_submission(result, args.template)
    elif args.with_labels:
        labels = pl.read_parquet(args.input, columns=KEYS + ["user_id", "timestamp", "target"])
        result = labels.join(result, on=KEYS, validate="1:1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".parquet.tmp")
    result.write_parquet(temporary)
    os.replace(temporary, args.output)
    print(json.dumps({"output": str(args.output), "rows": len(result), "feeds": result["feed_id"].n_unique()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("train")
    p.add_argument("--dev", type=Path, default=Path(".avito_cache/dev.parquet"))
    p.add_argument("--reference-dev", type=Path, help="Omit to stage only the early-trained forecast.")
    p.add_argument("--output", type=Path, default=Path("runs/adaptation"))
    p.add_argument("--use-prior", action="store_true", help="Include all four training-only prior features.")
    p.add_argument("--fit-full", action="store_true", help="Keep a full-working-set model for candidate ensembles.")
    p.add_argument("--threads", type=int, default=2)
    p.set_defaults(action=train)
    p = subs.add_parser("predict")
    p.add_argument("--model", type=Path, default=Path("runs/adaptation/model.cbm"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--mode", choices=["auto", "adapted", "blend"], default="auto")
    p.add_argument("--with-labels", action="store_true", help="Attach labeled input keys and targets for an authorized evaluation.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
    p.add_argument("--threads", type=int, default=2)
    p.set_defaults(action=predict)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
