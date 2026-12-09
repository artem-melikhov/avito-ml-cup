"""Compare and combine model predictions after normalization within each feed."""

import argparse
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from avito_eval import paired_bootstrap, per_feed_ndcg, summarize_metrics, validate_submission


KEYS = ["feed_id", "item_id"]
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
METHODS = ("percentile", "zscore")
MOSCOW = ZoneInfo("Europe/Moscow")
DEV_START = int(datetime(2026, 9, 22, tzinfo=MOSCOW).timestamp())
NOON = int(datetime(2026, 9, 22, 12, tzinfo=MOSCOW).timestamp())
NEXT_DAY = int(datetime(2026, 9, 23, tzinfo=MOSCOW).timestamp())
DEV_END = int(datetime(2026, 9, 24, tzinfo=MOSCOW).timestamp())


def _read(path, *, labelled=False):
    columns = [*KEYS, "score", *(["target", "user_id", "timestamp"] if labelled else [])]
    frame = pl.read_parquet(path, columns=columns).with_columns(pl.col("score").cast(pl.Float32))
    if frame.is_empty() or any(frame.null_count().row(0)) or not frame["score"].is_finite().all():
        raise ValueError(f"Expected complete predictions with finite scores in {path}")
    if any(frame.schema[key] != pl.Int32 for key in KEYS):
        raise ValueError(f"Competition keys must be int32 in {path}")
    if labelled and (frame["timestamp"].min() < DEV_START or frame["timestamp"].max() >= DEV_END):
        raise ValueError("Comparison accepts only 22–23 September (Moscow) development feeds.")
    return frame


def _align(reference, challenger):
    if reference.height != challenger.height:
        raise ValueError("The files have different numbers of candidate rows.")
    frame = reference.join(challenger.rename({"score": "challenger"}), on=KEYS, validate="1:1")
    if frame.height != reference.height:
        raise ValueError("The files contain different (feed_id, item_id) keys.")
    return frame


def _normalize(frame, methods):
    # Average ranks preserve equal scores through the conversion.
    denom = (pl.len().over("feed_id").cast(pl.Float64) - 1).clip(lower_bound=1)
    features = []
    for column in ("score", "challenger"):
        value = pl.col(column).cast(pl.Float64)
        if "percentile" in methods:
            features.append(((value.rank(method="average").over("feed_id") - 1) / denom)
                            .alias(column + "_percentile"))
        if "zscore" in methods:
            center = value.mean().over("feed_id")
            spread = value.std(ddof=0).over("feed_id")
            features.append(pl.when(spread > 0).then((value - center) / spread).otherwise(0.0)
                            .alias(column + "_zscore"))
    return frame.with_columns(features)


def _scores(frame, weight, method):
    if not 0 <= weight <= 1:
        raise ValueError("Challenger weight must lie between zero and one.")
    if weight == 0 or weight == 1:
        return frame["score" if weight == 0 else "challenger"]
    combined = ((1 - weight) * pl.col("score_" + method) + weight * pl.col("challenger_" + method)).cast(pl.Float32)
    # Two weighted percentiles can coincide even when both rankers gave
    # distinct predictions. Preserve the weighted ordering and use the
    # reference score, then the challenger score, to resolve these ties.
    keys = pl.struct(combined.alias("blend"), "score", "challenger")
    return frame.select(keys.rank("average").over("feed_id").cast(pl.Float32)).to_series()


def _feed_metadata(frame):
    meta = frame.select("feed_id", "user_id", "timestamp").unique()
    if meta["feed_id"].n_unique() != meta.height:
        raise ValueError("Each feed must have one user and timestamp.")
    return meta.with_columns(
        pl.when(pl.col("timestamp") < NOON).then(pl.lit("sep22_am"))
        .when(pl.col("timestamp") < NEXT_DAY).then(pl.lit("sep22_pm"))
        .otherwise(pl.lit("sep23")).alias("day")
    )


def compare(reference_path, challenger_path, *, weights=WEIGHTS, n_boot=1000):
    """Select a weight on Sep 22 AM and check its direction independently on PM."""
    frame = _normalize(_align(_read(reference_path, labelled=True), _read(challenger_path)), METHODS)
    meta = _feed_metadata(frame)
    feed_ids, targets = frame["feed_id"].to_numpy(), frame["target"].to_numpy()
    base = per_feed_ndcg(feed_ids, targets, frame["score"].to_numpy())
    segments = {key[0]: sub for key, sub in meta.partition_by("day", as_dict=True).items()}
    if not {"sep22_am", "sep22_pm"}.issubset(segments):
        raise ValueError("Need predictions for both halves of Sep 22 to compare weights.")

    trials = []
    measured_by_recipe = {}
    recipes = [(w, m) for w in sorted(set(weights) | {0.0, 1.0})
               for m in (METHODS[:1] if w in (0, 1) else METHODS)]
    for weight, method in recipes:
        scores = _scores(frame, weight, method)
        measured = base if weight == 0 else per_feed_ndcg(feed_ids, targets, scores.to_numpy())
        measured_by_recipe[weight, method] = measured
        result = summarize_metrics(measured, meta)
        distinct_scores = pl.DataFrame({"feed_id": frame["feed_id"], "score": scores}).n_unique()
        trials.append({
            "challenger_weight": weight,
            "method": method,
            "metrics": result["all"],
            "periods": result["by_day"],
            "excess_equal_score_rows": frame.height - distinct_scores,
            "paired_vs_reference": paired_bootstrap(base, measured, meta, n_boot=n_boot),
        })

    # Ties keep the smaller challenger weight, favoring the reference model.
    chosen = max(trials, key=lambda t: t["periods"]["sep22_am"]["ndcg"])
    picked = chosen["challenger_weight"]
    check = segments["sep22_pm"]
    before = base.join(check.select("feed_id"), on="feed_id", how="semi")
    selected = measured_by_recipe[picked, chosen["method"]]
    after = selected.join(check.select("feed_id"), on="feed_id", how="semi")
    confirmation = paired_bootstrap(before, after, check, n_boot=n_boot)
    return {
        "reference": str(reference_path), "challenger": str(challenger_path),
        "rows": frame.height, "feeds": meta.height,
        "weight_selected_on_sep22_am": picked,
        "method_selected_on_sep22_am": chosen["method"],
        "sep22_pm_confirmation": confirmation,
        "recommended_weight": picked if confirmation["mean_delta"] > 0 else 0.0,
        "recommended_method": chosen["method"] if confirmation["mean_delta"] > 0 else "percentile",
        "trials": trials,
    }


def apply(reference_path, challenger_path, weight, output, template, method="percentile"):
    if method not in METHODS:
        raise ValueError(f"Unknown blend method: {method}")
    frame = _align(_read(reference_path), _read(challenger_path))
    if weight not in (0, 1):
        frame = _normalize(frame, [method])
    result = frame.select(KEYS).with_columns(_scores(frame, weight, method).alias("score"))
    checks = validate_submission(result, template)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        result.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return checks


def subgroup_diagnostics(reference_path, challenger_path, archive, n_boot=1000):
    """Compare two fixed predictions on predeclared development subgroups."""
    import pyarrow.compute as pc
    from avito_data import CompetitionData

    frame = _align(_read(reference_path, labelled=True), _read(challenger_path))
    feed_ids, targets = frame["feed_id"].to_numpy(), frame["target"].to_numpy()
    base = per_feed_ndcg(feed_ids, targets, frame["score"].to_numpy())
    other = per_feed_ndcg(feed_ids, targets, frame["challenger"].to_numpy())
    # Only request feed identifiers and historical list lengths. No holdout
    # targets are read when enriching development predictions with metadata.
    parts = []
    data = CompetitionData(archive)
    for _, shard in data.iter_shards("val", ["feed_id", "history__category_id"]):
        parts.append(pl.DataFrame({
            "feed_id": shard["feed_id"].to_numpy(),
            "history": pc.list_value_length(shard["history__category_id"]).to_numpy(),
        }))
    meta = _feed_metadata(frame).join(pl.concat(parts), on="feed_id", how="left", validate="1:1")
    if meta["history"].null_count():
        raise ValueError("Missing history lengths for development feeds.")
    meta = meta.join(base.select("feed_id", "candidates"), on="feed_id", validate="1:1")
    joined = base.join(other.select("feed_id", pl.col("ndcg").alias("challenger_ndcg")),
                       on="feed_id", validate="1:1").join(meta.select("feed_id", "user_id", "day", "history"),
                                                         on="feed_id", validate="1:1")
    rows = []
    buckets = {
        "history": [(0, 0), (1, 8), (9, 32), (33, 128), (129, 256)],
        "candidates": [(1, 30), (31, 100), (101, None)],
    }
    for column, intervals in buckets.items():
        for lower, upper in intervals:
            condition = pl.col(column) >= lower
            if upper is not None:
                condition &= pl.col(column) <= upper
            subset = joined.filter(condition)
            row = {"segment": column, "lower": lower, "upper": upper, "feeds": len(subset)}
            if len(subset):
                pair = paired_bootstrap(subset, subset.select("feed_id", pl.col("challenger_ndcg").alias("ndcg")),
                                        subset.select("feed_id", "user_id"), n_boot=n_boot)
                row.update(reference_ndcg=subset["ndcg"].mean(),
                           challenger_ndcg=subset["challenger_ndcg"].mean(), paired_gain=pair)
            rows.append(row)
    return {"reference": str(reference_path), "challenger": str(challenger_path),
            "feeds": len(meta), "rows": len(frame), "subgroups": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Apply an explicit weight to test predictions.")
    mode.add_argument("--diagnostics", action="store_true", help="Compare two fixed scores by feed/history length.")
    parser.add_argument("--weight", type=float, help="Challenger weight at inference.")
    parser.add_argument("--method", choices=METHODS, default="percentile", help="Normalization for --apply.")
    parser.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
    parser.add_argument("--archive", type=Path, default=Path("competition.zip"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.apply:
        if args.weight is None:
            parser.error("--apply requires --weight")
        print(json.dumps(apply(args.reference, args.challenger, args.weight, args.output, args.template, args.method)))
    else:
        if args.weight is not None:
            parser.error("--weight can only be used with --apply")
        if args.diagnostics:
            report = subgroup_diagnostics(args.reference, args.challenger, args.archive, n_boot=args.bootstrap)
        else:
            report = compare(args.reference, args.challenger, n_boot=args.bootstrap)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "trials"}))


if __name__ == "__main__":
    main()
