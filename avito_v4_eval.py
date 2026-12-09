"""Compare v4 to the accepted v2 with a fixed neural blend on two chronological periods."""

import argparse
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from avito_eval import paired_bootstrap, summarize_metrics
from avito_final import (
    DEV_END, DEV_START, HOLDOUT_END, KEYS, combine, file_id, labels, measure,
    scores, with_scores, write_json,
)
from avito_teacher_eval import V2_SHA


NEURAL_WEIGHT = 0.25
METHOD = "percentile"
MIN_GAIN = 0.003


def supported_feeds(feature_path, truth, before, after):
    evidence = pl.read_parquet(feature_path, columns=[*KEYS, "transition_support"])
    if evidence["transition_support"].null_count() or not evidence["transition_support"].is_finite().all():
        raise ValueError(f"Missing or non-finite graph support in {feature_path}")
    joined = truth.select(KEYS).join(evidence, on=KEYS, validate="1:1")
    if len(joined) != len(evidence) or len(joined) != len(truth):
        raise ValueError(f"Mismatched raw feature and validation keys in {feature_path}")
    coverage = joined.group_by("feed_id").agg((pl.col("transition_support") > 0).mean().alias("fraction"))
    bucket = (pl.when(pl.col("fraction") == 0).then(pl.lit("none"))
              .when(pl.col("fraction") == 1).then(pl.lit("all")).otherwise(pl.lit("partial")))
    per_feed = coverage.with_columns(bucket.alias("supported")).join(
        before.select("feed_id", pl.col("ndcg").alias("v2")), on="feed_id", validate="1:1"
    ).join(after.select("feed_id", pl.col("ndcg").alias("v4")), on="feed_id", validate="1:1")
    if len(per_feed) != len(before):
        raise ValueError("Could not map every feed to its graph support")
    return {
        "candidate_fraction": (joined["transition_support"] > 0).mean(),
        "slices": per_feed.group_by("supported").agg(
            pl.len().alias("feeds"), pl.col("v2").mean(), pl.col("v4").mean(),
            (pl.col("v4") - pl.col("v2")).mean().alias("delta"),
        ).sort("supported").to_dicts(),
    }


def evaluate_period(run, period, checkpoint, pinned):
    sources = pinned["sources"]
    old_tree, neural_path = (Path(sources[key]["path"]) for key in ("tree", "second"))
    for key, path in (("tree", old_tree), ("second", neural_path)):
        if file_id(path)["sha256"] != sources[key]["sha256"]:
            raise ValueError(f"Recorded v2 input differs: {path}")
    truth = (labels(old_tree, DEV_START, DEV_END) if period == "dev"
             else labels(Path(".avito_cache/holdout.parquet"), DEV_END, HOLDOUT_END))
    neural = scores(neural_path)
    before = measure(with_scores(truth, combine(scores(old_tree), neural, NEURAL_WEIGHT, METHOD)))
    v2 = summarize_metrics(before)["all"]
    if len(truth) != pinned["rows"] or abs(v2["ndcg"] - pinned["second"]["blend"]["ndcg"]) > 1e-9:
        raise ValueError(f"Reconstructed v2 differs for {period}")
    candidate_path = run / f"{period}_tree.parquet"
    features_path = run / f"{period}_features.parquet"
    meta = pq.read_schema(candidate_path).metadata or {}
    if meta.get(b"v4_model_sha256") != checkpoint.encode("ascii") or meta.get(b"v4_part") != period.encode("ascii"):
        raise ValueError(f"Inconsistent v4 model in {candidate_path}")
    if meta.get(b"v4_features_sha256") != file_id(features_path)["sha256"].encode("ascii"):
        raise ValueError(f"Diagnostics and predictions use different v4 features for {period}")
    candidate = scores(candidate_path)
    after = measure(with_scores(truth, combine(candidate, neural, NEURAL_WEIGHT, METHOD)))
    return {
        "rows": len(truth), "v2": v2, "v4": summarize_metrics(after)["all"],
        "v4_tree": summarize_metrics(measure(with_scores(truth, candidate)))["all"],
        "paired": paired_bootstrap(before, after, truth.select("feed_id", "user_id").unique(), n_boot=5000),
        "coverage": supported_feeds(features_path, truth, before, after),
        "sources": {"v2_tree": sources["tree"], "neural": sources["second"], "v4_tree": file_id(candidate_path)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/semantic_transitions"))
    run = parser.parse_args().run
    output = run / "comparison.json"
    if output.exists():
        raise FileExistsError(output)
    if file_id("submission_v2.parquet")["sha256"] != V2_SHA:
        raise ValueError("Expected the second submission accepted by ODS")
    baseline = json.loads(Path("runs/second/comparison.json").read_text())
    model_hash = file_id(run / "model.cbm")["sha256"]
    dev, holdout = [evaluate_period(run, period, model_hash, baseline[period]) for period in ("dev", "holdout")]
    early, late = (period["paired"]["mean_delta"] for period in (dev, holdout))
    mean_gain = (early + late) / 2
    report = {
        "method": METHOD, "neural_weight": NEURAL_WEIGHT, "model_sha256": model_hash,
        "reference_submission_sha256": V2_SHA, "mean_block_gain": mean_gain,
        "rule": "Recommend if both period gains are positive and their equal-weight mean is at least 0.003.",
        "recommended": early > 0 and late > 0 and mean_gain >= MIN_GAIN,
        "dev": dev, "holdout": holdout,
    }
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
