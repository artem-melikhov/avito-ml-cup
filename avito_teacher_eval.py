"""Select the position teacher's weight on dev, then measure it against v2 on holdout."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from avito_eval import paired_bootstrap, summarize_metrics
from avito_final import (
    DEV_END, DEV_START, HOLDOUT_END, combine, file_id, labels, measure, scores,
    with_scores, write_json,
)


WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
MIN_GAIN = 0.003
V2_SHA = "ba4bde3b55f5f916c445e415b7d6378d963ca00ede9103cd0e2aa7ad38e5d81b"


def evaluate(period, run, teacher_sha, previous, weights):
    tree, neural = (Path(previous["sources"][key]["path"]) for key in ("tree", "second"))
    for key, path in (("tree", tree), ("second", neural)):
        if file_id(path)["sha256"] != previous["sources"][key]["sha256"]:
            raise ValueError(f"Cached {key} predictions changed: {path}")
    teacher_path = run / f"{period}.parquet"
    meta = pq.read_schema(teacher_path).metadata or {}
    if meta.get(b"position_teacher_sha256") != teacher_sha.encode():
        raise ValueError(f"Teacher model identity mismatch: {teacher_path}")
    if period == "dev":
        truth = labels(tree, DEV_START, DEV_END)
    else:
        truth = labels(Path(".avito_cache/holdout.parquet"), DEV_END, HOLDOUT_END)
    ref = combine(scores(tree), scores(neural), 0.25, "percentile")
    teacher = scores(teacher_path)
    baseline = measure(with_scores(truth, ref))
    v2 = summarize_metrics(baseline)["all"]
    if abs(v2["ndcg"] - previous["second"]["blend"]["ndcg"]) > 1e-9:
        raise ValueError(f"Reconstructed v2 quality differs on {period}")
    trials = []
    strongest = None
    best_metrics = None
    for weight in weights:
        metrics = measure(with_scores(truth, combine(ref, teacher, weight, "percentile")))
        stats = summarize_metrics(metrics)["all"]
        trial = {"weight": weight, **stats, "delta": stats["ndcg"] - v2["ndcg"]}
        trials.append(trial)
        if strongest is None or trial["ndcg"] > strongest["ndcg"]:
            strongest, best_metrics = trial, metrics
    paired = paired_bootstrap(baseline, best_metrics, truth.select("feed_id", "user_id").unique(), n_boot=5000)
    return {
        "rows": len(truth), "v2": v2, "trials_with_teacher": trials,
        "selected": strongest, "paired": paired, "teacher_source": file_id(teacher_path),
        "v2_tree_source": file_id(tree), "v2_neural_source": file_id(neural),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/position_teacher"))
    args = parser.parse_args()
    dest = args.run / "comparison.json"
    if dest.exists():
        raise FileExistsError(dest)
    if file_id("submission_v2.parquet")["sha256"] != V2_SHA:
        raise ValueError("The reference submission must be the accepted v2.")
    previous = json.loads(Path("runs/second/comparison.json").read_text())
    teacher_sha = file_id(args.run / "model.cbm")["sha256"]
    dev = evaluate("dev", args.run, teacher_sha, previous["dev"], WEIGHTS[1:])
    weight = dev["selected"]["weight"]
    late = evaluate("holdout", args.run, teacher_sha, previous["holdout"], [weight])
    early_gain, late_gain = (part["paired"]["mean_delta"] for part in (dev, late))
    avg = (early_gain + late_gain) / 2
    report = {
        "method": "percentile", "teacher_weight": weight, "weight_grid": WEIGHTS,
        "dev_winner_including_v2": weight if dev["selected"]["ndcg"] > dev["v2"]["ndcg"] else 0.0,
        "selection": "The requested experimental file uses the best strictly positive teacher weight "
                     "by full dev NDCG, with ties going to the smaller weight. One fixed weight is measured on holdout.",
        "rule": "Recommend when both deltas are positive, mean block delta >= 0.003, and holdout lower 95% bound > 0.",
        "mean_block_gain": avg,
        "recommended": early_gain > 0 and late_gain > 0 and avg >= MIN_GAIN and late["paired"]["ci_low"] > 0,
        "teacher_sha256": teacher_sha, "reference_submission_sha256": V2_SHA, "dev": dev, "holdout": late,
    }
    write_json(dest, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
