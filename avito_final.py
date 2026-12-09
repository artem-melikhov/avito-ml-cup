"""Lock a development-selected recipe, apply it, and audit one reserved period."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import polars as pl

from avito_blend import DEV_END, DEV_START, KEYS, METHODS, MOSCOW, _align, _normalize, _scores, compare
from avito_eval import paired_bootstrap, per_feed_ndcg, summarize_metrics, validate_submission


META = ["user_id", "timestamp", "target"]
ADAPT_WEIGHTS = (0.0, 0.25, 0.5, 1.0)
# Two validation feeds cross midnight by less than a minute on September 25.
# They belong to the same late collection block; test starts September 26.
HOLDOUT_END = int(datetime(2026, 9, 26, tzinfo=MOSCOW).timestamp())


def file_id(path):
    with Path(path).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def write_new(path, save):
    """Publish a complete file, and refuse to replace an earlier lock or audit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        save(temporary)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_new(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))


def verify_period(path, start, stop):
    # Read only timestamps until the file has been identified as the requested period.
    times = pl.read_parquet(path, columns=["timestamp"])["timestamp"]
    if not len(times) or times.null_count() or times.min() < start or times.max() >= stop:
        raise ValueError(f"Rows outside the requested time range in {path}")


def scores(path, *, adapted=False):
    columns = pl.read_parquet_schema(path)
    name = "adapted" if adapted and "adapted" in columns else "score"
    frame = pl.read_parquet(path, columns=[*KEYS, name]).select(*KEYS, pl.col(name).cast(pl.Float32).alias("score"))
    if (not len(frame) or any(frame.schema[k] != pl.Int32 for k in KEYS)
            or any(frame.null_count().row(0)) or not frame["score"].is_finite().all()):
        raise ValueError(f"Invalid keys or scores in {path}")
    return frame


def labels(path, start, stop):
    verify_period(path, start, stop)
    frame = pl.read_parquet(path, columns=KEYS + META)
    if any(frame.null_count().row(0)) or not frame["target"].is_in([0, 1]).all():
        raise ValueError(f"Missing metadata or non-binary labels in {path}")
    return frame


def with_scores(labelled, predictions):
    if len(labelled) != len(predictions):
        raise ValueError("Predictions and labels have different lengths")
    result = labelled.join(predictions, on=KEYS, validate="1:1")
    if len(result) != len(labelled):
        raise ValueError("Predictions and labels have different keys")
    return result


def combine(reference, challenger, weight, method):
    if weight == 0:
        return reference
    if challenger is None:
        raise ValueError(f"Missing predictions for a component with weight {weight}")
    aligned = _align(reference, challenger)
    if 0 < weight < 1:
        aligned = _normalize(aligned, [method])
    return aligned.select(KEYS).with_columns(_scores(aligned, weight, method).cast(pl.Float32).alias("score"))


def measure(frame):
    return per_feed_ndcg(frame["feed_id"], frame["target"], frame["score"])


def select(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    paths = args.tree_dev
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Duplicate tree candidate")
    expected = labels(paths[0], DEV_START, DEV_END).sort(KEYS)
    trees = []
    for i, path in enumerate(paths):
        if i and not expected.equals(labels(path, DEV_START, DEV_END).sort(KEYS)):
            raise ValueError(f"Inconsistent development labels or keys in {path}")
        scored = with_scores(expected, scores(path))
        trees.append({**file_id(path), **summarize_metrics(measure(scored))["all"]})
    winner = max(trees, key=lambda t: t["ndcg"])
    tree_path = Path(winner["path"])
    if "timestamp" in pl.read_parquet_schema(args.neural_dev):
        verify_period(args.neural_dev, DEV_START, DEV_END)
    comparison = compare(tree_path, args.neural_dev, n_boot=args.bootstrap)
    neural_weight = comparison["recommended_weight"]
    method = comparison["recommended_method"]
    report = {
        "version": 1, "tree_dev": str(tree_path), "neural_dev": str(args.neural_dev),
        "neural_weight": neural_weight, "neural_method": method, "adapt_weight": 0.0,
        "adapt_method": "zscore", "tree_candidates": trees, "neural_source": file_id(args.neural_dev),
        "neural_selection": comparison, "bootstrap_repetitions": args.bootstrap,
        "release_guard": "Use the tree alone if the upper bound of the paired 95% holdout interval for ensemble minus tree is below zero. Otherwise release the locked ensemble.",
        "selection_rule": [
            "Highest mean full NDCG over complete development feeds selects tree (input order breaks ties).",
            "Tree-neural weight uses Sep 22 AM selection and positive paired mean on PM for confirmation.",
            "Among fixed adaptation weights with positive lower paired 95% bootstrap bound on causal late development, "
            "select highest full NDCG, preferring smaller weight for ties. Otherwise retain zero.",
        ],
    }
    if args.adapt_late:
        if "timestamp" in pl.read_parquet_schema(args.adapt_late):
            verify_period(args.adapt_late, DEV_START, DEV_END)
        per_feed = expected.select("feed_id", "user_id", "timestamp").unique()
        if per_feed.height != per_feed["feed_id"].n_unique():
            raise ValueError("Conflicting user or time within feed")
        cutoff = int(per_feed["timestamp"].sort()[len(per_feed) // 2])
        if per_feed["timestamp"].min() >= cutoff:
            raise ValueError("No earlier data for temporal adaptation")
        late_labels = expected.filter(pl.col("timestamp") >= cutoff)
        base = combine(scores(tree_path), scores(args.neural_dev), neural_weight, method)
        base = with_scores(expected, base).filter(pl.col("timestamp") >= cutoff).select(*KEYS, "score")
        external = scores(args.adapt_late, adapted=True)
        # Prohibit a selected subset of the late period, split feeds and unmatched keys.
        validate_submission(external, late_labels.select(KEYS))
        before = measure(with_scores(late_labels, base))
        trials = []
        for weight in ADAPT_WEIGHTS:
            after = measure(with_scores(late_labels, combine(base, external, weight, "zscore")))
            delta = paired_bootstrap(before, after, per_feed, n_boot=args.bootstrap)
            trials.append({"weight": weight, "metrics": summarize_metrics(after)["all"], "paired": delta})
        eligible = [t for t in trials if t["weight"] == 0 or t["paired"]["ci_low"] > 0]
        report.update(adapt_weight=max(eligible, key=lambda t: t["metrics"]["ndcg"])["weight"],
                      adapt_source=file_id(args.adapt_late), late_start_msk=datetime.fromtimestamp(cutoff, MOSCOW).isoformat(),
                      late_trials=trials)
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ("tree_dev", "neural_dev", "neural_weight", "neural_method", "adapt_weight")}))


def locked_prediction(args):
    recipe = json.loads(args.manifest.read_text())
    w, a = recipe["neural_weight"], recipe["adapt_weight"]
    if (recipe["version"] != 1 or recipe["neural_method"] not in METHODS or recipe["adapt_method"] != "zscore"
            or not 0 <= w <= 1 or a not in ADAPT_WEIGHTS):
        raise ValueError("Invalid recipe")
    if a and not args.adapt:
        raise ValueError("The locked recipe requires --adapt")
    if w and a < 1 and not args.neural:
        raise ValueError("The locked recipe requires --neural")
    tree = scores(args.base)
    base = tree
    if w and a < 1:
        base = combine(tree, scores(args.neural), w, recipe["neural_method"])
    final = combine(base, scores(args.adapt, adapted=True) if a else None, a, recipe["adapt_method"])
    return tree, final


def apply(args):
    _, result = locked_prediction(args)
    counts = validate_submission(result, args.template)
    write_new(args.output, lambda path: result.write_parquet(path, compression="zstd"))
    print(json.dumps({**counts, "manifest": file_id(args.manifest), "output": file_id(args.output)}))


def audit(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    labelled = labels(args.labels or args.base, DEV_END, HOLDOUT_END)
    tree, result = locked_prediction(args)
    validate_submission(tree, labelled.select(KEYS))
    counts = validate_submission(result, labelled.select(KEYS))
    if args.final:
        provided = scores(args.final)
        joined = _align(result, provided)
        if not (joined["score"] == joined["challenger"]).all():
            raise ValueError("Provided final predictions differ from the locked recipe")
    before = measure(with_scores(labelled, tree))
    after = measure(with_scores(labelled, result))
    meta = labelled.select("feed_id", "user_id").unique()
    report = {
        "manifest": file_id(args.manifest), "base": file_id(args.base), **counts,
        "tree": summarize_metrics(before)["all"], "final": summarize_metrics(after)["all"],
        "paired_vs_tree": paired_bootstrap(before, after, meta, n_boot=args.bootstrap),
        "sources": {key: file_id(value) for key in ("labels", "neural", "adapt", "final")
                    if (value := getattr(args, key)) is not None},
    }
    if args.control:
        control = measure(with_scores(labelled, scores(args.control)))
        report["control"] = summarize_metrics(control)["all"]
        report["control_source"] = file_id(args.control)
        report["paired_vs_control"] = paired_bootstrap(control, after, meta, n_boot=args.bootstrap)
    write_json(args.output, report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    choose = sub.add_parser("select")
    choose.add_argument("--tree-dev", type=Path, action="append", required=True)
    choose.add_argument("--neural-dev", type=Path, required=True)
    choose.add_argument("--adapt-late", type=Path)
    choose.add_argument("--bootstrap", type=int, default=1000)
    choose.add_argument("--output", type=Path, required=True)
    choose.set_defaults(action=select)
    for command, action in (("apply", apply), ("audit", audit)):
        step = sub.add_parser(command)
        step.add_argument("--manifest", type=Path, required=True)
        step.add_argument("--base", type=Path, required=True)
        step.add_argument("--neural", type=Path)
        step.add_argument("--adapt", type=Path)
        step.add_argument("--output", type=Path, required=True)
        if command == "apply":
            step.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
        else:
            step.add_argument("--labels", type=Path)
            step.add_argument("--final", type=Path)
            step.add_argument("--control", type=Path, help="Additional predeclared baseline on the same feeds")
            step.add_argument("--bootstrap", type=int, default=1000)
        step.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
