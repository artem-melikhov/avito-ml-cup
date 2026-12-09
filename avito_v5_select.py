"""Choose a v5 blend on development, then audit and export exactly that recipe."""

import argparse
import json
import re
from pathlib import Path

import polars as pl

from avito_blend import KEYS
from avito_eval import paired_bootstrap, summarize_metrics, validate_submission
from avito_final import (
    DEV_START, DEV_END, HOLDOUT_END, combine, file_id, labels, measure, scores,
    write_json, write_new,
)
from avito_teacher_eval import V2_SHA


V2_TEST = Path("submission_v2.parquet")
V2_RESULTS = Path("runs/second/comparison.json")
GRID = (0.25, 0.5, 1.0)
MIN_GAIN = 0.003


def parse_sources(values):
    result = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not path or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name):
            raise ValueError(f"Expected name=path: {value}")
        if name in {"v2", *KEYS, "target", "user_id", "timestamp"} or name in result:
            raise ValueError(f"Conflicting source name: {name}")
        result[name] = Path(path)
    return result


def read_json(path):
    return json.loads(path.read_text())


def baseline(period):
    if file_id(V2_TEST)["sha256"] != V2_SHA:
        raise ValueError("The accepted v2 file changed.")
    if period == "test":
        return scores(V2_TEST).rename({"score": "v2"})
    previous = read_json(V2_RESULTS)[period]
    tree, neural = [previous["sources"][key] for key in ("tree", "second")]
    for source in (tree, neural):
        if file_id(source["path"])["sha256"] != source["sha256"]:
            raise ValueError(f"Baseline component changed: {source['path']}")
    reference = combine(scores(tree["path"]), scores(neural["path"]), 0.25, "percentile")
    truth = (labels(tree["path"], DEV_START, DEV_END) if period == "dev"
             else labels(".avito_cache/holdout.parquet", DEV_END, HOLDOUT_END))
    frame = truth.join(reference, on=KEYS, validate="1:1").rename({"score": "v2"})
    ndcg = evaluate(frame, frame["v2"])["ndcg"].mean()
    if len(frame) != previous["rows"] or abs(ndcg - previous["second"]["blend"]["ndcg"]) > 1e-9:
        raise ValueError(f"Could not reproduce accepted v2 on {period}.")
    return frame


def predictions(period, paths):
    frame = baseline(period)
    row_count = len(frame)
    for name, path in paths.items():
        incoming = scores(path).rename({"score": name})
        if len(incoming) != row_count:
            raise ValueError(f"Unexpected number of rows in {path}.")
        frame = frame.join(incoming, on=KEYS, validate="1:1")
        if len(frame) != row_count:
            raise ValueError(f"Different candidate keys in {path}.")
    # Mixed recipes convert each signal to the same within-feed scale.
    # Keep Float64 until comparing mixed scores at submission precision.
    denominator = (pl.len().over("feed_id") - 1).clip(lower_bound=1)
    return frame.with_columns([
        ((pl.col(name).rank(method="average").over("feed_id") - 1) / denominator).alias(f"_rank_{name}")
        for name in ("v2", *paths)
    ])


def recipes(names):
    yield {"v2": 1.0}
    for name in names:
        for weight in GRID:
            yield {name: 1.0} if weight == 1 else {"v2": 1 - weight, name: weight}
    if len(names) > 1:
        weight = 1 / (1 + len(names))
        yield dict.fromkeys(("v2", *names), weight)
    if {"domain", "affinity"}.issubset(names):
        yield {"v2": 0.5, "domain": 0.25, "affinity": 0.25}


def mix(frame, weights):
    if len(weights) == 1:
        return frame[next(iter(weights))]
    weighted = pl.sum_horizontal([pl.col(f"_rank_{k}") * w for k, w in weights.items()])
    # Use the v2 raw score first for a deterministic tie-break in mixed recipes.
    sorted_scores = pl.struct(weighted.cast(pl.Float32).alias("_mixed"), *weights.keys())
    return frame.select(sorted_scores.rank("average").over("feed_id").cast(pl.Float32)).to_series()


def evaluate(frame, signal):
    return measure(frame.select("feed_id", "target").with_columns(signal.alias("score")))


def select(args):
    source_dirs = parse_sources(args.source)
    overrides = parse_sources(args.dev_file)
    if set(overrides) - source_dirs.keys():
        raise ValueError("Every dev override must have a corresponding source directory.")
    files = {name: overrides.get(name, directory / "dev.parquet") for name, directory in source_dirs.items()}
    frame = predictions("dev", files)
    before = evaluate(frame, frame["v2"])
    trials = []
    for weights in recipes(list(source_dirs)):
        after = evaluate(frame, mix(frame, weights))
        trials.append({"weights": weights, **summarize_metrics(after)["all"]})
    winner = max(trials, key=lambda trial: trial["ndcg"])
    after = evaluate(frame, mix(frame, winner["weights"]))
    result = {
        "sources": {name: str(path) for name, path in source_dirs.items()},
        "dev_files": {name: file_id(path) for name, path in files.items()},
        "v2_sha256": V2_SHA,
        "rule": "Maximize full dev NDCG. Evaluate v2 first, single challengers in input order at "
                "weights .25, .5 and 1, then an equal blend of v2 and all challengers, then "
                "a 50% v2, 25% domain, 25% affinity mixture if both challengers exist. First wins ties.",
        "recommendation_rule": "Both period deltas positive, average period delta >= 0.003, "
                               "and lower bound of the paired 95% user bootstrap on holdout above zero.",
        "trials": trials, "winner": winner, "v2": summarize_metrics(before)["all"],
        "dev_paired": paired_bootstrap(before, after, frame.select("feed_id", "user_id").unique(),
                                       n_boot=args.bootstrap),
    }
    write_json(args.run / "lock.json", result)
    print(json.dumps({key: result[key] for key in ("winner", "v2", "dev_paired")}, indent=2))


def locked_frames(args, period):
    path = args.run / "lock.json"
    lock = read_json(path)
    weights = lock["winner"]["weights"]
    paths = {name: Path(lock["sources"][name]) / f"{period}.parquet" for name in weights if name != "v2"}
    for name in paths:
        recorded = lock["dev_files"][name]
        if file_id(recorded["path"])["sha256"] != recorded["sha256"]:
            raise ValueError(f"Development results for {name} changed after selection.")
    frame = predictions(period, paths)
    return lock, paths, frame, mix(frame, weights)


def audit(args):
    lock, paths, frame, combined = locked_frames(args, "holdout")
    before, after = evaluate(frame, frame["v2"]), evaluate(frame, combined)
    pair = paired_bootstrap(before, after, frame.select("feed_id", "user_id").unique(), n_boot=args.bootstrap)
    early = lock["dev_paired"]["mean_delta"]
    late = pair["mean_delta"]
    result = {
        "lock": file_id(args.run / "lock.json"), "files": {name: file_id(path) for name, path in paths.items()},
        "v2": summarize_metrics(before)["all"], "winner": summarize_metrics(after)["all"],
        "holdout_paired": pair, "dev_gain": early, "mean_block_gain": (early + late) / 2,
        "recommended": early > 0 and late > 0 and (early + late) / 2 >= MIN_GAIN and pair["ci_low"] > 0,
    }
    write_json(args.run / "holdout.json", result)
    print(json.dumps(result, indent=2))


def export(args):
    audit_result = read_json(args.run / "holdout.json")
    if audit_result["lock"] != file_id(args.run / "lock.json"):
        raise ValueError("An audit of this development lock is required.")
    lock, paths, frame, combined = locked_frames(args, "test")
    if lock["winner"]["weights"] == {"v2": 1.0}:
        raise ValueError("The selected recipe is the existing submission_v2.parquet.")
    result = frame.select(KEYS).with_columns(combined.alias("score"))
    template = Path("sample_submission.parquet")
    validate_submission(result, template)
    write_new(args.output, lambda path: result.write_parquet(path, compression="zstd"))
    counts = validate_submission(args.output, template)
    report = {
        "lock": file_id(args.run / "lock.json"), "audit": file_id(args.run / "holdout.json"),
        "sources": {name: file_id(path) for name, path in paths.items()}, "result": file_id(args.output),
        "recommendation": audit_result["recommended"], **counts,
    }
    write_json(args.run / "submission.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/v5select"))
    commands = parser.add_subparsers(dest="cmd", required=True)
    pick = commands.add_parser("select")
    pick.add_argument("--source", action="append", required=True, help="NAME=DIR, with dev/holdout/test parquet")
    pick.add_argument("--dev-file", action="append", default=[], help="NAME=out_of_fold_dev.parquet")
    pick.add_argument("--bootstrap", type=int, default=5000)
    pick.set_defaults(action=select)
    check = commands.add_parser("audit")
    check.add_argument("--bootstrap", type=int, default=5000)
    check.set_defaults(action=audit)
    submit = commands.add_parser("export")
    submit.add_argument("--output", type=Path, default=Path("submission_v5.parquet"))
    submit.set_defaults(action=export)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
