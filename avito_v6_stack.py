"""Fit, audit, and export a v6 challenger against the fixed v5 stack."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from shutil import copyfile

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from threadpoolctl import threadpool_limits

from avito_eval import paired_bootstrap, per_feed_ndcg, validate_submission
from avito_final import file_id, scores, write_json
from avito_rank import atomic_output
from avito_v5_domain import DIR, Inputs
from avito_v5_domain_logit import fit, predict
from avito_v6_priors import PATH as PRIOR_PATH, PriorFeatures
from avito_v6_ranker import RUN as LARGE
from avito_v6_semantic import RUN as METRIC
import avito_v5_stack as stack


RUN = Path("runs/v6")
V5 = Path("runs/v5stack_fast")
GRAPH = Path("runs/v6graph")
OFFSET = Path("runs/v5offset")
KEYS = ["feed_id", "item_id"]
SEMANTIC = "hist_cosine_top3_mean_32"
V5_RANKERS = {name: path for name, path in stack.RANKERS.items() if name != "scaled_cb"}
RECIPES = ("context", "graph", "graph_context", "prior", "prior_context", "hierarchy", "prior_hierarchy",
           "semantic", "prior_semantic", "pairwise", "pairwise_prior", "trees", "trees_prior",
           "trees_semantic", "smooth", "smooth_prior", "smooth_semantic", "large",
           "large_prior_semantic", "offset", "offset_prior_semantic")


def group_bounds(meta):
    feeds = meta["feed_id"].to_numpy()
    return np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1, len(feeds)]


def quantile_scores(meta, numbers, names):
    columns = [f"x{i}" for i in range(len(names))]
    ranks = pl.DataFrame(numbers, schema=columns, orient="row").with_columns(meta["feed_id"])
    return ranks.select(
        ((pl.col(name).rank(method="average").over("feed_id") - .5) / pl.len().over("feed_id"))
        .cast(pl.Float32)
        for name in columns
    ).to_numpy(order="c")


def context_features(meta, design, base, names):
    raw_names = ["f1", "f2", "f3", "f4", "f5", "embedding_cosine", SEMANTIC, "prior_item_rate"]
    numeric = design[:, [names.index(name) for name in raw_names]]
    q = quantile_scores(meta, numeric, raw_names)
    normal = ndtri(q)
    rankers = design[:, [names.index(name) for name in (
        "tree", "neural", "v4", "scaled_xendcg_normal", "embedding_normal", "exposure_normal"
    )]]
    # Normalize all models in the same way before measuring their agreement.
    model_q = quantile_scores(meta, rankers, range(rankers.shape[1]))
    model_norm = ndtri(model_q)
    mean = model_norm.mean(axis=1)
    uncertainty = model_norm.std(axis=1)
    top_votes = (model_q > .9).mean(axis=1)
    bounds = group_bounds(meta)
    sizes = np.repeat(np.diff(bounds), np.diff(bounds))
    long = np.log1p(sizes / 75).astype(np.float32)
    cold = design[:, names.index("zero_prior")]
    extras = np.column_stack([
        normal, normal[:, 0] * normal[:, 5], normal[:, 5] * normal[:, 6],
        normal[:, 0] * base, cold * normal[:, 6], model_norm.min(axis=1),
        model_norm.max(axis=1), mean, uncertainty, top_votes,
        mean * long, uncertainty * base, top_votes * long,
    ]).astype(np.float32, copy=False)
    return extras, [f"context_rank_{name}" for name in raw_names] + [
        "context_numeric_embedding", "context_embedding_history", "context_numeric_base",
        "context_cold_history", "context_model_min", "context_model_max", "context_model_mean",
        "context_model_spread", "context_model_top_votes", "context_long_mean",
        "context_spread_base", "context_long_top_votes",
    ]


def graph_features(meta, raw, base):
    names = [name for name in raw.columns if name not in KEYS]
    matrix = raw.select(names).to_numpy(order="c")
    support = matrix[:, names.index("graph_support")] > 0
    hist = matrix[:, names.index("graph_history_coverage")] > 0
    bounds = group_bounds(meta)
    group_sizes = np.diff(bounds)
    long = np.log1p(np.repeat(group_sizes, group_sizes) / 75).astype(np.float32)
    profile = matrix[:, names.index("graph_profile")]
    maximum = matrix[:, names.index("graph_max")]
    vote = matrix[:, names.index("graph_vote")]
    extras = [support, hist, profile * base, maximum * long, vote * long]
    return np.column_stack([matrix, *extras]).astype(np.float32), [
        *names, "graph_supported", "graph_has_history", "graph_profile_base", "graph_max_long",
        "graph_vote_long",
    ]


def hierarchy_features(meta, design, base, names):
    category = design[:, names.index("category_0"):names.index("category_53") + 1].argmax(axis=1)
    signals = ["base", "neural", "embedding_normal", "hist_cosine_top3_mean_32", "f1"]
    values = [base, *[design[:, names.index(name)] for name in signals[1:]]]
    signal_names = [f"hierarchy_{name}" for name in signals]
    groups = ["feed_id", "category"]
    df = pl.DataFrame(dict(zip(signal_names, values))).with_columns(
        meta["feed_id"], pl.Series("category", category)
    )
    length = pl.len().over("feed_id")
    count = pl.len().over(groups)
    mass = (pl.col(signal_names[0]) - pl.col(signal_names[0]).max().over("feed_id")).exp()
    columns = [
        (count / length).alias("hierarchy_share"),
        (mass.sum().over(groups) / mass.sum().over("feed_id")).alias("hierarchy_base_mass"),
        (pl.col("category").n_unique().over("feed_id").cast(pl.Float32).log1p()).alias("hierarchy_categories"),
    ]
    for name in signal_names:
        top = pl.col(name).max().over(groups)
        mean = pl.col(name).mean().over(groups)
        columns.extend(((top - pl.col(name).max().over("feed_id")).alias(name + "_peak"),
                        (pl.col(name) - mean).alias(name + "_relative"),
                        (mean - pl.col(name).mean().over("feed_id")).alias(name + "_category_mean")))
    extra = df.select(column.cast(pl.Float32) for column in columns)
    return extra.to_numpy(order="c"), extra.columns


@dataclass
class Batch:
    meta: pl.DataFrame
    design: np.ndarray
    base: np.ndarray
    names: list

    def slice(self, start, stop):
        return Batch(self.meta.slice(start, stop - start), self.design[start:stop], self.base[start:stop], self.names)


def merge(parts):
    return Batch(pl.concat([p.meta for p in parts]), np.concatenate([p.design for p in parts]),
                 np.concatenate([p.base for p in parts]), parts[0].names)


def complete_batches(period, state):
    # Only this process switches to the exact recipe shipped in v5.
    stack.RANKERS = V5_RANKERS
    tail = None
    for values in stack.enriched(period, state):
        block = Batch(*values)
        if tail is not None:
            block = merge([tail, block])
        stop = int(group_bounds(block.meta)[-2])
        if stop:
            yield block.slice(0, stop)
        tail = block.slice(stop, len(block.meta))
    if tail is not None:
        yield tail


def project_score_features(block, values):
    incoming = block.meta.select(KEYS).join(
        values, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if incoming.null_count().sum_horizontal()[0]:
        raise ValueError("Missing aligned semantic distance features")
    names = [name for name in incoming.columns if name not in KEYS]
    raw = incoming.select(names).to_numpy(order="c")
    normalized = ndtri(quantile_scores(block.meta, raw, names))
    return np.column_stack([raw, normalized]), names + [name + "_rank" for name in names]


def add_features(block, recipe, graph=None, priors=None, metric=None, large=None, offset=None):
    matrices, names = [block.design], list(block.names)
    if "context" in recipe:
        extra, columns = context_features(block.meta, block.design, block.base, block.names)
        matrices.append(extra)
        names.extend(columns)
    if "graph" in recipe:
        incoming = block.meta.select(KEYS).join(
            graph, on=KEYS, how="left", validate="1:1", maintain_order="left"
        )
        if incoming.null_count().sum_horizontal()[0] or len(incoming) != len(block.meta):
            raise ValueError("Missing aligned graph features")
        extra, columns = graph_features(block.meta, incoming, block.base)
        matrices.append(extra)
        names.extend(columns)
    if "prior" in recipe:
        matrices.append(priors.features(block.meta, block.design, block.names))
        names.extend(priors.names)
    if "hierarchy" in recipe:
        extra, columns = hierarchy_features(block.meta, block.design, block.base, block.names)
        matrices.append(extra)
        names.extend(columns)
    if "semantic" in recipe:
        extra, columns = project_score_features(block, metric)
        matrices.append(extra)
        names.extend(columns)
    if "large" in recipe:
        extra, columns = project_score_features(block, large)
        matrices.append(extra)
        names.extend(columns)
    if "offset" in recipe:
        extra, columns = project_score_features(block, offset)
        matrices.append(extra)
        names.extend(columns)
    return Batch(block.meta, np.column_stack(matrices), block.base, names)


def report(meta, reference, candidate, n_boot=1000):
    feeds, target = meta["feed_id"], meta["target"]
    before = per_feed_ndcg(feeds, target, reference)
    after = per_feed_ndcg(feeds, target, candidate)
    groups = meta.select("feed_id", "user_id").unique()
    result = paired_bootstrap(before, after, groups, n_boot=n_boot)
    long = pl.col("candidates") > 150
    result.update(
        v5=float(before["ndcg"].mean()), v6=float(after["ndcg"].mean()),
        long_feeds=before.filter(long).height,
        long_delta=float(after.filter(long)["ndcg"].mean() - before.filter(long)["ndcg"].mean()),
    )
    return result


def pairwise_refit(batch, model, selected):
    """Apply a regularized correction that favors pairs with large NDCG impact."""
    design = batch.design[selected]
    meta = batch.meta.filter(selected)
    base = batch.base[selected]
    logits = predict(design, base, model)
    target = meta["target"].to_numpy()
    bounds = group_bounds(meta)
    discount = 1 / np.log2(np.arange(np.diff(bounds).max()) + 2)
    ideal = np.r_[0, discount.cumsum()]
    pos, neg, weights = [], [], []
    for start, end in zip(bounds[:-1], bounds[1:]):
        labels = target[start:end]
        ranking = np.lexsort((labels, -logits[start:end]))
        positive = np.flatnonzero(labels[ranking])
        negative = np.flatnonzero(~labels[ranking].astype(bool))[:32]
        if not len(negative):
            continue
        pos.append(start + ranking[np.repeat(positive, len(negative))])
        neg.append(start + ranking[np.tile(negative, len(positive))])
        weights.append((np.abs(discount[positive, None] - discount[negative])
                        / ideal[len(positive)]).ravel())
    p, n = np.concatenate(pos), np.concatenate(neg)
    weight = np.concatenate(weights).astype(np.float32)
    weight /= weight.sum()
    standardized = np.clip((design - model["center"]) / model["scale"], -8, 8)
    del design
    difference = standardized[p] - standardized[n]
    margin = logits[p] - logits[n]
    penalty = .15

    def objective(coef):
        coef = coef.astype(np.float32)
        scores = margin + difference @ coef
        cost = np.logaddexp(0., -scores) @ weight + penalty * (coef @ coef) / 2
        grad = difference.T @ (-weight * expit(-scores)) + penalty * coef
        return float(cost), grad.astype(np.float64)

    result = minimize(objective, np.zeros(difference.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 35, "ftol": 1.e-8})
    return {**model, "coef": model["coef"] + result.x.astype(np.float32)}


def fit_recipe(batch, selected, recipe):
    penalty = .035 if "smooth" in recipe else .013
    model = fit(batch.design, batch.base, batch.meta, selected, batch.names, penalty=penalty)
    if "pairwise" in recipe:
        return pairwise_refit(batch, model, selected)
    if "trees" in recipe:
        design = batch.design[selected]
        meta = batch.meta.filter(selected)
        data = lgb.Dataset(design, label=meta["target"].to_numpy(), group=np.diff(group_bounds(meta)),
                           init_score=predict(design, batch.base[selected], model),
                           feature_name=batch.names)
        params = {
            "objective": "lambdarank", "metric": "None", "lambdarank_truncation_level": 64,
            "learning_rate": .04, "max_depth": 3, "num_leaves": 8, "min_data_in_leaf": 900,
            "lambda_l2": 10., "max_bin": 63, "feature_fraction": .85, "num_threads": 4,
            "force_col_wise": True, "verbosity": -1, "seed": 629,
        }
        model["trees"] = lgb.train(params, data, num_boost_round=100).model_to_string()
    return model


def tree_model(model):
    return lgb.Booster(model_str=str(model["trees"])) if "trees" in model else None


def rank_predictions(design, base, model, trees):
    output = predict(design, base, model)
    if trees is not None:
        output += trees.predict(design, num_threads=4).astype(np.float32)
    return output


def fold_predictions(batch, selected, output, recipe=""):
    model = fit_recipe(batch, ~selected, recipe)
    output[selected] = rank_predictions(batch.design[selected], batch.base[selected], model, tree_model(model))


def train(run, recipe, state):
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe: {recipe}")
    graph = pl.read_parquet(GRAPH / "dev_graph.parquet") if "graph" in recipe else None
    priors = PriorFeatures() if "prior" in recipe else None
    metric = pl.read_parquet(METRIC / "dev_metric.parquet") if "semantic" in recipe else None
    large = scores(LARGE / "dev.parquet").rename({"score": "v6_large"}) if "large" in recipe else None
    offset = scores(OFFSET / "dev.parquet").rename({"score": "train_offset"}) if "offset" in recipe else None
    base = merge(list(complete_batches("dev", state)))
    batch = add_features(base, recipe, graph, priors, metric, large, offset)
    meta = batch.meta
    users = meta["user_id"].to_numpy().astype(np.int64)
    feeds = meta["feed_id"].to_numpy().astype(np.int64)
    fold = pl.Series(np.where(users > 0, users, -(feeds + 1))).hash(seed=129).to_numpy() % 3
    oof = np.empty(len(meta), np.float32)
    for index in range(3):
        fold_predictions(batch, fold == index, oof, recipe)
    reference = meta.select(KEYS).join(
        scores(V5 / "dev.parquet"), on=KEYS, how="left", validate="1:1", maintain_order="left"
    )["score"]
    times = meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    later = meta["timestamp"].to_numpy() >= np.median(times)
    temporal_base = np.empty(len(meta), np.float32)
    temporal = np.empty(len(meta), np.float32)
    fold_predictions(base, later, temporal_base)
    fold_predictions(batch, later, temporal, recipe)
    summary = {
        "recipe": recipe, "features": batch.names,
        "oof": report(meta, reference, oof),
        "forward": report(meta.filter(later), temporal_base[later], temporal[later]),
    }
    model = fit_recipe(batch, np.ones(len(meta), dtype=bool), recipe)
    with atomic_output(run / f"{recipe}.npz") as path, path.open("wb") as stream:
        np.savez(stream, **model)
    write_json(run / f"{recipe}.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2), flush=True)


def lock(run, recipes):
    trials = [json.loads((run / f"{recipe}.json").read_text()) for recipe in recipes]
    viable = [s for s in trials if min(s["oof"]["mean_delta"], s["forward"]["mean_delta"]) > 0]
    if not viable:
        raise ValueError("No candidate improved both development checks")
    winner = max(viable, key=lambda s: (s["oof"]["mean_delta"] + s["forward"]["mean_delta"]) / 2)
    recipe = winner["recipe"]
    locked = {"recipe": recipe, "model": file_id(run / f"{recipe}.npz"),
              "trials": [file_id(run / f"{name}.json") for name in recipes],
              "basis": file_id(GRAPH / "graph.npz") if "graph" in recipe else None,
              "priors": file_id(PRIOR_PATH) if "prior" in recipe else None,
              "metric": file_id(METRIC / "metric.npz") if "semantic" in recipe else None,
              "large": file_id(LARGE / "model.txt") if "large" in recipe else None,
              "offset": file_id(OFFSET / "model.cbm") if "offset" in recipe else None,
              "reference": file_id(Path("submission_v5.parquet"))}
    write_json(run / "lock.json", locked)
    print("Selected", recipe, flush=True)


def apply(run, period, state):
    locked = json.loads((run / "lock.json").read_text())
    recipe = locked["recipe"]
    model_path = run / f"{recipe}.npz"
    if file_id(model_path) != locked["model"]:
        raise ValueError("Locked model changed")
    if locked["basis"] and file_id(GRAPH / "graph.npz") != locked["basis"]:
        raise ValueError("Locked graph changed")
    if locked["priors"] and file_id(PRIOR_PATH) != locked["priors"]:
        raise ValueError("Locked item priors changed")
    if locked["metric"] and file_id(METRIC / "metric.npz") != locked["metric"]:
        raise ValueError("Locked semantic metric changed")
    if locked["large"] and file_id(LARGE / "model.txt") != locked["large"]:
        raise ValueError("Locked large ranker changed")
    if locked["offset"] and file_id(OFFSET / "model.cbm") != locked["offset"]:
        raise ValueError("Locked exposure ranker changed")
    if file_id(Path("submission_v5.parquet")) != locked["reference"]:
        raise ValueError("Accepted v5 reference changed")
    summary = json.loads((run / f"{recipe}.json").read_text())
    if file_id(run / f"{recipe}.json") not in locked["trials"]:
        raise ValueError("Locked recipe report changed")
    with np.load(model_path) as archive:
        model = dict(archive)
    trees = tree_model(model)
    graph = pl.read_parquet(GRAPH / f"{period}_graph.parquet") if "graph" in recipe else None
    priors = PriorFeatures() if "prior" in recipe else None
    metric = pl.read_parquet(METRIC / f"{period}_metric.parquet") if "semantic" in recipe else None
    large = scores(LARGE / f"{period}.parquet").rename({"score": "v6_large"}) if "large" in recipe else None
    offset = scores(OFFSET / f"{period}.parquet").rename({"score": "train_offset"}) if "offset" in recipe else None
    outputs = []
    for block in complete_batches(period, state):
        batch = add_features(block, recipe, graph, priors, metric, large, offset)
        if batch.names != summary["features"]:
            raise ValueError("Prediction schema differs from training")
        values = rank_predictions(batch.design, batch.base, model, trees).astype(np.float32)
        outputs.append(batch.meta.select(KEYS).with_columns(pl.Series("score", values)))
    result = pl.concat(outputs)
    if period == "test":
        validate_submission(result, "sample_submission.parquet")
    with atomic_output(run / f"{period}.parquet") as path:
        result.write_parquet(path, compression="zstd")


def audit(run):
    truth = pl.read_parquet(".avito_cache/holdout_fullprior.parquet", columns=KEYS + ["user_id", "target"])
    v5 = scores(V5 / "holdout.parquet").rename({"score": "v5"})
    v6 = scores(run / "holdout.parquet").rename({"score": "v6"})
    data = truth.join(v5, on=KEYS, validate="1:1").join(v6, on=KEYS, validate="1:1")
    if len(data) != len(truth):
        raise ValueError("Holdout predictions have different keys")
    result = report(data, data["v5"], data["v6"], n_boot=5000)
    result["recommended"] = result["ci_low"] > 0
    result["lock"] = file_id(run / "lock.json")
    result["reference_scores"] = file_id(V5 / "holdout.parquet")
    result["candidate_scores"] = file_id(run / "holdout.parquet")
    write_json(run / "holdout.json", result)
    print(json.dumps(result, indent=2), flush=True)


def export(run, output, experimental=False):
    result = json.loads((run / "holdout.json").read_text())
    if result["lock"] != file_id(run / "lock.json") or result["candidate_scores"] != file_id(run / "holdout.parquet"):
        raise ValueError("Release requires a matching holdout audit")
    if not result["recommended"] and not experimental:
        raise ValueError("The holdout does not establish a gain. Use --experimental to export for review")
    if output.exists():
        raise FileExistsError(output)
    source = run / "test.parquet"
    stats = validate_submission(source, "sample_submission.parquet")
    with atomic_output(output) as path:
        copyfile(source, path)
    write_json(run / "submission.json", {"file": file_id(output), "source": file_id(source),
                                          "recommended": result["recommended"], **stats})
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "lock", "holdout", "test", "audit", "export"])
    parser.add_argument("--recipe", choices=RECIPES, nargs="+", default=["context"])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=Path("submission_v6.parquet"))
    parser.add_argument("--experimental", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.command == "lock":
        lock(args.run, args.recipe)
    elif args.command == "audit":
        audit(args.run)
    elif args.command == "export":
        export(args.run, args.output, args.experimental)
    else:
        with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
            state = Inputs(archive)
            if args.command == "train":
                for recipe in args.recipe:
                    train(args.run, recipe, state)
            else:
                apply(args.run, args.command, state)


if __name__ == "__main__":
    main()
