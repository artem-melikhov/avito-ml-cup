"""Fit and audit ranking corrections whose weights vary with the feed."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from avito_eval import validate_submission
from avito_final import file_id, write_json, write_new
from avito_rank import atomic_output
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import DIR, Inputs, group_bounds, merge, quantile_scores, report
from avito_v7_compare import inputs, metrics, ref_scores, user_folds
import avito_v7_category as category
import avito_v7_cold_gate as cold_gate


RUN = Path("runs/v7gate")
V6_DEV = Path("runs/v7slate/v6_dev.parquet")
V6_HOLDOUT = Path("runs/v6/holdout.parquet")
V6_SUBMISSION = Path("submission_v6.parquet")
JOINT = {
    "dev": Path("runs/v7joint/stage_16_dev.parquet"),
    "holdout": Path("runs/v7joint/raw_holdout.parquet"),
    "test": Path("runs/v7joint/raw_test.parquet"),
}
NEIGHBOR = Path("runs/neighbor_rank")
MIN_DELTA = .003
KEYS = ["feed_id", "item_id"]
EXPERTS = ("tree", "neural", "v4", "scaled_xendcg_normal", "embedding_normal", "exposure_normal")
RECIPES = ("shared", "feed_gate", "item_gate")
DUAL_RECIPES = ("dual", "history_dual")
RESIDUAL_RECIPE = "residual"
SCORE_GAP_RECIPE = "score_gaps"
COMPOSITION_RECIPE = "composition_weighted"
PROBABILITY_RECIPES = {"probability": 1.25, "probability_sharp": 2.0}
PENALTY = {"shared": .028, "feed_gate": .075, "item_gate": .075, "dual": .075, "history_dual": .075}


def joint_path(period, source):
    if source is None:
        return JOINT[period]
    if file_id(source["path"]) != source:
        raise ValueError("The selected joint ranker changed")
    manifest = Path(source["path"])
    if period == "dev":
        entry = json.loads(manifest.read_text())["winner"]["signal"]
    elif period == "holdout":
        provenance = json.loads((manifest.parent / "holdout_source.json").read_text())
        origin = provenance["lock"]
        if origin["sha256"] != source["sha256"] or Path(origin["path"]).resolve() != manifest.resolve():
            raise ValueError("The joint holdout scores came from another ranker")
        entry = provenance["raw_prediction"]
    else:
        return manifest.parent / "raw_test.parquet"
    path = Path(entry["path"])
    if file_id(path) != entry:
        raise ValueError("The selected joint predictions changed")
    return path


def load_sources(period, joint=None, complement=None):
    sources = [pl.read_parquet(joint_path(period, joint)),
               pl.read_parquet(NEIGHBOR / f"{period}_features.parquet")]
    if complement is not None:
        sources.append(pl.read_parquet(joint_path(period, complement)))
        sources.append(pl.read_parquet(f".avito_cache/{period}_fullprior.parquet", columns=["feed_id", "history_size"])
                       .unique())
    return sources


def align(meta, source):
    frame = meta.select(KEYS).join(source, on=KEYS, how="left", validate="1:1", maintain_order="left")
    values = frame.drop(KEYS).to_numpy(order="c")
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite expert predictions")
    return values


def feed_mean(array, starts, lengths):
    total = np.add.reduceat(array, starts, axis=0)
    weights = lengths.reshape((-1,) + (1,) * (array.ndim - 1))
    return total / weights


def design(batch, current, sources, recipe):
    meta = batch.meta
    lengths = np.diff(group_bounds(meta))
    starts = group_bounds(meta)[:-1]
    owner = np.repeat(np.arange(len(lengths)), lengths)
    names = {name: i for i, name in enumerate(batch.names)}
    cold = batch.design[:, names["zero_prior"]]
    raw_joint = align(meta, sources[0])[:, 0]
    near = align(meta, sources[1])
    scores = [current, batch.design[:, [names[name] for name in EXPERTS]]]
    if recipe in DUAL_RECIPES:
        scores.append(align(meta, sources[2])[:, 0])
    experts = np.column_stack([*scores, raw_joint, near[:, 0]])
    order = quantile_scores(meta, experts, range(experts.shape[1]))
    relative = ndtri(order[:, 1:]) - ndtri(order[:, :1])
    if recipe == "shared":
        extra_raw = np.column_stack([raw_joint, near])
        extra_rank = ndtri(quantile_scores(meta, extra_raw, range(extra_raw.shape[1])))
        features = np.column_stack([extra_raw, extra_rank, relative[:, -2:],
                                    cold[:, None] * relative[:, -2:]])
    else:
        history = np.maximum(0, batch.design[starts, names["history_size"]]) if "history_size" in names else None
        cold_share = feed_mean(cold, starts, lengths)
        agree = feed_mean(np.abs(relative), starts, lengths)
        dispersion = feed_mean(relative.std(axis=1), starts, lengths)
        margin = np.maximum.reduceat(current, starts) - feed_mean(current, starts, lengths)
        context = np.column_stack([np.log1p(lengths), cold_share, dispersion, margin])
        if history is not None:
            context = np.column_stack([context, np.log1p(history)])
        if recipe == "history_dual":
            hist = meta.select("feed_id")[starts].join(
                sources[3], on="feed_id", how="left", maintain_order="left", validate="1:1"
            )["history_size"].to_numpy()
            if not np.isfinite(hist).all():
                raise ValueError("Missing history lengths")
            context = np.column_stack([context, np.log1p(hist), hist > 32, hist > 128])
        # Weight each expert differently for long, cold, or disputed feeds.
        features = np.column_stack([
            relative, relative * agree[owner],
            (relative[:, :, None] * context[owner, None, :]).reshape(len(meta), -1),
        ])
        if recipe == "item_gate":
            strongest = relative.max(axis=1)
            votes = (order[:, 1:] > .85).mean(axis=1)
            features = np.column_stack([
                features, cold[:, None] * relative, relative * order[:, :1], strongest,
                votes, votes * cold, near[:, :3], raw_joint,
            ])
    features = features.astype(np.float32, copy=False)
    return features, [f"gate_{i}" for i in range(features.shape[1])]


def mixture_inputs(batch, current, sources, recipe):
    names = {name: i for i, name in enumerate(batch.names)}
    scores = np.column_stack([
        current, batch.design[:, [names[name] for name in EXPERTS]],
        align(batch.meta, sources[0])[:, 0], align(batch.meta, sources[1])[:, 0],
    ])
    quantiles = ndtri(quantile_scores(batch.meta, scores, range(scores.shape[1])))
    bounds = group_bounds(batch.meta)
    lengths, starts = np.diff(bounds), bounds[:-1]
    owner = np.repeat(np.arange(len(lengths)), lengths)
    deviation = np.abs(quantiles[:, 1:] - quantiles[:, :1])
    cold = batch.design[:, names["zero_prior"]]
    context = np.column_stack([
        np.log1p(lengths), feed_mean(cold, starts, lengths), feed_mean(deviation, starts, lengths),
        np.maximum.reduceat(current, starts) - feed_mean(current, starts, lengths),
    ]).astype(np.float32)
    logits = quantiles * PROBABILITY_RECIPES[recipe]
    logits[:, 0] = current
    logits -= np.maximum.reduceat(logits, starts, axis=0)[owner]
    prob = np.exp(logits)
    prob /= np.add.reduceat(prob, starts, axis=0)[owner]
    return context, prob, starts, owner


def mixture_weights(context, coef):
    bias = np.r_[0., np.full(coef.shape[1] - 1, -5.)]
    scores = context @ coef + bias
    scores -= scores.max(axis=1, keepdims=True)
    exponent = np.exp(scores)
    return exponent / exponent.sum(axis=1, keepdims=True)


def standardized(context, center, scale):
    x = np.clip((context - center) / scale, -5, 5)
    return np.column_stack([np.ones(len(x)), x])


def fit_mixture(batch, current, sources, train, recipe):
    context, prob, starts, owner = mixture_inputs(batch, current, sources, recipe)
    retained = np.unique(owner[train])
    center = context[retained].mean(axis=0)
    scale = np.maximum(context[retained].std(axis=0), 1.e-3)
    x = standardized(context, center, scale)
    target = batch.meta["target"].to_numpy() > 0
    positive = target & train
    feed_ids = owner[positive]
    counts = np.add.reduceat(target, starts)
    ideal = np.r_[0., (1 / np.log2(np.arange(counts.max()) + 2)).cumsum()]
    weight = 1 / ideal[counts[feed_ids]]
    weight /= weight.sum()
    alternatives = prob[positive].astype(np.float64)
    shape = x.shape[1], alternatives.shape[1]
    penalty = .006

    def objective(parameters):
        coef = parameters.reshape(shape)
        prior = mixture_weights(x, coef)[feed_ids]
        predictions = (prior * alternatives).sum(axis=1)
        responsibility = prior * alternatives / predictions[:, None]
        grad = x[feed_ids].T @ (weight[:, None] * (prior - responsibility))
        value = -np.log(predictions) @ weight + penalty * (parameters @ parameters) / 2
        return value, grad.ravel() + penalty * parameters

    result = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 80, "ftol": 1.e-10})
    return {"scale": scale, "center": center, "coef": result.x.reshape(shape)}


def predict_mixture(batch, current, sources, state, recipe):
    context, prob, _, owner = mixture_inputs(batch, current, sources, recipe)
    weights = mixture_weights(standardized(context, state["center"], state["scale"]), state["coef"])
    return (prob * weights[owner]).sum(axis=1).astype(np.float32)


def residual_inputs(batch, current, sources):
    old_features, old_names = design(batch, current, [sources[2], sources[1]], "feed_gate")
    new = align(batch.meta, sources[0])[:, 0]
    previous = align(batch.meta, sources[2])[:, 0]
    ranks = ndtri(quantile_scores(batch.meta, np.column_stack([new, previous]), range(2)))
    shift = np.column_stack([new - previous, ranks[:, 0] - ranks[:, 1]])
    cold = batch.design[:, batch.names.index("zero_prior")]
    size = batch.meta.select(pl.len().over("feed_id")).to_series().to_numpy()
    features = np.column_stack([shift, shift * cold[:, None], shift * np.log1p(size[:, None]),
                                shift * ranks[:, 1:2]]).astype(np.float32)
    names = [f"change_{index}" for index in range(features.shape[1])]
    return old_features, old_names, features, names


def score_gap_inputs(batch, current, sources):
    anchor, anchor_names = design(batch, current, sources, "feed_gate")
    scores = np.column_stack([current, align(batch.meta, sources[0])[:, 0]])
    bounds = group_bounds(batch.meta)
    lengths, starts = np.diff(bounds), bounds[:-1]
    owner = np.repeat(np.arange(len(lengths)), lengths)
    centered = scores - feed_mean(scores, starts, lengths)[owner]
    spread = np.sqrt(feed_mean(centered ** 2, starts, lengths))
    z = centered / np.maximum(spread[owner], 1.e-6)
    ranks = quantile_scores(batch.meta, scores, range(2))
    normal = ndtri(ranks)
    gap = np.zeros((len(lengths), 2), np.float32)
    for i, (start, end) in enumerate(zip(starts, bounds[1:], strict=True)):
        if end - start >= 2:
            top = np.partition(z[start:end], end - start - 2, axis=0)[-2:]
            gap[i] = top[1] - top[0]
    relative = normal[:, 1] - normal[:, 0]
    shape = np.clip(z - normal, -4, 4)
    top = np.maximum(0, ranks.max(axis=1) - .8) * 5
    features = np.column_stack([shape, shape * top[:, None], relative[:, None] * gap[owner],
                                relative[:, None] * gap[owner] * top[:, None]]).astype(np.float32)
    return anchor, anchor_names, features, [f"gap_{i}" for i in range(features.shape[1])]


CORRECTIONS = {RESIDUAL_RECIPE: residual_inputs, SCORE_GAP_RECIPE: score_gap_inputs}


def fit_baseline(batch, train):
    base = fit(batch.design, batch.base, batch.meta, train, batch.names)
    return base, predict(batch.design, batch.base, base)


def composition_cells(sizes, cold_fraction):
    return 4 * np.searchsorted([30, 75, 150], sizes, side="left") + np.searchsorted(
        [.15, .35, .50], cold_fraction, side="left"
    )


def composition_importance(batch, train):
    bounds = group_bounds(batch.meta)
    starts, sizes = bounds[:-1], np.diff(bounds)
    cold = batch.design[:, batch.names.index("zero_prior")]
    cells = composition_cells(sizes, feed_mean(cold, starts, sizes))
    selected = train[starts]
    if selected.all():
        target = (pl.scan_parquet(".avito_cache/test_fullprior.parquet").group_by("feed_id").agg(
            pl.len().alias("size"), (pl.col("prior_item_log_shows") == 0).mean().alias("cold")
        ).collect())
        target_cells = composition_cells(target["size"].to_numpy(), target["cold"].to_numpy())
    else:
        target_cells = cells[~selected]
    source = np.bincount(cells[selected], minlength=16) + 8
    target = np.bincount(target_cells, minlength=16) + 8
    ratio = np.sqrt((target / target.sum()) / (source / source.sum()))
    weight = np.clip(ratio[cells], .55, 1.9)
    return np.repeat((weight / weight[selected].mean()).astype(np.float32), sizes)


def fit_gate(batch, old, sources, train, recipes=RECIPES):
    states = {}
    cold_recipes = set(recipes).intersection(cold_gate.RECIPES)
    if cold_recipes:
        features, names = design(batch, old, [sources[2], sources[1]], "feed_gate")
        anchor = fit(features, old, batch.meta, train, names, penalty=PENALTY["feed_gate"])
        incumbent = predict(features, old, anchor)
        cold = cold_gate.prepare(batch, incumbent, align(batch.meta, sources[0])[:, 0])
        for recipe in cold_recipes:
            update = cold_gate.fit_correction(batch, incumbent, cold, train, recipe)
            states[recipe] = {**update, **{f"anchor_{key}": value for key, value in anchor.items()}}
    category_recipes = set(recipes).intersection(category.RECIPES)
    if category_recipes:
        features, names = design(batch, old, sources, "feed_gate")
        anchor = fit(features, old, batch.meta, train, names, penalty=PENALTY["feed_gate"])
        incumbent = predict(features, old, anchor)
        grouped = category.prepare(batch, incumbent, align(batch.meta, sources[0])[:, 0],
                                   align(batch.meta, sources[1])[:, 0])
        parts = category.fit_parts(grouped, train, category_recipes)
        for recipe in category_recipes:
            used = {"anchor": anchor}
            if recipe != category.MASS and "within" in parts:
                used["within"] = parts["within"]
            if recipe != category.WITHIN and "mass" in parts:
                used["mass"] = parts["mass"]
            states[recipe] = {f"{name}_{key}": value for name, model in used.items() for key, value in model.items()}
    for recipe in recipes:
        if recipe in category_recipes or recipe in cold_recipes:
            continue
        if recipe == COMPOSITION_RECIPE:
            values, names = design(batch, old, sources, "feed_gate")
            states[recipe] = fit(values, old, batch.meta, train, names, penalty=PENALTY["feed_gate"],
                                 feed_importance=composition_importance(batch, train))
            continue
        if recipe in PROBABILITY_RECIPES:
            states[recipe] = fit_mixture(batch, old, sources, train, recipe)
            continue
        if recipe in CORRECTIONS:
            anchor_x, anchor_names, new_x, new_names = CORRECTIONS[recipe](batch, old, sources)
            anchor = fit(anchor_x, old, batch.meta, train, anchor_names, penalty=PENALTY["feed_gate"])
            scores = predict(anchor_x, old, anchor)
            correction = fit(new_x, scores, batch.meta, train, new_names, penalty=.12)
            states[recipe] = {**correction, **{f"anchor_{key}": value for key, value in anchor.items()}}
            continue
        values, names = design(batch, old, sources, recipe)
        states[recipe] = fit(values, old, batch.meta, train, names, penalty=PENALTY[recipe])
    return states


def from_states(batch, old, sources, states):
    result = {}
    grouped = None
    cold = None
    for recipe, state in states.items():
        if recipe in cold_gate.RECIPES:
            if cold is None:
                base = {key.removeprefix("anchor_"): value for key, value in state.items() if key.startswith("anchor_")}
                features, _ = design(batch, old, [sources[2], sources[1]], "feed_gate")
                incumbent = predict(features, old, base)
                cold = cold_gate.prepare(batch, incumbent, align(batch.meta, sources[0])[:, 0])
            result[recipe] = cold_gate.apply_correction(incumbent, cold, state, recipe)
            continue
        if recipe in category.RECIPES:
            if grouped is None:
                anchor = {key.removeprefix("anchor_"): value for key, value in state.items() if key.startswith("anchor_")}
                anchor_x, _ = design(batch, old, sources, "feed_gate")
                incumbent = predict(anchor_x, old, anchor)
                grouped = category.prepare(batch, incumbent, align(batch.meta, sources[0])[:, 0],
                                           align(batch.meta, sources[1])[:, 0])
            parts = {name: {key.removeprefix(name + "_"): value for key, value in state.items()
                            if key.startswith(name + "_")} for name in ("within", "mass")}
            result[recipe] = category.reassemble(grouped, {name: model for name, model in parts.items() if model})
            continue
        if recipe in PROBABILITY_RECIPES:
            result[recipe] = predict_mixture(batch, old, sources, state, recipe)
            continue
        if recipe in CORRECTIONS:
            anchor_x, _, new_x, _ = CORRECTIONS[recipe](batch, old, sources)
            anchor = {key.removeprefix("anchor_"): value for key, value in state.items() if key.startswith("anchor_")}
            result[recipe] = predict(new_x, predict(anchor_x, old, anchor), state)
            continue
        values, _ = design(batch, old, sources, "feed_gate" if recipe == COMPOSITION_RECIPE else recipe)
        result[recipe] = predict(values, old, state)
    return result


def evaluate(batch, sources, recipes):
    n = len(batch.meta)
    folds = user_folds(batch.meta)
    oof = {name: np.empty(n, np.float32) for name in recipes}
    reference = ref_scores(batch.meta, V6_DEV)
    for index in range(3):
        test = folds == index
        _, old = fit_baseline(batch, ~test)
        if not np.allclose(old[test], reference.to_numpy()[test], atol=2.e-6, rtol=1.e-6):
            raise ValueError("Could not reproduce v6 on the validation folds")
        states = fit_gate(batch, old, sources, ~test, recipes)
        for name, score in from_states(batch, old, sources, states).items():
            oof[name][test] = score[test]
        print(f"Fold {index+1} complete", flush=True)
    clock = batch.meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    test = batch.meta["timestamp"].to_numpy() >= np.median(clock)
    _, old = fit_baseline(batch, ~test)
    states = fit_gate(batch, old, sources, ~test, recipes)
    forward = from_states(batch, old, sources, states)
    return {name: {
        "oof": metrics(batch.meta, reference, oof[name]),
        "forward": metrics(batch.meta.filter(test), old[test], forward[name][test]),
    } for name in recipes}


def calibrate(run, recipes=RECIPES, joint=None, complement=None):
    if (run / "lock.json").exists():
        raise FileExistsError("A version is already locked")
    sources = load_sources("dev", joint, complement)
    with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
        batch = merge(list(inputs("dev", Inputs(archive))))
        results = evaluate(batch, sources, recipes)
        winner = max(results, key=lambda name: min(results[name]["oof"]["mean_delta"],
                                                  results[name]["forward"]["mean_delta"]))
        mask = np.ones(len(batch.meta), dtype=bool)
        base, raw = fit_baseline(batch, mask)
        gate = fit_gate(batch, raw, sources, mask, [winner])[winner]
    with atomic_output(run / "weights.npz") as target, target.open("wb") as stream:
        np.savez(stream, **{f"baseline_{k}": v for k, v in base.items()},
                 **{f"gate_{k}": v for k, v in gate.items()})
    lock = {"winner": winner, "development": results, "weights": file_id(run / "weights.npz"),
            "reference": file_id(V6_HOLDOUT), "accepted_submission": file_id(V6_SUBMISSION),
            "minimum_late_gain": MIN_DELTA}
    if joint is not None:
        lock["joint"] = joint
    if complement is not None and winner in (*DUAL_RECIPES, RESIDUAL_RECIPE, *cold_gate.RECIPES):
        lock["complement"] = complement
    write_json(run / "lock.json", lock)
    print(json.dumps({"winner": winner, **results}, indent=2), flush=True)


def forecast(run, lock, period):
    for source in (lock["weights"], lock["reference"], lock["accepted_submission"]):
        if file_id(source["path"]) != source:
            raise ValueError("Locked input changed")
    sources = load_sources(period, lock.get("joint"), lock.get("complement"))
    forecasts = []
    with np.load(DIR / "counts.npz") as data, np.load(run / "weights.npz") as model:
        state = Inputs(data)
        base, gate = [{name[len(prefix):]: model[name] for name in model.files if name.startswith(prefix)}
                      for prefix in ("baseline_", "gate_")]
        for batch in inputs(period, state):
            original = predict(batch.design, batch.base, base)
            revised = from_states(batch, original, sources, {lock["winner"]: gate})[lock["winner"]]
            forecasts.append(batch.meta.select(KEYS).with_columns(pl.Series("score", revised.astype(np.float32))))
    return pl.concat(forecasts)


def audit(run):
    path = run / "lock.json"
    lock = json.loads(path.read_text())
    candidate = forecast(run, lock, "holdout")
    destination = run / "holdout.parquet"
    write_new(destination, lambda p: candidate.write_parquet(p, compression="zstd"))
    truth = pl.read_parquet(".avito_cache/holdout_fullprior.parquet", columns=KEYS + ["user_id", "target"])
    baseline = ref_scores(truth, V6_HOLDOUT)
    selected = ref_scores(truth, destination)
    result = report(truth, baseline, selected, n_boot=5000)
    result["reference"] = result.pop("v5")
    result["challenger"] = result.pop("v6")
    result.update(winner=lock["winner"], release=result["mean_delta"] >= MIN_DELTA,
                  minimum_gain=MIN_DELTA, lock=file_id(path), scores=file_id(destination))
    write_json(run / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


def prepare_test(joint=None, complement=None):
    import pyarrow as pa
    import torch
    from avito_neighbor_rank import features
    from avito_v7_joint import RUN as JOINT_RUN, checkpoint_predictions, save_prediction

    pa.set_cpu_count(2)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    for source in [joint] if complement is None else [joint, complement]:
        raw_test = joint_path("test", source)
        manifest = JOINT_RUN / "lock.json" if source is None else Path(source["path"])
        lock = json.loads(manifest.read_text())
        weights = lock["network"]
        if file_id(weights["path"]) != weights:
            raise ValueError("Joint checkpoint changed")
        raw = checkpoint_predictions(weights["path"], "test", 64, device)
        validate_submission(raw, "sample_submission.parquet")
        save_prediction(raw_test, raw)
    with threadpool_limits(limits=1):
        features(NEIGHBOR, "test")


def export(run):
    path = run / "lock.json"
    result = json.loads((run / "audit.json").read_text())
    if (result["mean_delta"] < MIN_DELTA or not result["release"] or result["lock"] != file_id(path)
            or result["scores"] != file_id(run / "holdout.parquet")):
        raise ValueError("The locked gain does not meet the +0.003 NDCG release condition")
    lock = json.loads(path.read_text())
    prepare_test(lock.get("joint"), lock.get("complement"))
    scores = forecast(run, lock, "test")
    counts = validate_submission(scores, "sample_submission.parquet")
    target = Path("submission_v7.parquet")
    write_new(target, lambda p: scores.write_parquet(p, compression="zstd"))
    write_json(run / "submission.json", {"file": file_id(target), **counts})
    print(json.dumps(counts), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["calibrate", "audit", "export"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--probability", action="store_true", help="Compare the probability-mixture recipes")
    cli.add_argument("--joint-run", type=Path, help="Use a different locked joint ranker when calibrating")
    cli.add_argument("--complement-joint", type=Path, help="Compare gates that use a second locked joint ranker")
    cli.add_argument("--residual", action="store_true", help="Compare a direct blend and a correction to the second ranker")
    cli.add_argument("--score-gaps", action="store_true", help="Validate a correction based on within-feed score spacing")
    cli.add_argument("--category-factorization", action="store_true", help="Separate category and within-category relevance")
    cli.add_argument("--composition-weighted", action="store_true", help="Adapt feed weights to candidate cold-start mix")
    cli.add_argument("--cold-specialist", action="store_true", help="Calibrate an expert for items without train impressions")
    args = cli.parse_args()
    if args.joint_run is not None and args.command != "calibrate":
        cli.error("--joint-run is only used to calibrate a new gate")
    if args.complement_joint is not None and (args.command != "calibrate" or args.probability
                                                or args.joint_run is None
                                                or args.joint_run.resolve() == args.complement_joint.resolve()):
        cli.error("--complement-joint requires calibration with a distinct --joint-run")
    if args.residual and args.complement_joint is None:
        cli.error("--residual requires calibration with --complement-joint")
    if args.cold_specialist and (args.command != "calibrate" or args.complement_joint is None or args.residual):
        cli.error("--cold-specialist requires a specialist and a distinct --complement-joint reference")
    if args.score_gaps and (args.command != "calibrate" or args.probability or args.complement_joint is not None):
        cli.error("--score-gaps requires a single-ranker calibration")
    if args.category_factorization and (args.command != "calibrate" or args.probability
                                        or args.score_gaps or args.complement_joint is not None):
        cli.error("--category-factorization requires a single-ranker calibration")
    if args.composition_weighted and (args.command != "calibrate" or args.probability or args.score_gaps
                                       or args.category_factorization or args.complement_joint is not None):
        cli.error("--composition-weighted requires a single-ranker calibration")
    args.run.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.command == "calibrate":
            source = None if args.joint_run is None else file_id(args.joint_run / "lock.json")
            complement = None if args.complement_joint is None else file_id(args.complement_joint / "lock.json")
            recipes = tuple(PROBABILITY_RECIPES) if args.probability else DUAL_RECIPES if complement else RECIPES
            if args.residual:
                recipes = ("feed_gate", RESIDUAL_RECIPE)
            if args.score_gaps:
                recipes = (SCORE_GAP_RECIPE,)
            if args.category_factorization:
                recipes = category.RECIPES
            if args.composition_weighted:
                recipes = (COMPOSITION_RECIPE,)
            if args.cold_specialist:
                recipes = cold_gate.RECIPES
            calibrate(args.run, recipes, source, complement)
        else:
            {"audit": audit, "export": export}[args.command](args.run)


if __name__ == "__main__":
    main()
