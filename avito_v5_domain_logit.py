"""Regularized within-feed choice model with explicit cold-item and slate-size interactions."""
import json
import os
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import polars as pl
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from avito_v5_domain import Inputs, iter_data, compare, KEYS, DIR

OUT = Path("runs/v5domainpairs")


def batches(split, state):
    pairs = pl.read_parquet(OUT / f"{split}_features.parquet")
    offset = 0
    for meta, orig, base, names in iter_data(split, state):
        pair = pairs.slice(offset, len(meta))
        offset += len(meta)
        if not all(meta[k].equals(pair[k]) for k in KEYS):
            pair = meta.select(KEYS).join(pairs,on=KEYS,how="left",validate="1:1")
            if pair.null_count().row(0) != (0,)*pair.width:
                raise ValueError("Missing co-visitation features")
        c = {k: orig[:, i] for i, k in enumerate(names)}
        z = dict(base_linear=base, base_top=np.maximum(0, base - 1), base_bottom=np.minimum(0,base+.5))
        for k in ["tree","neural","v4","teacher","f1","f2","f3","f4","f5",
                  "embedding_cosine","hist_centroid_cosine_all","hist_cosine_top3_mean_32",
                  "hist_category_share_8","hist_category_share_all","feed_category_share","prior_item_log_shows",
                  "prior_item_rate","prior_category_rate", "engagement_per_impression","engagements",
                  "user_category_share","user_category_ctr","user_category_action_share"]:
            z[k] = c[k]
        for k in ("event_1","event_2","event_3","event_4","event_7","event_10"):
            z[k] = c[k]
        for k in ("pair_max","pair_sum","pair_recent","pair_links"):
            z[k] = np.log1p(pair[k].to_numpy())
        z["own_repeat"] = np.log1p(c["hist_item_count"])
        z["zero_prior"] = (c["prior_item_log_shows"] == 0).astype(np.float32)
        z["no_hist"] = (c["engagements"] == 0).astype(np.float32)
        z["size_tree"] = c["tree"] * np.log((c["feed_size"]+10)/90)
        z["size_base"] = base * np.log((c["feed_size"]+10)/90)
        z["cold_tree"] = c["tree"] * z["zero_prior"]
        z["cold_base"] = base * z["zero_prior"]
        z["cold_semantics"] = c["hist_cosine_top3_mean_32"] * z["zero_prior"]
        z["cold_cv"] = z["pair_max"] * z["zero_prior"]
        z["last_day"] = np.minimum(14, c["history_age"])
        z["age_base"] = base * np.minimum(14,c["history_age"]) / 14
        for cat in range(54):
            z[f"category_{cat}"] = (c["category_id"] == cat).astype(np.float32)
        yield meta,np.column_stack(list(z.values())).astype(np.float32),base,list(z)


def fit(design, scores, meta, subset, names, *, penalty=.013, discount_count=None, feed_importance=None):
    # Boolean indexing makes a private matrix so the full design remains intact.
    features = design[subset]
    baseline = scores[subset]
    feeds = meta["feed_id"].to_numpy()[subset]
    labels = meta["target"].to_numpy()[subset].astype(np.float32)
    starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(feeds)])
    positives = np.add.reduceat(labels, starts).astype(np.int32)
    if positives.min() < 1 or len(starts) != len(np.unique(feeds)):
        raise ValueError("Expected complete, contiguous feeds with a positive item")

    # Weight each clicked candidate by the reciprocal of the ideal feed DCG.
    sizes = positives if discount_count is None else np.asarray(discount_count)[subset][starts]
    if np.any(sizes < positives):
        raise ValueError("The enclosing feed must cover all positive items in the group")
    ideal_dcg = np.r_[0, np.cumsum(1 / np.log2(2 + np.arange(sizes.max())))]
    label_weight = (1 / ideal_dcg[sizes]).astype(np.float32)
    if feed_importance is not None:
        importance = np.asarray(feed_importance, dtype=np.float32)[subset][starts]
        if not np.isfinite(importance).all() or np.any(importance <= 0):
            raise ValueError("Feed importance must be positive and finite")
        label_weight *= importance
    feed_weight = (positives * label_weight).astype(np.float32)
    expected = labels * np.repeat(label_weight, lengths)
    overall_weight = feed_weight.sum()

    scale = np.maximum(1e-4, features.std(axis=0, dtype=np.float64)).astype(np.float32)
    center = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    # Retain the original scale of indicators to shrink rare category effects.
    scale[[i for i, name in enumerate(names) if name.startswith("category_")]] = 1
    features -= center
    features /= scale
    np.clip(features, -8., 8., out=features)

    def loss(parameters):
        coefficient = parameters.astype(np.float32)
        logits = baseline + features @ coefficient
        maxima = np.maximum.reduceat(logits, starts)
        exponentials = np.exp(logits - np.repeat(maxima, lengths))
        normalizer = np.add.reduceat(exponentials, starts)
        weighted_probability = exponentials * np.repeat(feed_weight / normalizer, lengths)
        value = (np.dot(maxima + np.log(normalizer), feed_weight) - np.dot(logits, expected)) / overall_weight
        gradient = features.T @ (weighted_probability - expected) / overall_weight + penalty * coefficient
        value += .5 * penalty * np.dot(coefficient, coefficient)
        return np.float64(value), gradient.astype(np.float64)

    solution = minimize(loss, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                        options={"maxiter": 55, "ftol": 1.e-8, "gtol": 1.e-5})
    return {"scale": scale, "center": center, "coef": solution.x.astype(np.float32)}


def predict(features, baseline, model):
    standardized = np.clip((features - model["center"]) / model["scale"], -8., 8.)
    return baseline + standardized @ model["coef"]


def cross_fit(features, baseline, meta, names):
    user_id = meta["user_id"].to_numpy().astype(np.int64)
    feed_id = meta["feed_id"].to_numpy().astype(np.int64)
    group = np.where(user_id > 0, user_id, -(feed_id + 1))
    folds = pl.Series(group).hash(seed=129).to_numpy() % 3
    oof = np.empty(len(meta), np.float32)
    for fold in range(3):
        validation = folds == fold
        model = fit(features, baseline, meta, ~validation, names)
        oof[validation] = predict(features[validation], baseline[validation], model)
        print("Finished user-grouped fold", fold, flush=True)
    grouped = compare(meta, baseline, oof)
    print("User-grouped OOF", grouped, flush=True)

    feed_times = meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    later = meta["timestamp"].to_numpy() >= np.median(feed_times)
    model = fit(features, baseline, meta, ~later, names)
    forward = predict(features[later], baseline[later], model)
    temporal = compare(meta.filter(later), baseline[later], forward)
    print("Forward-time validation", temporal, flush=True)
    model = fit(features, baseline, meta, np.ones(len(meta), dtype=bool), names)
    return oof, model, grouped, temporal


def train(state):
    parts = list(batches("dev", state))
    meta = pl.concat([part[0] for part in parts])
    features = np.concatenate([part[1] for part in parts])
    baseline = np.concatenate([part[2] for part in parts])
    names = parts[0][3]
    del parts
    oof, model, grouped, temporal = cross_fit(features, baseline, meta, names)
    np.savez(OUT / "choice.npz", **model)
    report = {"oof": grouped, "chronological": temporal, "parameters": dict(zip(names, model["coef"].tolist()))}
    (OUT / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    meta.select(KEYS).with_columns(pl.Series("score", oof)).write_parquet(OUT / "dev.parquet")


def run():
    with np.load(DIR / "counts.npz") as archive:
        state = Inputs(archive)
    train(state)
    with np.load(OUT / "choice.npz") as archive:
        model = dict(archive)
    for split in ("holdout", "test"):
        blocks = []
        for meta, features, baseline, _ in batches(split, state):
            predictions = predict(features, baseline, model).astype(np.float32)
            blocks.append(meta.select(KEYS).with_columns(pl.Series("score", predictions)))
        pl.concat(blocks).write_parquet(OUT / f"{split}.parquet", compression="zstd")
        print("Wrote", split, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
