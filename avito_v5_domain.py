"""Cross-fit a randomized-domain rank correction on top of the locked v2 score."""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/avito-v5-mpl")

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri

from avito_eval import per_feed_ndcg, paired_bootstrap
from avito_final import combine, scores
from avito_v5_domain_counts import DIR

KEYS = ["feed_id", "item_id"]
INPUT = [
    "category_id", "feed_size", "history_size", "f1", "f2", "f3", "f4", "f5",
    "f1_feed_percentile", "f2_feed_percentile", "f3_feed_percentile",
    "f4_feed_percentile", "f5_feed_percentile", "embedding_cosine",
    "hist_centroid_cosine_8", "hist_centroid_cosine_all", "hist_cosine_top3_mean_32",
    "hist_category_share_8", "hist_category_share_all", "hist_category_last_rank",
    "hist_item_count", "feed_category_share", "prior_item_log_shows", "prior_item_rate",
    "prior_category_rate",
]
STEPS = 120


def positions(ids, known):
    idx = np.minimum(np.searchsorted(known, ids), len(known)-1)
    return np.where(known[idx] == ids, idx+1, 0)


def score_sources(split):
    tree = scores(f"runs/fullprior/{'submission' if split == 'test' else split}.parquet")
    net = scores(f"runs/second/neural/{split}.parquet")
    base = scores("submission_v2.parquet") if split == "test" else combine(tree, net, .25, "percentile")
    components = [base, tree, net, scores(f"runs/semantic_transitions/{split}_tree.parquet"),
                  scores(f"runs/position_teacher/{split}.parquet")]
    return components


class Inputs:
    def __init__(self, state):
        self.state = {key: state[key] for key in state.files}

    def compute(self, frame, components):
        columns = {col: frame[col].to_numpy() for col in INPUT}
        for src, name in zip(components, ("base", "tree", "neural", "v4", "teacher")):
            if not all(frame[key].equals(src[key]) for key in KEYS):
                src = frame.select(KEYS).join(src, on=KEYS, how="left", validate="1:1")
            if len(src) != len(frame) or src["score"].null_count():
                raise ValueError("Mismatched prediction keys")
            columns[name] = src["score"].to_numpy()
        rank = columns.pop("base")
        base = ndtri(np.clip((rank - .5) / columns["feed_size"], 1e-6, 1-1e-6)).astype(np.float32)
        columns["v2_normal_score"] = base
        st = self.state
        ix = positions(frame["item_id"].to_numpy(), st["item_ids"])
        ux = positions(frame["user_id"].to_numpy(), st["user_ids"])
        cat = frame["category_id"].to_numpy()
        counts = st["hist"][ix]
        total = counts.sum(axis=1, dtype=np.float32)
        columns["engagements"] = np.log1p(total)
        columns["engagement_per_impression"] = np.log(total+5) - np.log(np.expm1(columns["prior_item_log_shows"])+5)
        latest = st["last_day"][ix]
        columns["history_age"] = np.where(latest, st["last_day"].max()-latest, 31)
        for event in range(1, 11):
            columns[f"event_{event}"] = np.log1p(counts[:, event])
            columns[f"fraction_{event}"] = counts[:, event] / (total + 4)
        user_shows = st["impressions"][ux, cat]
        user_pos = st["positives"][ux, cat]
        user_total = st["impressions"].sum(axis=1)[ux]
        user_engaged = st["positives"].sum(axis=1)[ux]
        columns["user_category_exposures"] = np.log1p(user_shows)
        columns["user_category_share"] = user_shows / (user_total + 3)
        columns["user_category_actions"] = np.log1p(user_pos)
        columns["user_category_ctr"] = (user_pos + 2) / (user_shows + 80)
        columns["user_category_action_share"] = user_pos / (user_engaged + 2)
        return np.column_stack(list(columns.values())).astype(np.float32), base, list(columns)


def iter_data(split, features):
    source = pq.ParquetFile(f".avito_cache/{split}_fullprior.parquet")
    components = score_sources(split)
    read = KEYS + ["user_id", *INPUT]
    if split == "dev":
        read.extend(["target","timestamp"])
    offset = 0
    for batch in source.iter_batches(batch_size=65536, columns=read, use_threads=False):
        frame = pl.from_arrow(batch)
        aligned = [src.slice(offset, len(frame)) for src in components]
        matrix, base, names = features.compute(frame, aligned)
        meta = frame.select(*KEYS, "user_id", *(["target","timestamp"] if split == "dev" else []))
        yield meta, matrix, base, names
        offset += len(frame)


def fit(x, base, labels, feed, names, subset):
    ids = feed[subset]
    ends = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
    if len(ends) - 1 != len(np.unique(ids)):
        raise ValueError("Split includes non-contiguous or fragmented feeds")
    data = lgb.Dataset(x[subset], label=labels[subset], group=np.diff(ends), init_score=base[subset],
                       categorical_feature=["category_id"], feature_name=names,
                       params={"feature_pre_filter": False, "max_bin": 63})
    params = dict(objective="lambdarank", label_gain=[0,1], lambdarank_truncation_level=32,
                  learning_rate=.045, num_leaves=9, min_data_in_leaf=700, min_sum_hessian_in_leaf=3,
                  lambda_l2=12, feature_fraction=.85, seed=675, deterministic=True,
                  force_col_wise=True, num_threads=1, verbosity=-1)
    return lgb.train(params, data, num_boost_round=STEPS)


def compare(meta, base, score):
    labels, feed = meta["target"].to_numpy(), meta["feed_id"].to_numpy()
    before, after = [per_feed_ndcg(feed, labels, s) for s in (base, score)]
    return {"base": before["ndcg"].mean(), "result": after["ndcg"].mean(),
            **paired_bootstrap(before, after, meta.select("feed_id","user_id").unique(), n_boot=400)}


def train(features):
    parts = list(iter_data("dev", features))
    meta = pl.concat([p[0] for p in parts]); matrix = np.concatenate([p[1] for p in parts])
    base = np.concatenate([p[2] for p in parts]); names = parts[0][3]
    del parts
    user, feed, label, ts = [meta[c].to_numpy() for c in ["user_id","feed_id","target","timestamp"]]
    group = np.where(user > 0, user.astype(np.int64), -(feed.astype(np.int64)+1))
    # Every occurrence of a known user lives in just one prediction fold.
    fold = pl.Series(group).hash(seed=129).to_numpy() % 3
    oof = np.zeros(len(meta), dtype=np.float32)
    for k in range(3):
        model = fit(matrix, base, label, feed, names, fold != k)
        chosen = fold == k
        oof[chosen] = base[chosen] + model.predict(matrix[chosen], num_threads=1)
        print("done OOF fold", k, flush=True)
    oof_report = compare(meta, base, oof)
    print("OOF", oof_report, flush=True)
    threshold = np.median(meta.select("feed_id","timestamp").unique()["timestamp"].to_numpy())
    model = fit(matrix, base, label, feed, names, ts < threshold)
    later = ts >= threshold
    temporal = compare(meta.filter(later), base[later], base[later] + model.predict(matrix[later], num_threads=1))
    print("forward time", temporal, flush=True)
    model = fit(matrix, base, label, feed, names, np.ones(len(base),dtype=bool))
    model.save_model(str(DIR / "model.txt"))
    importance = dict(sorted(zip(names, model.feature_importance("gain").tolist()), key=lambda x:-x[1])[:20])
    (DIR / "fit.json").write_text(json.dumps(dict(oof=oof_report, chronological=temporal, important=importance), indent=2)+"\n")
    meta.select(KEYS).with_columns(pl.Series("score", oof)).write_parquet(DIR / "dev.parquet")


def predict(features, split):
    model = lgb.Booster(model_file=str(DIR / "model.txt"))
    out = DIR / f"{split}.parquet"
    tmp = out.with_suffix(".partial")
    writer = None
    try:
        for meta, matrix, base, _ in iter_data(split, features):
            score = (base + model.predict(matrix, num_threads=1)).astype(np.float32)
            table = meta.select(KEYS).with_columns(pl.Series("score",score)).to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
        writer.close()
        os.replace(tmp, out)
    finally:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train","holdout","test","all"])
    step = ap.parse_args().step
    with np.load(DIR / "counts.npz") as state:
        features = Inputs(state)
    if step in ("train","all"):
        train(features)
    for split in ("holdout","test"):
        if step in ("all", split):
            gc.collect()
            predict(features, split)
            print("wrote", split, flush=True)
