"""Chronologically frozen train-item exposure profiles and randomized-feed calibration."""

import argparse
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_eval import paired_bootstrap, per_feed_ndcg
from avito_final import DEV_START, DEV_END, combine, scores, write_json, write_new
from avito_prior import _flat
from avito_rank import atomic_output

RUN = Path("runs/v5itemprofile")
CACHE = Path(".avito_cache")
KEYS = ["feed_id", "item_id"]
ANON = ["f1", "f2", "f3", "f4", "f5"]
STATS = ["shows", "clicks", "expected", "log_position", "top10", "eligible", "age", *ANON]
ORIGIN = np.datetime64("2026-09-20", "D").astype(int)


def build():
    # IDs only determine which counters to materialize. Every update comes
    # from the train split, including the position-specific expected CTR.
    data = CompetitionData()
    ids = np.unique(np.concatenate([np.unique(_flat(t, "item_id")) for split in ["val", "test"]
                                    for _, t in data.iter_shards(split, ["item_id"])]))
    ids = ids[ids > 0]
    dense = np.full(int(ids[-1]) + 1, -1, np.int32)
    dense[ids] = np.arange(len(ids), dtype=np.int32)
    acc = {name: np.zeros(len(ids), np.float32) for name in STATS}
    counts = np.zeros((54, 300), dtype=np.int64)
    hits = np.zeros_like(counts)
    names = data.shards("train")
    for name in names[::16]:
        t = data.read_shard(name, ["category_id", "pos", "target"])
        cat, pos, y = [_flat(t, col) for col in ["category_id", "pos", "target"]]
        keys = cat.astype(np.int32)*300 + pos
        counts += np.bincount(keys, minlength=counts.size).reshape(counts.shape)
        hits += np.bincount(keys[y == 1], minlength=counts.size).reshape(hits.shape)
    position_ctr = (hits + 6) / (counts + 300)
    start = time.monotonic()
    tot_rows = 0
    for i, name in enumerate(names):
        if i % 8 == 0:
            data = CompetitionData()
        table = data.read_shard(name, ["timestamp", "category_id", "pos", "target", "item_id", *ANON])
        ts = table["timestamp"].to_numpy()
        if ts.max() >= DEV_START:
            raise ValueError("Unexpected observation date")
        size = pc.list_value_length(table["item_id"]).to_numpy()
        offsets = np.r_[0, np.cumsum(size)]
        raw_ids, target, pos = [_flat(table, k) for k in ["item_id", "target", "pos"]]
        good = np.flatnonzero((raw_ids > 0) & (raw_ids < len(dense)))
        mapped = dense[raw_ids[good]]
        keep = mapped >= 0
        loc, ix = good[keep], mapped[keep]
        cp = pos[loc]
        last = np.maximum.reduceat(np.where(target > 0, pos, -1), offsets[:-1])
        age = ORIGIN - (ts.astype(np.int64) + 10800) // 86400
        contributions = dict(shows=1, clicks=target[loc], expected=position_ctr[_flat(table, "category_id")[loc], cp],
                             log_position=np.log1p(cp.astype(np.float32)), top10=cp<10,
                             eligible=cp<=np.repeat(last+3, size)[loc], age=np.repeat(age, size)[loc])
        contributions.update({key:_flat(table,key)[loc] for key in ANON})
        for key, value in contributions.items():
            np.add.at(acc[key], ix, value)
        tot_rows += len(pos)
        if (i+1)%64 == 0:
            print(i+1,"/ 512, seconds",round(time.monotonic()-start),flush=True)
    with atomic_output(RUN / "profile.npz") as path, path.open("wb") as dest:
        np.savez(dest, ids=ids, **acc)
    print("training candidates",tot_rows,"indexed ids",len(ids),flush=True)


def design(table, profile, rank):
    feed = table["feed_id"].to_numpy()
    n = len(feed)
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    size = np.diff(np.r_[starts, n])
    if len(np.unique(feed)) != len(starts):
        raise ValueError("Candidate feeds must be contiguous")
    q = (rank - 0.5) / np.repeat(size, size)
    raw = table["item_id"].to_numpy()
    ids = profile["ids"]
    loc = np.minimum(np.searchsorted(ids, raw), len(ids) - 1)
    known = (raw > 0) & (ids[loc] == raw)
    def feature(key):
        return np.where(known, profile[key][loc], 0)
    cnt = feature("shows")
    smooth = cnt/(cnt+3)
    den = np.maximum(cnt,1)
    click, exp = feature("clicks"), feature("expected")
    # The fixed rank basis calibrates the monotone v2 score into feed logits.
    # Smooth profiles towards a neutral value for rarely observed items.
    out = [q, -np.log(1.03-q), (q-.8).clip(min=0)*5,
           np.log1p(cnt), smooth, np.log((click+.4)/(exp+.4)),
           (feature("log_position")/den-4)*smooth, (feature("top10")/den-.1)*smooth,
           (exp/den-.025)*smooth*20, (feature("eligible")/den-.64)*smooth,
           (feature("age")/den-7)*smooth/5]
    out.extend([(feature(k)/den-table[k].to_numpy())*smooth for k in ANON])
    return np.ascontiguousarray(np.column_stack(out),dtype=np.float32)


def data_for(split, profile):
    tree_path = Path("runs/fullprior") / ("submission.parquet" if split == "test" else split + ".parquet")
    neural = Path("runs/second/neural") / (split + ".parquet")
    v2 = combine(scores(tree_path), scores(neural), .25, "percentile")
    cols = KEYS + ANON + (["target", "timestamp", "user_id"] if split == "dev" else [])
    table = pl.read_parquet(CACHE / f"{split}_fullprior.parquet", columns=cols).join(
        v2,on=KEYS,validate="1:1",maintain_order="left")
    if table.height != v2.height:
        raise ValueError("Missing v2 candidates")
    if split == "dev" and not table["timestamp"].is_between(DEV_START, DEV_END, closed="left").all():
        raise ValueError("Unexpected early validation date")
    return table, design(table,profile,table["score"].to_numpy())


def fit(x, y, feed):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1])+1]
    size = np.diff(np.r_[start,len(y)])
    total = np.add.reduceat(y,start)
    if np.any(total == 0):
        raise ValueError("Unclicked randomized group")
    obs = y / np.repeat(total, size)
    obs_x = np.dot(obs, x.astype(np.float64))
    reg = np.full(x.shape[1], .001, dtype=np.float64)
    reg[:3] = .0001
    def objective(theta):
        z = x @ theta.astype(np.float32)
        ex = np.exp(z, dtype=np.float64)
        sums = np.add.reduceat(ex,start)
        prob = ex/np.repeat(sums,size)
        loss = (np.log(sums).sum() - np.dot(obs, z))/len(start)
        grad = (x.T @ prob.astype(np.float32)-obs_x)/len(start)
        return loss+.5*np.dot(reg,theta*theta), grad+reg*theta
    solution = minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                        options=dict(maxiter=100,ftol=1e-9,gtol=1e-5), bounds=[(0, 8)]*3+[(None,None)]*(x.shape[1]-3))
    if not np.isfinite(solution.fun):
        raise ValueError(solution.message)
    return solution.x


def calibrate():
    with np.load(RUN / "profile.npz") as src:
        profile = {k:src[k] for k in src.files}
    dev,x = data_for("dev",profile)
    y,feed,user = [dev[k].to_numpy() for k in ["target","feed_id","user_id"]]
    grouped = np.where(user>0,user.astype(np.uint64),feed.astype(np.uint64)+2**32)
    # Stable mixed hash keeps all appearances of each known user in one fold.
    mix = (grouped ^ (grouped >> np.uint64(17))) * np.uint64(0x9e3779b97f4a7c15)
    fold = ((mix ^ (mix >> np.uint64(32))) % 3).astype(np.int8)
    oof = np.empty(len(dev),np.float32)
    for i in range(3):
        train = fold != i
        coeff = fit(x[train],y[train],feed[train])
        oof[~train] = x[~train] @ coeff.astype(np.float32)
    before = per_feed_ndcg(feed,y,dev["score"].to_numpy())
    after = per_feed_ndcg(feed,y,oof)
    metrics = paired_bootstrap(before,after,dev.select("feed_id","user_id").unique(),n_boot=2500)
    model = fit(x,y,feed)
    write_json(RUN / "report.json",dict(dev_ndcg=after["ndcg"].mean(), reference=before["ndcg"].mean(),
                                         paired=metrics, coefficients=model.tolist(), folds=3))
    print("dev OOF",metrics,"ndcg",after["ndcg"].mean(),flush=True)
    for part in ("dev","holdout","test"):
        if part == "dev":
            frame = dev.select(KEYS).with_columns(pl.Series("score",oof))
        else:
            table, design_x = data_for(part,profile)
            frame = table.select(KEYS).with_columns(pl.Series("score",design_x @ model.astype(np.float32)))
        write_new(RUN / (part+".parquet"),lambda p:frame.write_parquet(p,compression="zstd"))
        print(part,"written",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions",choices=["build","calibrate"],nargs="+")
    args = cli.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    pa.set_cpu_count(1)
    with threadpool_limits(limits=1):
        for action in args.actions:
            if action == "build":
                build()
            else:
                calibrate()
