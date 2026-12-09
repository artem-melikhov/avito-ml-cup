"""Estimate position exposure from a locally matched ranker and train with a fixed offset."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_final import write_new, write_json
from avito_position import training_positions
from avito_rank import make_pool
from avito_v5_exposure import KEYS, CACHE, training_pool, predict

RUN = Path("runs/v5offset")
BINS = [1, 3, 6, 10, 16, 24, 36, 55, 80, 115, 170, 230]


def estimate(path, source, groups, target, bins):
    counts = np.bincount(groups)
    m = len(counts)
    k = len(BINS) + 1
    total_clicks = np.bincount(groups, weights=target, minlength=m)
    observed = np.bincount(bins, weights=target, minlength=k)
    evidence = np.zeros((m, k))
    start = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=65536,columns=source.feature_names_,use_threads=False):
        table = pa.Table.from_batches([batch])
        end = start + len(table)
        base = source.predict(make_pool(table, source.feature_names_), thread_count=1)
        np.add.at(evidence, (groups[start:end],bins[start:end]), np.exp(base))
        start = end
    if start != len(groups):
        raise ValueError("Incomplete training scores")
    def objective(theta):
        exposure = np.exp(np.r_[0.0, theta])
        total = evidence @ exposure
        value = (np.dot(total_clicks,np.log(total))-np.dot(observed[1:],theta))/observed.sum()
        predicted = (evidence.T @ (total_clicks / total)) * exposure
        derivative = (predicted[1:]-observed[1:])/observed.sum()
        return value, derivative
    result = minimize(objective,np.zeros(k-1),method="L-BFGS-B",jac=True,tol=1e-10)
    if not result.success:
        raise ValueError(result.message)
    return np.r_[0., result.x]


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    path = CACHE / "train65536_fullprior.parquet"
    keys = pq.ParquetFile(path).read(columns=KEYS+["target"],use_threads=False)
    feed = keys["feed_id"].to_numpy()
    target = keys["target"].to_numpy()
    starts = np.r_[0, np.flatnonzero(feed[1:]!=feed[:-1])+1]
    end = np.r_[starts[1:],len(feed)]
    size = end-starts
    groups = np.repeat(np.arange(len(starts)), size)
    position = training_positions(keys, CompetitionData(),65536,666).to_numpy()
    b = np.digitize(position, BINS)
    source = CatBoostRanker().load_model("runs/v5exposure/model.cbm")
    names = source.feature_names_
    offsets = estimate(path, source, groups, target, b)
    print("log-exposure by train position",offsets.round(3),flush=True)
    rng = np.random.default_rng(556)
    kept = target.astype(bool)
    for lo,hi in zip(starts,end):
        negatives = np.flatnonzero(target[lo:hi] == 0)
        pick = rng.choice(negatives, size=min(len(negatives),20), replace=False)
        kept[lo+pick] = True
    rows = np.flatnonzero(kept)
    pool = training_pool(path, names, rows, feed[rows])
    pool.set_baseline(offsets[b[rows]].astype(np.float32))
    dev = pq.ParquetFile(CACHE/"dev_fullprior.parquet").read(columns=names+["feed_id","target"],use_threads=False)
    dev_pool = make_pool(dev, names, labels=True)
    dev_pool.set_baseline(np.zeros(len(dev),np.float32))
    del dev
    params = source.get_params()
    params.update(iterations=140, thread_count=2, metric_period=5)
    ranker = CatBoostRanker(**params)
    ranker.fit(pool,eval_set=dev_pool,use_best_model=True,early_stopping_rounds=30,verbose=25)
    del pool, dev_pool
    write_new(RUN/"model.cbm",lambda temp:ranker.save_model(str(temp)))
    write_json(RUN/"fit.json",dict(bins=BINS,log_exposure=offsets.tolist(),rows=len(rows),
               feeds=len(starts), positives=int(target.sum()), trees=ranker.tree_count_))
    for part in ("dev","holdout","test"):
        predict(ranker,part,RUN)
        print(part,"ready",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
