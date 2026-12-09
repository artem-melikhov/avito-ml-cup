"""Build exposure-adjusted cluster transitions on train and export time-causal ranking features."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from avito_data import CompetitionData
from avito_final import file_id, write_json, write_new
from avito_rank import select_shards, selected_tables


K = 256
RECENCY = np.exp2(-np.arange(16, dtype=np.float64) / 4)
FEATURE_NAMES = ("transition_lift16", "transition_lift4", "transition_max_lift", "transition_support")
CANDIDATE = "item_id__embedding_idx"
HISTORY = "history__item_id__embedding_idx"
TRAIN_BUDGET = 65536
TRAIN_SEED = 666


def vector(array):
    if array.null_count:
        raise ValueError(f"Unexpected null in column of type {array.type}")
    return array.to_numpy(zero_copy_only=False)


def lookup(codes, indices):
    if np.any(indices < -1) or np.any(indices >= len(codes)):
        raise ValueError("Invalid embedding index")
    if len(indices) == 0:
        return np.empty(indices.shape, np.uint16)
    return np.where(indices >= 0, codes[np.maximum(indices, 0)], K)


def batch_arrays(batch, codes):
    col = batch.column(CANDIDATE)
    sizes = vector(pc.list_value_length(col)).astype(np.int64)
    candidate = lookup(codes, vector(pc.list_flatten(col)))
    if len(candidate) != sizes.sum():
        raise ValueError("Candidate offsets and vector length disagree")
    feeds = np.repeat(np.arange(len(batch), dtype=np.int32), sizes)
    history = batch.column(HISTORY)
    history_sizes = vector(pc.list_value_length(history)).astype(np.int64)
    start = np.cumsum(history_sizes) - history_sizes
    front = np.minimum(history_sizes, len(RECENCY))
    rows, steps = np.nonzero(np.arange(len(RECENCY))[None, :] < front[:, None])
    raw = vector(pc.list_flatten(history))
    history_codes = np.full((len(batch), len(RECENCY)), K, dtype=np.uint16)
    history_codes[rows, steps] = lookup(codes, raw[start[rows] + steps])
    days = (vector(batch.column("timestamp")).astype(np.int64) + 10800) // 86400
    return days, candidate, sizes, feeds, history_codes


def update(batch, codes, daily):
    days, cand, sizes, feeds, hist = batch_arrays(batch, codes)
    labels = batch.column("target")
    if not np.array_equal(sizes, vector(pc.list_value_length(labels))):
        raise ValueError("Unaligned labels")
    target = vector(pc.list_flatten(labels))
    if np.any((target != 0) & (target != 1)):
        raise ValueError("Nonbinary target")
    unique_days, day_index = np.unique(days, return_inverse=True)
    valid = cand < K
    rows, dest = feeds[valid], cand[valid]
    hits = target[valid].astype(bool)
    shape = (len(batch), K)
    exp = csr_matrix((np.ones(len(rows)), (rows, dest)), shape=shape)
    act = csr_matrix((np.ones(hits.sum()), (rows[hits], dest[hits])), shape=shape)
    has = hist < K
    hr, steps = np.nonzero(has)
    mass = (has * RECENCY).sum(axis=1)
    h = csr_matrix((RECENCY[steps] / mass[hr], (day_index[hr] * K + hist[hr, steps], hr)),
                   shape=(len(unique_days) * K, len(batch)))
    pair_exp = (h @ exp).toarray().reshape(-1, K, K)
    pair_act = (h @ act).toarray().reshape(-1, K, K)
    encoded = day_index[rows] * K + dest
    bucket_exp = np.bincount(encoded, minlength=len(unique_days) * K).reshape(-1, K)
    bucket_act = np.bincount(encoded[hits], minlength=len(unique_days) * K).reshape(-1, K)
    for i, day in enumerate(unique_days):
        if day not in daily:
            daily[day] = [np.zeros((K,K)), np.zeros((K,K)), np.zeros(K), np.zeros(K)]
        for accumulator, values in zip(daily[day], (pair_exp, pair_act, bucket_exp, bucket_act)):
            accumulator += values[i]
    return len(target), int(target.sum(dtype=np.int64))


def freeze(daily):
    days = np.array(sorted(daily), dtype=np.int64)
    shape = (len(days)+1, K+1, K+1)
    lift = np.zeros(shape, dtype=np.float32)
    support = np.zeros_like(lift)
    total = [np.zeros_like(a) for a in daily[days[0]]]
    for i, day in enumerate(days, start=1):
        for a, b in zip(total, daily[day]):
            a += b
        exp, act, dest_exp, dest_act = total
        global_rate = (dest_act.sum() + 0.5) / (dest_exp.sum() + 1)
        prior = (dest_act + 100 * global_rate) / (dest_exp + 100)
        rate = (act + 150.0 * prior) / (exp + 150)
        value = np.clip(np.log(rate / prior), -2.5, 2.5)
        value[exp == 0] = 0
        lift[i,:K,:K] = value
        support[i,:K,:K] = exp / (exp + 150)
    return days, lift, support


def load_codes(run, split):
    codes = np.load(run / f"{split}_codes.npy", mmap_mode="r", allow_pickle=False)
    if codes.dtype != np.uint16 or codes.ndim != 1:
        raise ValueError("Expected uint16 one-dimensional code lookup")
    return codes


def build(data, run):
    codes = load_codes(run, "train")
    daily = {}
    feeds = candidates = positives = shards = 0
    start = time.monotonic()
    for _, table in data.iter_shards("train", columns=["timestamp", CANDIDATE, HISTORY, "target"]):
        shards += 1
        for batch in table.to_batches(max_chunksize=8192):
            if len(batch):
                n, p = update(batch, codes, daily)
                feeds += len(batch)
                candidates += n
                positives += p
        if shards % 32 == 0:
            print(f"{shards} / {len(data.shards('train'))} shards, {feeds:,} feeds in {time.monotonic()-start:.1f}s", flush=True)
    if not positives or shards != len(data.shards("train")):
        raise ValueError("Incomplete training corpus")
    days, lift, support = freeze(daily)
    codebook_hash = file_id(run / "codebook.npz")["sha256"]
    def save(path):
        with path.open("wb") as dest:
            np.savez_compressed(dest, days=days, lift=lift, support=support, codebook_sha256=codebook_hash)
    write_new(run / "transitions.npz", save)
    stats = dict(shards=shards, feeds=feeds, candidates=candidates, positives=positives, days=days.tolist(),
                 elapsed_seconds=time.monotonic()-start, codebook_sha256=codebook_hash)
    write_json(run / "transition_counts.json", stats)
    print(json.dumps(stats), flush=True)


def features(inputs, days, lift, support, train):
    date, cand, _, feeds, hist = inputs
    if not train and np.any(date <= days[-1]):
        raise ValueError("Frozen train statistics require later validation or test feeds")
    versions = np.searchsorted(days, date, side="left")[feeds] if train else len(days)
    weighted = np.zeros(len(cand))
    recent = np.zeros(len(cand))
    confidence = np.zeros(len(cand))
    best = np.full(len(cand), -np.inf, dtype=np.float32)
    known = hist < K
    total = (known * RECENCY).sum(axis=1)
    total4 = (known[:,:4] * RECENCY[:4]).sum(axis=1)
    for j, weight in enumerate(RECENCY):
        source = hist[feeds,j]
        value = lift[versions,source,cand]
        weighted += weight * value
        confidence += weight * support[versions,source,cand]
        if j < 4:
            recent += weight * value
        np.maximum(best, value, out=best, where=(source < K))
    best[~np.isfinite(best)] = 0
    total[total==0] = 1
    total4[total4==0] = 1
    return tuple(x.astype(np.float32, copy=False) for x in (weighted/total[feeds], recent/total4[feeds], best, confidence/total[feeds]))


def export(data, run, part):
    train = part == "train65536"
    split = "train" if train else "test" if part == "test" else "val"
    codes = load_codes(run, split)
    stats_path = run / "transitions.npz"
    with np.load(stats_path, allow_pickle=False) as archive:
        days, lift, support = (archive[k] for k in ("days", "lift", "support"))
        book_hash = str(archive["codebook_sha256"].item())
    if file_id(run / "codebook.npz")["sha256"] != book_hash:
        raise ValueError("Feature lookup and graph have different semantic codebooks")
    schema = pa.schema([("feed_id",pa.int32()),("item_id",pa.int32()), *[(name,pa.float32()) for name in FEATURE_NAMES]],
                       metadata={b"transition_model_sha256":file_id(stats_path)["sha256"].encode(),b"transition_part":part.encode(),
                                 b"codebook_sha256":book_hash.encode()})
    plan = select_shards(data.shards(split),split,TRAIN_BUDGET if train else 0,TRAIN_SEED)
    summary = {"part":part, "feeds":0, "candidates":0, "known":0, "supported":0}
    def write(path):
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for table in selected_tables(data,plan,TRAIN_SEED,"train" if train else part,
                                         ["feed_id","item_id","timestamp",CANDIDATE,HISTORY]):
                for batch in table.to_batches(max_chunksize=1024):
                    if not len(batch):
                        continue
                    inputs = batch_arrays(batch,codes)
                    item = batch.column("item_id")
                    if not np.array_equal(inputs[2],vector(pc.list_value_length(item))):
                        raise ValueError("Candidate ID lengths differ")
                    score = features(inputs,days,lift,support,train)
                    if not all(np.isfinite(x).all() for x in score):
                        raise ValueError("Non-finite graph feature")
                    feed = vector(batch.column("feed_id"))[inputs[3]]
                    writer.write_table(pa.Table.from_arrays([feed,pc.list_flatten(item), *score],schema=schema))
                    summary["feeds"] += len(batch)
                    summary["candidates"] += len(feed)
                    summary["known"] += int((inputs[1] < K).sum())
                    summary["supported"] += int((score[-1] > 0).sum())
        if not summary["feeds"] or (train and summary["feeds"] != TRAIN_BUDGET):
            raise ValueError("Incomplete feature cache")
    write_new(run/f"{part}_features.parquet", write)
    summary["supported_fraction"] = summary["supported"]/summary["candidates"]
    write_json(run/f"{part}_coverage.json",summary)
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("runs/semantic_transitions"))
    parser.add_argument("parts",nargs="*",default=["build", "train65536","dev","holdout","test"])
    args=parser.parse_args()
    data=CompetitionData()
    args.run.mkdir(parents=True,exist_ok=True)
    for part in args.parts:
        if part == "build":
            build(data,args.run)
        elif part in {"train65536","dev","holdout","test"}:
            export(data,args.run,part)
        else:
            raise ValueError(f"Unexpected part: {part}")


if __name__ == "__main__":
    main()
