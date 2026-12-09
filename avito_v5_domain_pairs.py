"""Count exact train co-visits for candidate/seed pairs needed at inference."""
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from avito_data import CompetitionData
from avito_features import _ragged

OUT = Path("runs/v5domainpairs")
NSEEDS = 8
SIZE = 1 << 26


@njit
def recent_seeds(history, offsets):
    seeds = np.zeros((len(offsets)-1, NSEEDS), dtype=np.int32)
    for row in range(len(seeds)):
        used = 0
        for p in range(offsets[row], offsets[row+1]):
            h = history[p]
            if h <= 0:
                continue
            seen = False
            for i in range(used):
                if h == seeds[row, i]:
                    seen = True
                    break
            if not seen:
                seeds[row, used] = h
                used += 1
                if used == NSEEDS:
                    break
    return seeds


@njit
def slot(keys, seed, cand):
    key = (np.uint64(seed) << np.uint64(32)) | np.uint64(cand)
    x = key ^ (key >> np.uint64(30))
    x *= np.uint64(0xbf58476d1ce4e5b9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94d049bb133111eb)
    x ^= x >> np.uint64(31)
    index = np.int64(x & np.uint64(len(keys)-1))
    while keys[index] and keys[index] != key:
        index = (index + 1) & (len(keys)-1)
    return index, key


@njit
def register(keys, seeds, cand, offsets, active):
    for i in range(len(seeds)):
        for s in seeds[i]:
            if s == 0:
                break
            active[s] = 1
            for j in range(offsets[i], offsets[i+1]):
                c = cand[j]
                if c > 0 and c != s:
                    a, key = slot(keys, s, c)
                    keys[a] = key


@njit
def walk(keys, counts, active, history, offsets):
    for i in range(len(offsets)-1):
        lo, hi = offsets[i], offsets[i+1]
        for j in range(lo, hi):
            s = history[j]
            if s <= 0 or s >= len(active) or not active[s]:
                continue
            for k in range(max(lo,j-3), min(hi,j+4)):
                c = history[k]
                if c == s or c <= 0:
                    continue
                a, key = slot(keys, s, c)
                if keys[a] and counts[a] < 65530:
                    counts[a] += 4-abs(j-k)


@njit
def query(keys, counts, seeds, cand, offsets):
    out = np.zeros((len(cand), 4), dtype=np.float32)
    for i in range(len(seeds)):
        for j in range(offsets[i], offsets[i+1]):
            c = cand[j]
            if c <= 0:
                continue
            for k in range(seeds.shape[1]):
                s = seeds[i,k]
                if s == 0:
                    break
                if s == c:
                    continue
                a, key = slot(keys, s, c)
                if keys[a]:
                    n = np.log1p(np.float32(counts[a]))
                    if n:
                        out[j,0] = max(out[j,0], n)
                        out[j,1] += n/(1+k*.25)
                        out[j,2] += 1
                        if k < 2:
                            out[j,3] = max(out[j,3],n)
    return out


def sources(data):
    for split in ["dev", "holdout", "test"]:
        part = "test" if split == "test" else "val"
        for _, batch in data.iter_shards(part, ["timestamp", "feed_id","history__item_id","item_id"]):
            if split != "test":
                from avito_rank import CUTOFF
                ts = batch["timestamp"].to_numpy()
                batch = batch.filter(pa.array(ts < CUTOFF if split == "dev" else ts >= CUTOFF))
            if not len(batch):
                continue
            hoff, hist = _ragged(batch["history__item_id"])
            off, cand = _ragged(batch["item_id"])
            yield split, batch["feed_id"].to_numpy(), recent_seeds(hist,hoff), off, cand


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = CompetitionData()
    keys = np.zeros(SIZE,np.uint64)
    counts = np.zeros(SIZE,np.uint16)
    maxid = 1
    for split, feed, seeds, off, cand in sources(data):
        maxid = max(maxid,int(seeds.max()))
    active = np.zeros(maxid+1, np.uint8)
    for split, feed, seeds, off, cand in sources(data):
        register(keys, seeds, cand, off, active)
    print("registered",np.count_nonzero(keys),"requested pairs,",active.sum(),"seeds",flush=True)
    start = time.monotonic()
    for i,(_,batch) in enumerate(data.iter_shards("train", ["history__item_id"])):
        off, hist = _ragged(batch["history__item_id"])
        walk(keys, counts, active, hist, off)
        if (i+1)%64 == 0:
            print(i+1, "shards in",int(time.monotonic()-start),"seconds",flush=True)
    writers = {}
    try:
        for split, feed, seeds, off, cand in sources(data):
            x = query(keys,counts,seeds,cand,off)
            cols = dict(feed_id=np.repeat(feed,np.diff(off)),item_id=cand)
            for i,name in enumerate(("pair_max","pair_sum","pair_links","pair_recent")):
                cols[name] = x[:,i]
            table = pa.table(cols)
            if split not in writers:
                writers[split] = pq.ParquetWriter(OUT / f"{split}_features.parquet", table.schema, compression="zstd")
            writers[split].write_table(table)
    finally:
        for w in writers.values():
            w.close()


if __name__ == "__main__":
    run()
