"""Profile an item's audience using only user embeddings observed during train."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from threadpoolctl import threadpool_limits
from avito_data import CompetitionData
from avito_features import _ragged
from avito_rank import atomic_output, selected_tables, select_shards

DIR = Path("runs/v5audience")
D = 16
COLS = ["history__item_id","item_id","user_embedding","target"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)


def projection(data):
    vectors = []
    for name in data.shards("train")[:8]:
        table = data.read_shard(name,["user_embedding"])
        vectors.append(_ragged(table["user_embedding"])[1].reshape(-1,128))
    x = unit(np.concatenate(vectors).astype(np.float32))
    center = x.mean(axis=0)
    cov = np.cov(x.T)
    values, axes = np.linalg.eigh(cov)
    return center, (axes[:,-D:] / np.maximum(values[-D:],1e-7)**.25).astype(np.float32)


def user_features(t, center, axes):
    x = _ragged(t["user_embedding"])[1].reshape(-1,128).astype(np.float32)
    missing = ~np.any(x,axis=1)
    q = unit((unit(x)-center) @ axes)
    q[missing] = 0
    return q


@njit
def accumulate(off, items, labels, hoff, history, profiles, lookup, audience):
    for i in range(len(profiles)):
        for j in range(off[i],off[i+1]):
            raw = items[j]
            if raw <= 0 or raw >= len(lookup):
                continue
            local = lookup[raw]
            if local == 0:
                continue
            for k in range(D):
                audience[local,0,k] += profiles[i,k]
            audience[local,0,D] += 1
            if labels[j]:
                for k in range(D):
                    audience[local,1,k] += profiles[i,k]
                audience[local,1,D] += 1
        for j in range(hoff[i],hoff[i+1]):
            age = j-hoff[i]
            if age >= 32 and age % 3 != 0:
                continue
            raw = history[j]
            if raw <= 0 or raw >= len(lookup) or (age>0 and raw==history[j-1]):
                continue
            local = lookup[raw]
            if local:
                for k in range(D):
                    audience[local,2,k] += profiles[i,k]
                audience[local,2,D] += 1


def run():
    DIR.mkdir(exist_ok=True,parents=True)
    data=CompetitionData()
    ids=np.load("runs/v5domain/counts.npz")["item_ids"]
    lookup=np.zeros(ids.max()+1,dtype=np.int32)
    lookup[ids]=np.arange(1,len(ids)+1,dtype=np.int32)
    center, axes=projection(data)
    stats=np.zeros((len(ids)+1,3,D+1),dtype=np.float32)
    for j,(_,table) in enumerate(data.iter_shards("train",COLS),1):
        off, arr = _ragged(table["item_id"])
        hoff, history = _ragged(table["history__item_id"])
        labels = _ragged(table["target"])[1]
        accumulate(off,arr,labels,hoff,history,user_features(table,center,axes),lookup,stats)
        if j%64==0:
            print("train",j,flush=True)
    for part,split in [("dev","val"),("holdout","val"),("test","test")]:
        plan=select_shards(data.shards(split),split,0,666)
        with atomic_output(DIR/(part+".parquet")) as path:
            writer=None
            try:
                for table in selected_tables(data,plan,666,part,["item_id","feed_id","timestamp","user_embedding"]):
                    if not len(table):
                        continue
                    off,raw=_ragged(table["item_id"])
                    local=np.where(raw>0,lookup[np.clip(raw,0,len(lookup)-1)],0)
                    q=np.repeat(user_features(table,center,axes),np.diff(off),axis=0)
                    out={"feed_id":np.repeat(table["feed_id"].to_numpy(),np.diff(off)),"item_id":raw}
                    for idx,name in enumerate(("views","positive","history")):
                        profile=stats[local,idx,:D]
                        count=stats[local,idx,D]
                        length=np.linalg.norm(profile,axis=1)
                        dot=np.einsum("ij,ij->i",profile,q)
                        out[name+"_audience_match"]=dot/(2+count)
                        out[name+"_audience_cosine"]=(dot/np.maximum(length,1.e-7))*count/(2+count)
                        out[name+"_audience_focus"]=length/(2+count)
                    for name in ("positive","history"):
                        out[name+"_vs_exposure"]=out[name+"_audience_match"]-out["views_audience_match"]
                    result=pa.table(out)
                    if writer is None:
                        writer=pq.ParquetWriter(path,result.schema,compression="zstd")
                    writer.write_table(result)
            finally:
                if writer is not None:
                    writer.close()
        print(part,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
