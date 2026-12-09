"""Rebuild fold-specific early stack logits without exposing a user's fold to either fit."""

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import avito_v5_stack as stack
from avito_v5_domain_logit import predict
from avito_v5_domain import Inputs, DIR as STATE_DIR

RUN = Path("runs/v5latent")
FAST = Path("runs/v5stack_fast")


def train_fold(matrix, base, meta, selected, names):
    x = np.ascontiguousarray(matrix[selected])
    # Avoid allocating a full float64 matrix during std on this Mac.
    center = x.mean(axis=0,dtype=np.float64)
    squares = np.zeros(len(names))
    for block in np.array_split(x,max(1,len(x)//16000)):
        diff = block.astype(np.float64)-center
        squares += np.sum(diff*diff,axis=0)
    scale = np.maximum(np.sqrt(squares/len(x)),1e-4).astype(np.float32)
    scale[[i for i,n in enumerate(names) if n.startswith("category_")]] = 1
    center = center.astype(np.float32)
    x -= center
    x /= scale
    np.clip(x,-8,8,out=x)
    b = base[selected]
    y = meta["target"].to_numpy()[selected].astype(np.float32)
    feed = meta["feed_id"].to_numpy()[selected]
    starts = np.r_[0,np.flatnonzero(feed[1:]!=feed[:-1])+1]
    size = np.diff(np.r_[starts,len(feed)])
    npos = np.add.reduceat(y,starts).astype(int)
    inv = 1 / np.r_[0.,np.cumsum(1/np.log2(2+np.arange(npos.max())))][npos]
    weight = (npos*inv.astype(np.float32)).astype(np.float32)
    expected = y*np.repeat(inv.astype(np.float32),size)
    total = weight.sum()
    def objective(params):
        c=params.astype(np.float32)
        z=b+x@c
        maxima=np.maximum.reduceat(z,starts)
        ex=np.exp(z-np.repeat(maxima,size))
        sums=np.add.reduceat(ex,starts)
        diff=ex*np.repeat(weight/sums,size)-expected
        loss=(np.dot(maxima+np.log(sums),weight)-np.dot(z,expected))/total+.0065*np.dot(c,c)
        grad=x.T@diff/total+.013*c
        return np.float64(loss),grad.astype(np.float64)
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                    options={"maxiter":55,"ftol":1e-8,"gtol":1e-5})
    return {"coef":result.x.astype(np.float32),"scale":scale,"center":center}


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    stack.RANKERS=json.loads((FAST/"manifest.json").read_text())["rankers"]
    with np.load(STATE_DIR/"counts.npz") as src:
        state=Inputs(src)
    meta=pl.read_parquet(".avito_cache/dev_fullprior.parquet",columns=["feed_id","item_id","target","timestamp","user_id"])
    n=len(meta)
    base=np.empty(n,np.float32)
    path=RUN/"stack_design.npy"
    idx=0
    for m,x,b,names in stack.enriched("dev",state):
        if not idx:
            matrix=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(n,len(names)))
        if not all(m[k].equals(meta[k].slice(idx,len(m))) for k in ["feed_id","item_id"]):
            raise ValueError("Early stack alignment mismatch")
        matrix[idx:idx+len(x)]=x
        base[idx:idx+len(x)]=b
        idx+=len(x)
    if idx!=n:
        raise ValueError("Incomplete early stack features")
    matrix.flush()
    del state,matrix,x
    gc.collect()
    uid=meta["user_id"].to_numpy().astype(np.int64)
    feed=meta["feed_id"].to_numpy().astype(np.int64)
    fold=pl.Series(np.where(uid>0,uid,-(feed+1))).hash(seed=129).to_numpy()%3
    times=meta["timestamp"].to_numpy()
    threshold=np.median(meta.select("feed_id","timestamp").unique()["timestamp"].to_numpy())
    output={}
    for label,mask in [(str(k), fold!=k) for k in range(3)]+[("chronological",times<threshold),("full",np.ones(n,bool))]:
        matrix=np.load(path,mmap_mode="r")
        if label=="full":
            with np.load(FAST/"model.npz") as src:
                model=dict(src)
        else:
            model=train_fold(matrix,base,meta,mask,names)
        pred=np.zeros(n,np.float32)
        for start in range(0,n,16000):
            sl=slice(start,start+16000)
            pred[sl]=predict(matrix[sl],base[sl],model)
        output[label]=pred
        del matrix
        print("refit early stack",label,flush=True)
    stack_oof=np.choose(fold.astype(np.int32),[output[str(k)] for k in range(3)])
    orig=pl.read_parquet(FAST/"dev.parquet")
    if not all(orig[k].equals(meta[k]) for k in ["feed_id","item_id"]):
        raise ValueError("Existing OOF alignment mismatch")
    print("recomputed OOF score max difference",float(np.max(np.abs(stack_oof-orig["score"].to_numpy()))),flush=True)
    np.savez(RUN/"stack_logits.npz",fold=fold.astype(np.int8),chronological=times<threshold,**{("base_"+k):v for k,v in output.items()})
    path.unlink()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
