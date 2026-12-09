"""Fit a regularized randomized-slate embedding correction to a cross-fitted base stack."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_final import DEV_START, DEV_END, write_new, write_json
from avito_v5_domain import compare

RUN=Path("runs/v5latent")
FAST=Path("runs/v5stack_fast")
DIMS=12
RIDGE_INTERACTIONS=.50
RIDGE_ITEM=.25
CAND="item_id__embedding_idx"
HIST="history__item_id__embedding_idx"
KEYS=["feed_id","item_id"]


def unit(v):
    v=v.astype(np.float32,copy=False)
    return v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)


def pca(rows):
    x=unit(rows[np.any(rows!=0,axis=1)])
    mean=x.mean(axis=0)
    x-=mean
    variance,axes=np.linalg.eigh(x.T@x/len(x))
    whiten=axes[:,-DIMS:]/np.maximum(np.sqrt(variance[-DIMS:]),.035)
    return mean,whiten.astype(np.float32)


def basis():
    data=CompetitionData()
    train=data.embeddings("train")
    # Compact, uniformly spaced unlabeled blocks of training embedding rows.
    item=np.concatenate([train[k:k+512].copy() for k in np.linspace(0,len(train)-513,128,dtype=np.int64)])
    user=np.concatenate([pc.list_flatten(t["user_embedding"]).to_numpy().reshape(-1,128)
                         for _,t in data.iter_shards("train",columns=["user_embedding"],shards=data.shards("train")[::48])])
    im,ia=pca(item)
    um,ua=pca(user)
    np.savez(RUN/"basis.npz",im=im,ia=ia,um=um,ua=ua)


def projected(rows,mean,axes):
    valid=np.any(rows!=0,axis=1)
    return np.where(valid[:,None],np.clip((rows-mean)@axes,-4,4),0).astype(np.float32)


def flat(table,key):
    return pc.list_flatten(table[key]).to_numpy()


def iterate(part,proj):
    split="test" if part=="test" else "val"
    data=CompetitionData()
    bank=data.embeddings(split)
    cols=["feed_id","timestamp","item_id","user_embedding",CAND,HIST]
    for _,table in data.iter_shards(split,cols):
        if split=="val":
            stamp=table["timestamp"].to_numpy()
            table=table.take(np.flatnonzero((stamp>=DEV_START)&(stamp<DEV_END) if part=="dev" else stamp>=DEV_END))
        if not len(table):
            continue
        for batch in table.to_batches(max_chunksize=48):
            t=pa.Table.from_batches([batch])
            size=pc.list_value_length(t["item_id"]).to_numpy().astype(np.int32)
            candidate=flat(t,CAND)
            it=unit(bank[np.maximum(candidate,0)])
            it[candidate<0]=0
            cat_pc=projected(it,proj["im"],proj["ia"])
            user=unit(flat(t,"user_embedding").reshape(-1,128))
            u=projected(user,proj["um"],proj["ua"])
            hi=flat(t,HIST)
            hvec=unit(bank[np.maximum(hi,0)])
            hvec[hi<0]=0
            hs=pc.list_value_length(t[HIST]).to_numpy()
            starts=np.r_[0,np.cumsum(hs)[:-1]]
            # A sentinel supports feeds with a zero-length trailing history.
            padded=np.vstack([hvec,np.zeros((1,128),np.float32)])
            centroid=np.add.reduceat(padded,starts,axis=0)
            centroid[hs==0]=0
            h=projected(unit(centroid),proj["im"],proj["ia"])
            keys=pl.DataFrame({"feed_id":np.repeat(t["feed_id"].to_numpy(),size),"item_id":flat(t,"item_id")})
            yield keys, size, it*10, cat_pc, np.column_stack([u,h])


def dev_features(meta,proj):
    n=len(meta); nf=meta["feed_id"].n_unique()
    raw=np.empty((n,128),np.float32)
    cand=np.empty((n,DIMS),np.float32)
    context=np.empty((nf,2*DIMS),np.float32)
    size=np.empty(nf,np.int32)
    r=f=0
    for keys,s,rv,c,ctx in iterate("dev",proj):
        if not all(keys[k].equals(meta[k].slice(r,len(keys))) for k in KEYS):
            raise ValueError("Dev embedding rows differ from stack rows")
        raw[r:r+len(keys)]=rv
        cand[r:r+len(keys)]=c
        context[f:f+len(s)]=ctx
        size[f:f+len(s)]=s
        r+=len(keys); f+=len(s)
    if r!=n or f!=nf:
        raise ValueError("Missing early embeddings")
    return raw,cand,context,size


def scores(x,base,theta):
    raw,cand,ctx,size=x
    lin=theta[:128]
    bil=theta[128:].reshape(2*DIMS,DIMS)
    profile=ctx@bil
    return base+raw@lin+np.einsum("ij,ij->i",cand,np.repeat(profile,size,axis=0))


def fit(x,y,base,selected):
    raw,cand,ctx,size=x
    start=np.r_[0,np.cumsum(size)[:-1]]
    npos=np.add.reduceat(y,start).astype(int)
    idcg=np.r_[0.,np.cumsum(1/np.log2(2+np.arange(npos.max())))]
    query=(npos/idcg[npos]*selected[start]).astype(np.float32)
    total=query.sum()
    observed=(y*np.repeat(query/npos,size)).astype(np.float32)
    ridge=np.r_[np.full(128,RIDGE_ITEM),np.full(2*DIMS*DIMS,RIDGE_INTERACTIONS)].astype(np.float32)
    def objective(params):
        theta=params.astype(np.float32)
        z=scores(x,base,theta)
        peak=np.maximum.reduceat(z,start)
        ex=np.exp(z-np.repeat(peak,size))
        denom=np.add.reduceat(ex,start)
        residual=(ex*np.repeat(query/denom,size)-observed)/total
        agg=np.add.reduceat(residual[:,None]*cand,start,axis=0)
        gradient=np.r_[raw.T@residual,(ctx.T@agg).ravel()]+ridge*theta
        val=(np.dot(np.log(denom)+peak,query)-np.dot(z,observed))/total
        val+=.5*np.dot(theta,ridge*theta)
        return np.float64(val),gradient.astype(np.float64)
    result=minimize(objective,np.zeros(len(ridge)),method="L-BFGS-B",jac=True,
                    options=dict(maxiter=40,ftol=1e-9,gtol=1e-5))
    return result.x.astype(np.float32)


def train(proj):
    meta=pl.read_parquet(".avito_cache/dev_fullprior.parquet",columns=KEYS+["target","user_id","timestamp"])
    x=dev_features(meta,proj)
    label=meta["target"].to_numpy().astype(np.float32)
    detail={}; oof=np.empty(len(meta),np.float32); control=np.empty_like(oof)
    with np.load(RUN/"stack_logits.npz") as d:
        for tag in ["0","1","2","chronological","full"]:
            mask=(d["fold"]!=int(tag) if tag.isdigit() else d["chronological"]
                  if tag=="chronological" else np.ones(len(meta),bool))
            baseline=d["base_"+tag]
            theta=fit(x,label,baseline,mask)
            prediction=scores(x,baseline,theta)
            if tag.isdigit():
                oof[~mask]=prediction[~mask]
                control[~mask]=baseline[~mask]
            elif tag=="chronological":
                detail["chronological_vs_fast"]=compare(meta.filter(~mask),baseline[~mask],prediction[~mask])
            else:
                np.save(RUN/"coefficients.npy",theta)
            print(tag,"done; coefficient rms",np.sqrt(np.mean(theta**2)),flush=True)
    detail["oof_vs_fast"]=compare(meta,control,oof)
    fast=pl.read_parquet(FAST/"dev.parquet")
    detail["oof_vs_published_fast"]=compare(meta,fast["score"].to_numpy(),oof)
    write_json(RUN/"fit.json",detail)
    print(json.dumps(detail),flush=True)
    write_new(RUN/"dev.parquet",lambda p: meta.select(KEYS).with_columns(pl.Series("score",oof)).write_parquet(p,compression="zstd"))


def apply(part,proj):
    base=pl.read_parquet(FAST/(part+".parquet"))
    theta=np.load(RUN/"coefficients.npy")
    def emit(temp):
        n=0
        schema=pa.schema([("feed_id",pa.int32()),("item_id",pa.int32()),("score",pa.float32())])
        with pq.ParquetWriter(temp,schema,compression="zstd") as writer:
            for keys,s,raw,c,ctx in iterate(part,proj):
                reference=base.slice(n,len(keys))
                if not all(keys[k].equals(reference[k]) for k in KEYS):
                    raise ValueError("Embedding and stack predictions differ for "+part)
                p=scores((raw,c,ctx,s),reference["score"].to_numpy(),theta)
                if not np.isfinite(p).all():
                    raise ValueError("Non-finite latent prediction")
                writer.write_table(keys.with_columns(pl.Series("score",p)).to_arrow().cast(schema))
                n+=len(keys)
        if n!=len(base):
            raise ValueError("Incomplete inference")
    write_new(RUN/(part+".parquet"),emit)
    print(part,"ready",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["basis","train","holdout","test"],nargs="+")
    args=parser.parse_args()
    pa.set_cpu_count(1)
    RUN.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        for step in args.mode:
            if step=="basis":
                basis()
                continue
            with np.load(RUN/"basis.npz") as d:
                proj=dict(d)
            if step=="train":
                train(proj)
            else:
                apply(step,proj)
            gc.collect()
