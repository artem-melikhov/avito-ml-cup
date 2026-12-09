"""Build personalized semantic profiles from earlier labeled training impressions."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri
from scipy.optimize import minimize
import polars as pl
from avito_data import CompetitionData
from avito_final import combine, scores, write_json
from avito_neural import DEV_START
from avito_rank import CUTOFF
from avito_v5_embed import CAND, flat, offsets

RUN=Path('runs/v5embed/profile')
KEYS=['feed_id','item_id']
NAMES=['max_positive_cosine','top3_positive_cosine','positive_centroid_cosine','direct_previous_click',
       'has_previous_click_with_same_category','max_positive_cosine_in_category']


def build(data):
    valid_users=np.unique(np.concatenate([t['user_id'].to_numpy() for split in ['val','test'] for _,t in data.iter_shards(split,columns=['user_id'])]))
    valid_users=valid_users[valid_users>0]
    users=[]
    items=[]
    vectors=[]
    cats=[]
    for _,t in data.iter_shards('train',columns=['user_id','item_id',CAND,'target','category_id']):
        ids=t['user_id'].to_numpy()
        t=t.take(np.flatnonzero(np.isin(ids,valid_users)))
        if len(t):
            positive=flat(t,'target')>0
            u=np.repeat(t['user_id'].to_numpy(),np.diff(offsets(t,'item_id')))
            users.append(u[positive])
            items.append(flat(t,'item_id')[positive])
            vectors.append(flat(t,CAND)[positive])
            cats.append(flat(t,'category_id')[positive])
    users=np.concatenate(users)
    order=np.argsort(users,kind='stable')
    users=users[order]
    items=np.concatenate(items)[order]
    ids=np.concatenate(vectors)[order]
    cat=np.concatenate(cats)[order]
    mat=data.embeddings('train')
    ids_unique,ix=np.unique(ids,return_inverse=True)
    raw=mat[np.maximum(ids_unique,0)]
    raw[ids_unique<0]=0
    with open(RUN/'profiles.npz','wb') as f:
        np.savez(f,users=users,items=items,raw=raw[ix],categories=cat)
    print('learned profiles',len(np.unique(users)),len(users),flush=True)


def features(data, part, bank):
    users,items,cats=(bank[k] for k in ('users','items','categories'))
    vectors=bank['raw'].astype(np.float32)
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1)
    split='test' if part=='test' else 'val'
    mat=data.embeddings(split)
    rows=[]
    cols=['user_id','item_id',CAND,'category_id','feed_id','timestamp']
    for _,t in data.iter_shards(split,columns=cols):
        if split=='val':
            ts=t['timestamp'].to_numpy()
            t=t.take(np.flatnonzero(((ts>=DEV_START)&(ts<CUTOFF)) if part=='dev' else ts>=CUTOFF))
        if not len(t):
            continue
        us=t['user_id'].to_numpy()
        offs=offsets(t,'item_id')
        first=np.searchsorted(users,us)
        last=np.searchsorted(users,us,'right')
        cand=flat(t,'item_id')
        ci=flat(t,CAND)
        cat=flat(t,'category_id')
        obj=np.zeros((len(cand),len(NAMES)),np.float32)
        for i in np.flatnonzero(last>first):
            r=slice(offs[i],offs[i+1])
            hist=slice(first[i],last[i])
            idst=ci[r]
            v=mat[np.maximum(idst,0)].astype(np.float32)
            v[idst<0]=0
            v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1)
            hv=vectors[hist]
            same=cat[r,None]==cats[None,hist]
            sim=v@hv.T
            top=min(3,len(hv))
            cent=hv.sum(axis=0)
            obj[r,0]=sim.max(axis=1)
            obj[r,1]=np.partition(sim,-top,axis=1)[:,-top:].mean(axis=1)
            obj[r,2]=v@cent/max(np.linalg.norm(cent),1e-7)
            obj[r,3]=np.isin(cand[r],items[hist])
            obj[r,4]=same.any(axis=1)
            obj[r,5]=np.where(same,sim,-1).max(axis=1).clip(0,1)
        rows.append(pl.DataFrame({'feed_id':np.repeat(t['feed_id'].to_numpy(),np.diff(offs)),'item_id':cand,**{name:obj[:,j] for j,name in enumerate(NAMES)}}))
    table=pl.concat(rows)
    table.write_parquet(RUN/f'{part}_features.parquet')
    print(part,len(table),flush=True)


def assemble(part):
    base=scores('submission_v2.parquet') if part=='test' else combine(scores(f'runs/fullprior/{part}.parquet'),scores(f'runs/second/neural/{part}.parquet'),.25,'percentile')
    meta=pl.read_parquet(f'.avito_cache/{part}_fullprior.parquet',columns=KEYS+['user_id','feed_size']+(['target'] if part=='dev' else []))
    frame=meta.join(base,on=KEYS,how='left',validate='1:1').join(pl.read_parquet(RUN/f'{part}_features.parquet'),on=KEYS,how='left',validate='1:1')
    assert frame.null_count().to_numpy().sum()==0
    base=ndtri(np.clip((frame['score'].to_numpy()-.5)/frame['feed_size'].to_numpy(),1e-6,1-1e-6))
    x=frame.select(NAMES).to_numpy()
    return frame,base,x


def fit(x,base,frame,mask):
    y=frame['target'].to_numpy()[mask]
    fid=frame['feed_id'].to_numpy()[mask]
    x=x[mask].astype(float)
    base=base[mask]*.7
    starts=np.r_[0,np.flatnonzero(fid[1:]!=fid[:-1])+1]
    npos=np.add.reduceat(y,starts)
    group=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(y)]))
    weight=1/np.maximum(1,npos[group])
    eligible=(npos>0).sum()
    def objective(w):
        logits=base+x@w
        maxima=np.maximum.reduceat(logits,starts)
        shifted=logits-maxima[group]
        exp=np.exp(shifted)
        sums=np.add.reduceat(exp,starts)
        prob=exp/sums[group]
        nll=-(y*weight*(shifted-np.log(sums)[group])).sum()
        grad=x.T@(prob*(npos[group]>0)-y*weight)
        ridge=np.array([3,3,3,1,3,3])
        return nll/eligible+(ridge*w*w).sum()/eligible, (grad+2*ridge*w)/eligible
    return minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-2,2)]*x.shape[1]).x


def score():
    frame,base,x=assemble('dev')
    user=frame['user_id']
    fold=(user.hash(seed=924).to_numpy()%3).astype(int)
    present=np.any(x!=0,axis=1)
    y=frame['target'].to_numpy()
    src=frame['feed_id'].to_numpy()
    # Include entire feeds when at least one candidate has prior evidence.
    has=np.isin(src,np.unique(src[present]))
    res=base*.7
    for k in range(3):
        w=fit(x,base,frame,has & (fold!=k))
        m=fold==k
        res[m]+=x[m]@w
    from avito_eval import per_feed_ndcg
    b=per_feed_ndcg(src,y,base)
    p=per_feed_ndcg(src,y,res.astype(np.float32))
    print('paired dev',b['ndcg'].mean(),p['ndcg'].mean(),flush=True)
    frame.select(KEYS).with_columns(pl.Series('score',res.astype(np.float32))).write_parquet(RUN/'dev.parquet')
    w=fit(x,base,frame,has)
    write_json(RUN/'weights.json',dict(zip(NAMES,w)))
    for part in ['holdout','test']:
        frame,base,x=assemble(part)
        out=base*.7+x@w
        frame.select(KEYS).with_columns(pl.Series('score',out.astype(np.float32))).write_parquet(RUN/f'{part}.parquet')


def main():
    RUN.mkdir(exist_ok=True)
    pa.set_cpu_count(1)
    data=CompetitionData()
    file=RUN/'profiles.npz'
    if not file.exists():
        build(data)
    with np.load(file) as bank:
        for part in ['dev','holdout','test']:
            if not (RUN/f'{part}_features.parquet').exists():
                features(data,part,bank)
    score()

if __name__=='__main__':
    main()
