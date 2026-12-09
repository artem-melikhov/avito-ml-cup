"""Sampled listwise ranker with event-source-aware attention on user history."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from avito_data import CompetitionData
from avito_compact import compact_embeddings
from avito_final import write_new
from avito_rank import CUTOFF
from avito_neural import DEV_START


HIST = 'history__item_id__embedding_idx'
CAND = 'item_id__embedding_idx'
NUM = ['f1', 'f2', 'f3', 'f4', 'f5']
COLS = ['feed_id', 'timestamp', 'user_embedding', 'category_id', 'item_id', CAND, HIST,
        'history__category_id', 'history__event_source', 'history__event_type', *NUM]
STEPS = np.array([0,1,2,3,4,5,6,7,8,9,11,14,18,23,29,36,45,55,68,84,103,127,156,192,236])
NEG = 12


def flat(t, c):
    return t[c].combine_chunks().flatten().to_numpy(zero_copy_only=False)


def offsets(t, c):
    return t[c].combine_chunks().offsets.to_numpy().astype(np.int64)


def pack(t, rng, train):
    n = len(t)
    offs = offsets(t, 'item_id')
    lengths = np.diff(offs)
    group = np.repeat(np.arange(n), lengths)
    row = np.arange(len(group)) - offs[group]
    shape = (n, int(lengths.max()))
    if train:
        target = flat(t, 'target').astype(bool)
        valid = np.zeros(shape, bool)
        valid[group, row] = True
        hits = np.zeros_like(valid)
        hits[group, row] = target
        random = rng.random(shape, dtype=np.float32)
        positive = np.argmax(np.where(hits, random, -1), axis=1)
        negatives = np.where(valid & ~hits, random, -1)
        count = min(NEG, shape[1])
        negative = np.argpartition(negatives, -count, axis=1)[:, -count:]
        keep = np.any(hits, axis=1) & np.any(negatives >= 0, axis=1)
        local = np.column_stack([positive, negative])[keep]
        mask = np.column_stack([np.ones(n, bool), np.take_along_axis(negatives, negative, axis=1) >= 0])[keep]
    else:
        keep = np.ones(n, bool)
        local = np.broadcast_to(np.arange(shape[1]),shape)
        mask = local < lengths[:,None]
    take = offs[:-1][keep,None] + np.minimum(local, lengths[keep,None]-1)
    # Slate statistics always use all supplied candidates, including unsampled negatives.
    num = np.stack([flat(t,c) for c in NUM], axis=1)
    means = np.add.reduceat(num,offs[:-1],axis=0) / lengths[:,None]
    cat = flat(t,'category_id')
    category_counts = np.bincount(group*64 + cat, minlength=n*64).reshape(n,64)
    x = {'index':flat(t,CAND)[take], 'cat':cat[take], 'num':num[take], 'mask':mask,
         'mean':means[keep].astype(np.float32), 'user':flat(t,'user_embedding').reshape(n,128)[keep],
         'share':(category_counts[np.flatnonzero(keep)[:,None],cat[take]] / lengths[keep,None]).astype(np.float32),
         'feed':t['feed_id'].to_numpy()[keep], 'id':flat(t,'item_id')[take]}
    if train:
        x['pos'] = flat(t,'pos')[take]
    hoff = offsets(t,HIST)
    hlen = np.diff(hoff)
    # Sample recent events densely, long-term events log-spaced. Add the four most recent
    # less-frequent event types after the first ten interactions, retaining actual recency.
    maxh = max(1,int(hlen.max()))
    group_h = np.repeat(np.arange(n),hlen)
    row_h = np.arange(len(group_h)) - hoff[group_h]
    event = flat(t,'history__event_type')
    weak = np.full((n,max(maxh,4)), 32767, np.int16)
    rare = (event >= 5) & (row_h >= 10)
    weak[group_h[rare],row_h[rare]] = row_h[rare]
    rare_positions = np.partition(weak,3,axis=1)[:,:4]
    rare_positions.sort(axis=1)
    # Do not duplicate positions already selected by the fixed schedule.
    rare_positions[np.isin(rare_positions,STEPS)] = 32767
    hpos = np.column_stack([np.broadcast_to(STEPS,(n,len(STEPS))),rare_positions])[keep]
    hvalid = hpos < hlen[keep,None]
    htake = np.where(hvalid, hoff[:-1][keep,None] + hpos, len(event))
    for key,c,fill in [('hindex',HIST,-1),('hcat','history__category_id',0),('source','history__event_source',0),('event','history__event_type',0)]:
        values = flat(t,c)
        x[key] = np.r_[values, np.array([fill], dtype=values.dtype)][htake]
    x['hpos'] = np.where(hvalid,hpos,0).astype(np.int16)
    return x


def extract(x, matrix):
    for src,dst in [('index','item'),('hindex','past')]:
        idx = x.pop(src)
        x[dst] = matrix[np.maximum(idx,0)]
        x[dst][idx<0] = 0
    return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat = nn.Embedding(64, 12)
        self.event = nn.Embedding(11, 6, padding_idx=0)
        self.source = nn.Embedding(32, 6)
        self.item = nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32))
        self.user = nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32))
        self.hist = nn.Sequential(nn.Linear(128+24,48),nn.GELU(),nn.Linear(48,32))
        self.head = nn.Sequential(nn.Linear(32*5 + 15 + 12 + 4 + 8,112),nn.LayerNorm(112),nn.GELU(),nn.Dropout(.08),
                                  nn.Linear(112,48),nn.GELU(),nn.Linear(48,1))

    def forward(self, x):
        v = F.normalize(x['item'].float(), dim=-1)
        h = F.normalize(x['past'].float(), dim=-1)
        u = F.normalize(x['user'].float(), dim=-1)
        c = self.item(v*10)
        up = self.user(u*10)[:,None,:].expand_as(c)
        history_cat = x['hcat'].long()
        event = x['event'].long()
        source = x['source'].long()
        valid = event[:,None,:] > 0
        usable = valid & x['past'].any(dim=-1)[:,None,:]
        projected = self.hist(torch.cat([h*10, self.cat(history_cat), self.event(event), self.source(source)],dim=-1))
        similarity = v @ h.transpose(1,2)
        equal = x['cat'].long()[:,:,None] == history_cat[:,None,:]
        recency = torch.log1p(x['hpos'].float())[:,None,:]
        logits = c @ projected.transpose(1,2) * .18 + 6*similarity + .8*equal - .3*recency
        attn = torch.softmax(logits.masked_fill(~valid,-999),dim=-1) * valid
        context = attn @ projected
        summary=[]
        for mask in [usable,usable & (recency < 2.1),usable & (event[:,None,:]==1),usable & (event[:,None,:]>=3),
                     usable & (source[:,None,:]==0),usable & (source[:,None,:]==1),usable & (source[:,None,:]>=2),usable & equal]:
            summary.append(similarity.masked_fill(~mask,-2).amax(dim=-1).clamp_min(-1))
        num = x['num']
        mu = x['mean'][:,None,:].expand_as(num)
        extras = [(v*u[:,None,:]).sum(-1), x['share'], (~x['item'].any(-1)).float(),(attn*equal).sum(-1)]
        features = torch.cat([c, up, c*up, context, c*context, num, mu, num-mu, self.cat(x['cat'].long()),
                              torch.stack(extras+summary,dim=-1)], dim=-1)
        return self.head(features).squeeze(-1)


def tensors(x, idx):
    return {k:torch.from_numpy(v[idx]) for k,v in x.items() if k not in ('id','feed')}


def stage(data, names, rng, model, optimizer, epochs):
    chunks = [pack(data.read_shard(name,COLS+['target','pos']),rng,True) for name in names]
    x = {k:np.concatenate([ch[k] for ch in chunks]) for k in chunks[0]}
    del chunks
    compact = compact_embeddings(data.embeddings('train'), [pa.table({CAND:pa.ListArray.from_arrays(
        np.arange(0,x['index'].size+1,x['index'].shape[1],dtype=np.int32),x['index'].ravel()),
        HIST:pa.ListArray.from_arrays(np.arange(0,x['hindex'].size+1,x['hindex'].shape[1],dtype=np.int32),x['hindex'].ravel())})])
    x = extract(x,compact)
    del compact
    n=len(x['feed'])
    model.train()
    for epoch in range(epochs):
        order=rng.permutation(n)
        for start in range(0,n,160):
            batch=tensors(x,order[start:start+160])
            pred=model(batch)
            # Approximate the propensity of an observed train action at its display position.
            logits=pred - .58*torch.log1p(batch['pos'].float())
            loss = -torch.log_softmax(logits.masked_fill(~batch['mask'],-999),dim=1)[:,0].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.0)
            optimizer.step()
    return n


def evaluate(data, model, run, split):
    source = 'test' if split=='test' else 'val'
    matrix=data.embeddings(source)
    schema=pa.schema([('feed_id',pa.int32()),('item_id',pa.int32()),('score',pa.float32())])
    model.eval()
    @torch.inference_mode()
    def build(path):
        with pq.ParquetWriter(path, schema, compression='zstd') as writer:
            for name in data.shards(source):
                t=data.read_shard(name,COLS)
                if source=='val':
                    ts=t['timestamp'].to_numpy()
                    t=t.take(np.flatnonzero(((ts>=DEV_START)&(ts<CUTOFF)) if split=='dev' else ts>=CUTOFF))
                for chunk in t.to_batches(max_chunksize=32):
                    if not len(chunk):
                        continue
                    x=extract(pack(pa.Table.from_batches([chunk]),None,False),matrix)
                    s=model(tensors(x,slice(None))).numpy()
                    mask=x['mask']
                    writer.write_table(pa.Table.from_arrays([np.broadcast_to(x['feed'][:,None],s.shape)[mask],x['id'][mask],s[mask]],schema=schema))
    write_new(run/f'{split}.parquet',build)
    print('wrote',split,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('runs/v5embed'))
    p.add_argument('--stages',type=int,default=12)
    p.add_argument('--shards',type=int,default=8)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--score-only',action='store_true')
    args=p.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    pa.set_cpu_count(2)
    rng=np.random.default_rng(814)
    torch.manual_seed(814)
    data=CompetitionData()
    model=Model()
    start=time.monotonic()
    path=args.run/'model.pt'
    names=rng.permutation(data.shards('train'))
    n=0
    if not args.score_only:
        optimizer=torch.optim.AdamW(model.parameters(), lr=.001,weight_decay=.003)
        for st in range(args.stages):
            if st==args.stages//2:
                optimizer.param_groups[0]['lr']=.0005
            n+=stage(data,names[st*args.shards:(st+1)*args.shards],rng,model,optimizer,args.epochs)
            torch.save(model.state_dict(),args.run/'latest.pt')
            print(f'stage {st+1}/{args.stages}, {n} feeds, {time.monotonic()-start:.1f}s',flush=True)
        write_new(path,lambda dest:torch.save(model.state_dict(),dest))
        (args.run/'training.json').write_text(json.dumps({'eligible_feeds':n,'shards':names[:args.stages*args.shards].tolist(),'epochs':args.epochs,'seed':814,'negative_sample':NEG},indent=2))
    model.load_state_dict(torch.load(path,weights_only=True))
    for split in ['dev','holdout','test']:
        evaluate(data,model,args.run,split)


if __name__=='__main__':
    main()
