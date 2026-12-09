"""Estimate session intent from leave-one-out slate neighbors and the full event history."""
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_features import _ragged
from avito_final import KEYS, scores
from avito_rank import atomic_output, select_shards, selected_tables

RUN = Path("runs/v5affinity")
ITEM = "item_id__embedding_idx"
HIST = "history__item_id__embedding_idx"
EVENT = "history__event_type"
SOURCE = "history__event_source"
FLOATS = [f"f{i}" for i in range(1, 6)]


def directions(indices, matrix):
    vectors = matrix[np.maximum(indices, 0)].astype(np.float32)
    vectors[indices < 0] = 0
    return vectors / np.maximum(1e-6, np.linalg.norm(vectors, axis=1, keepdims=True))


def top3(values):
    k = min(3, values.shape[1])
    return np.partition(values, -k, axis=1)[:, -k:].mean(axis=1)


def session_features(items, history, event, source, user, numeric, tree, neural):
    n = len(items)
    cols = dict(tree=tree, neural=neural)
    cols.update(zip(FLOATS, numeric.T))
    for name, val in (("tree", tree), ("neural", neural)):
        cols[name + "_gap"] = val - val.max()
    user = user.astype(np.float32)
    cos = items @ (user / max(1e-6, np.linalg.norm(user)))
    cols["user_cosine"] = cos
    cols["missing"] = np.all(items == 0, axis=1)
    similar = items @ items.T
    different = ~np.eye(n, dtype=bool)
    similarities = np.where(different, similar, -1.0)
    cols["neighbor_mean"] = (similar * different).sum(axis=1) / max(n-1, 1)
    cols["neighbor_max"] = similarities.max(axis=1)
    cols["neighbor_top3"] = top3(similarities)
    # Weighted leave-one-out neighbors: both density and the interest their scores predict.
    weights = np.exp(12 * (similarities - similarities.max(axis=1, keepdims=True))) * different
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-7)
    cols["neighbor_tree"] = weights @ tree - tree.mean()
    cols["neighbor_net"] = weights @ neural - neural.mean()
    cols["neighbor_user"] = weights @ cos
    valid = np.any(history != 0, axis=1)
    history, event, source = history[valid], event[valid], source[valid]
    ages = np.flatnonzero(valid)
    cosines = items @ history.T
    recency = np.exp2(-ages / 24).astype(np.float32)
    # Each past event votes for candidates relative to the competing offers in this slate.
    for name, mask in (("all", np.ones(len(event), bool)), ("recent", ages < 12),
                       ("type1", event == 1), ("type2", event == 2), ("type3", event == 3),
                       ("other", event > 3), ("source0", source == 0), ("source1", source == 1),
                       ("source2plus", source >= 2)):
        values = cosines[:, mask]
        if values.shape[1]:
            cols[name + "_max"] = values.max(axis=1)
            cols[name + "_top3"] = top3(values)
            cols[name + "_mean"] = values.mean(axis=1)
        else:
            for metric in ("max", "top3", "mean"):
                cols[name + "_" + metric] = np.zeros(n)
    if cosines.shape[1]:
        votes = np.exp(20 * (cosines - cosines.max(axis=0)))
        votes /= votes.sum(axis=0)
        cols["vote"] = np.log1p(n * votes.mean(axis=1))
        cols["vote_recent"] = np.log1p(n * (votes @ recency) / recency.sum())
        row = np.argmax(cosines, axis=1)
        cols["best_age"] = np.log1p(ages[row])
        cols["best_event"] = event[row]
        cols["best_source"] = source[row]
    else:
        for name in ("vote", "vote_recent", "best_age", "best_event", "best_source"):
            cols[name] = np.zeros(n)
    for name in ("all_max", "all_top3", "vote","vote_recent","neighbor_mean"):
        cols[name + "_gap"] = cols[name] - cols[name].mean()
    prior = 0.75 * tree + 0.25 * neural
    cols["offset"] = prior - logsumexp(prior) + np.log(2)
    return {k: np.asarray(v, dtype=np.float32) for k,v in cols.items()}


CHOICE = ["neighbor_mean", "neighbor_top3", "neighbor_tree", "neighbor_net", "neighbor_user",
          "type1_max","type2_max","type3_max","other_max","source0_max","source1_max",
          "all_max","all_top3","vote","vote_recent","best_age","best_event","best_source"]


def build(part, features_only=False):
    split = "test" if part == "test" else "val"
    data = CompetitionData()
    matrix = data.embeddings(split)
    columns = ["feed_id","user_id","timestamp","item_id","category_id",ITEM,HIST,EVENT,SOURCE,"user_embedding",*FLOATS]
    tree = "submission" if part == "test" else part
    pair = scores(f"runs/fullprior/{tree}.parquet").rename({"score":"tree"}).join(
        scores(f"runs/second/neural/{part}.parquet").rename({"score":"neural"}),on=KEYS,validate="1:1")
    if part == "dev":
        pair = pair.join(pl.read_parquet(".avito_cache/dev.parquet",columns=KEYS+["target"]),on=KEYS,validate="1:1")
    # Batch lookup through sorted integers uses a bounded working set for scoring.
    index = pair["feed_id"].to_numpy().astype(np.int64) * (1 << 32) + pair["item_id"].to_numpy()
    order = np.argsort(index)
    index = index[order]
    plan = select_shards(data.shards(split),split,0,666)
    model = None if part == "dev" or features_only else CatBoostClassifier().load_model(str(RUN/"model.cbm"))
    target = RUN / ("dev_features.parquet" if model is None else part + ".parquet")
    if features_only:
        target = RUN / (part + "_choice.parquet")
    total = 0
    with atomic_output(target) as temp:
        writer = None
        try:
            for table in selected_tables(data,plan,666,part,columns):
                for batch in table.to_batches(max_chunksize=256):
                    if not len(batch):
                        continue
                    rag = {k:_ragged(batch[k]) for k in columns if k not in ["feed_id","user_id","timestamp"]}
                    feed = batch["feed_id"].to_numpy()
                    ends, ids = rag["item_id"]
                    repeated = np.repeat(feed,np.diff(ends))
                    query = repeated.astype(np.int64) * (1 << 32) + ids
                    selected = np.searchsorted(index,query)
                    if np.any(selected >= len(index)) or not np.array_equal(index[selected],query):
                        raise ValueError("Base scores have different candidate keys")
                    rows = order[selected]
                    tree_score, neural_score = [pair[k].to_numpy()[rows] for k in ("tree","neural")]
                    all_items = directions(rag[ITEM][1],matrix)
                    all_hist = directions(rag[HIST][1],matrix)
                    numeric = np.column_stack([rag[k][1] for k in FLOATS])
                    inputs = []
                    for i in range(len(feed)):
                        c = slice(ends[i],ends[i+1])
                        h = slice(*rag[HIST][0][i:i+2])
                        u = slice(*rag["user_embedding"][0][i:i+2])
                        inputs.append(session_features(all_items[c], all_hist[h], rag[EVENT][1][h],
                                                       rag[SOURCE][1][h],rag["user_embedding"][1][u],numeric[c],
                                                       tree_score[c],neural_score[c]))
                    combined = {k:np.concatenate([d[k] for d in inputs]) for k in inputs[0]}
                    combined["category"] = rag["category_id"][1]
                    out = {"feed_id":repeated, "item_id":ids}
                    if features_only:
                        out.update({k:combined[k] for k in CHOICE})
                    elif model is None:
                        out.update(combined)
                        out["target"] = pair["target"].to_numpy()[rows]
                        out["user_id"] = np.repeat(batch["user_id"].to_numpy(),np.diff(ends))
                    else:
                        x = np.column_stack([combined[k] for k in model.feature_names_])
                        out["score"] = (model.predict(x,prediction_type="RawFormulaVal",thread_count=1) + combined["offset"]).astype(np.float32)
                    result = pa.table(out)
                    if writer is None:
                        writer = pq.ParquetWriter(temp,result.schema,compression="zstd")
                    writer.write_table(result)
                    total += len(result)
        finally:
            if writer is not None:
                writer.close()
        if total != len(pair):
            raise ValueError("Incomplete candidate coverage")
    print(part, total, flush=True)


def fit():
    dev = pl.read_parquet(RUN/"dev_features.parquet")
    names = [k for k in dev.columns if k not in ["feed_id","item_id","target","user_id","offset"]]
    X = dev.select(names).to_numpy(order="fortran")
    y, offset = dev["target"].to_numpy(), dev["offset"].to_numpy()
    key = np.where(dev["user_id"].to_numpy()>0,dev["user_id"].to_numpy(),-dev["feed_id"].to_numpy())
    folds = (key.astype(np.int64)*2654435761 % 10000019) % 4
    weights = (1.0 / dev.select(pl.col("target").sum().over("feed_id")).to_series().to_numpy()).astype(np.float32)
    output = np.zeros(len(dev),np.float32)
    for i in [0,1,2,3,None]:
        take = np.flatnonzero(folds != i) if i is not None else slice(None)
        pool = Pool(X[take],label=y[take],weight=weights[take],baseline=offset[take],feature_names=names,thread_count=1)
        model = CatBoostClassifier(iterations=180,depth=4,learning_rate=.075,l2_leaf_reg=15,
                                   verbose=False,thread_count=2,allow_writing_files=False,random_seed=19)
        model.fit(pool)
        if i is None:
            with atomic_output(RUN/"model.cbm") as path:
                model.save_model(str(path))
        else:
            test = folds == i
            output[test] = model.predict(X[test],prediction_type="RawFormulaVal",thread_count=1)+offset[test]
        print("fitted",i,flush=True)
    with atomic_output(RUN/"dev.parquet") as path:
        dev.select(KEYS).with_columns(pl.Series("score",output)).write_parquet(path)


def choice_features():
    with atomic_output(RUN/"dev_choice.parquet") as target:
        pl.read_parquet(RUN/"dev_features.parquet", columns=KEYS + CHOICE).write_parquet(target)
    for split in ("holdout", "test"):
        build(split, features_only=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", nargs="?", choices=["all", "scores", "choice"], default="all")
    stage = cli.parse_args().stage
    RUN.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if stage in ("all", "scores"):
            build("dev")
            fit()
            build("holdout")
            build("test")
        if stage in ("all", "choice"):
            choice_features()
