"""Train a ranking model on eight times the reference feed budget.

Relative ranks/context always use complete slates. For training we keep each
positive and up to ten uniform within-feed negatives. Item priors for the
retained candidates are queried at the day boundary preceding that feed.
"""
import argparse
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import validate_submission
from avito_features import build_features, feature_names, required_columns
from avito_full_prior import FullPrior
from avito_prior import FEATURE_NAMES
from avito_rank import atomic_output, flat_list, make_pool, select_shards, selected_tables

RUN = Path("runs/v5scale")
FEATURES = feature_names("context")
BUDGET, SEED = 524288, 1551


def prepare():
    data = CompetitionData()
    source = data.embeddings("train")
    cols = list(dict.fromkeys(["feed_id", "item_id", "timestamp", "target", *required_columns("context")]))
    index_cols = [name for name in cols if name.endswith("__embedding_idx")]
    plan = select_shards(data.shards("train"), "train", BUDGET, SEED)
    ids = selected_tables(data, plan, SEED, "train", index_cols)
    tables = selected_tables(data, plan, SEED, "train", cols)
    rng = np.random.default_rng(SEED + 1)
    row_count = feed_count = positives = 0
    started = time.monotonic()
    with atomic_output(RUN / "train.parquet") as temp:
        writer = None
        try:
            for first in range(0, len(plan), 16):
                n = min(16, len(plan) - first)
                lookup = compact_embeddings(source, islice(ids, n), max_bytes=1600 * 1024**2)
                from avito_v5_scale_sample import keep_indices
                for table in islice(tables, n):
                    for batch in table.to_batches(max_chunksize=256):
                        offsets = batch["item_id"].offsets.to_numpy()
                        offsets = offsets - offsets[0]
                        targets = flat_list(batch["target"])
                        selected = keep_indices(targets, offsets, rng)
                        matrix, names = build_features(batch, lookup, "context")
                        chosen = np.ascontiguousarray(matrix[selected].T)
                        group = np.repeat(np.arange(len(batch)), np.diff(offsets))[selected]
                        keys = {"feed_id": batch["feed_id"].to_numpy()[group],
                                "timestamp": batch["timestamp"].to_numpy()[group],
                                "item_id": flat_list(batch["item_id"])[selected], "target": targets[selected]}
                        keys.update(dict(zip(names, chosen)))
                        keys["category_id"] = keys["category_id"].astype(np.int16)
                        output = pa.table(keys)
                        if writer is None:
                            writer = pq.ParquetWriter(temp, output.schema, compression="zstd",
                                                      use_dictionary=["category_id"])
                        writer.write_table(output)
                        feed_count += len(batch)
                        row_count += len(output)
                        positives += int(targets[selected].sum())
                del lookup
                print(f"train features {feed_count}/{BUDGET} feeds, {row_count} rows, "
                      f"{int(time.monotonic()-started)}s", flush=True)
        finally:
            if writer is not None:
                writer.close()
    if feed_count != BUDGET:
        raise ValueError(f"Incomplete feed budget: {feed_count}")
    (RUN / "sample.json").write_text(json.dumps(dict(feeds=feed_count, rows=row_count,
                                       positives=positives, negatives=row_count-positives), indent=2))


def fit(*, include_xendcg=True):
    prior = FullPrior.load(RUN / "prior.npz")
    names = FEATURES + list(FEATURE_NAMES)
    data = pq.ParquetFile(RUN / "train.parquet")
    chunks = []
    for batch in data.iter_batches(batch_size=65536):
        out = pa.Table.from_batches([batch])
        features = prior.flat_features(batch)
        for i, name in enumerate(FEATURE_NAMES):
            out = out.append_column(name, pa.array(features[:, i]))
        chunks.append(out.select(names + ["feed_id", "target"]))
    del prior
    train = pa.concat_tables(chunks)
    del chunks
    dev = pq.read_table(".avito_cache/dev_fullprior.parquet", columns=names + ["feed_id", "target"])
    if include_xendcg:
        from avito_v5_scale_xendcg import fit as fit_xendcg
        # Independent estimators both use the identical table and temporal split.
        # Failure training one estimator need not interrupt the other.
        try:
            fit_xendcg(train, dev, names)
        except Exception:
            import traceback
            traceback.print_exc()
    pool = make_pool(train, names, labels=True)
    del train
    validation = make_pool(dev, names, labels=True)
    del dev
    model = CatBoostRanker(iterations=320, depth=7, learning_rate=0.13, l2_leaf_reg=7,
                           border_count=64, loss_function="QuerySoftMax", eval_metric="NDCG:type=Base",
                           random_seed=SEED, thread_count=4, task_type="CPU", allow_writing_files=False,
                           boosting_type="Plain", one_hot_max_size=64, max_ctr_complexity=1,
                           metric_period=15)
    model.fit(pool, eval_set=validation, early_stopping_rounds=48, verbose=15)
    with atomic_output(RUN / "model.cbm") as path:
        model.save_model(str(path))
    (RUN / "fit.json").write_text(json.dumps({"trees":model.tree_count_, "params":model.get_params(),
                                               "best":model.get_best_score()}, indent=2))


def predict():
    model = CatBoostRanker()
    model.load_model(str(RUN / "model.cbm"))
    for part in ["dev", "holdout", "test"]:
        keys = ["feed_id", "item_id"]
        data = pq.ParquetFile(f".avito_cache/{part}_fullprior.parquet")
        with atomic_output(RUN / f"{part}.parquet") as path:
            writer = None
            try:
                for batch in data.iter_batches(batch_size=65536, columns=keys+model.feature_names_):
                    table = pa.Table.from_batches([batch])
                    scores = model.predict(make_pool(table,model.feature_names_), thread_count=4)
                    output = table.select(keys).append_column("score", pa.array(scores.astype(np.float32)))
                    if writer is None:
                        writer = pq.ParquetWriter(path, output.schema, compression="zstd")
                    writer.write_table(output)
            finally:
                if writer:
                    writer.close()
        if part == "test":
            print(validate_submission(RUN / "test.parquet", "sample_submission.parquet"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare","fit","fit-catboost","predict"])
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    RUN.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        {"prepare":prepare,"fit":fit,"fit-catboost":lambda: fit(include_xendcg=False),"predict":predict}[args.mode]()
