"""Fit XENDCG to the same sampled sessions as the scaled CatBoost."""
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from avito_eval import validate_submission
from avito_rank import atomic_output

OUT = Path("runs/v5scale_xendcg")


def matrix(table, names):
    result = np.empty((len(table), len(names)), dtype=np.float32, order="F")
    for idx, key in enumerate(names):
        result[:, idx] = table[key].to_numpy()
    return result


def dataset(table, names, reference=None):
    ids = table["feed_id"].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)])
    return lgb.Dataset(matrix(table, names), label=table["target"].to_numpy(), group=sizes,
                       reference=reference, feature_name=names, categorical_feature=["category_id"])


def fit(train, dev, names):
    OUT.mkdir(exist_ok=True, parents=True)
    pool = dataset(train, names)
    val = dataset(dev, names, pool)
    params = dict(objective="rank_xendcg", metric="ndcg", eval_at=[300], learning_rate=0.10,
                  num_leaves=47, max_depth=8, min_data_in_leaf=350, verbosity=-1,
                  max_bin=63, seed=1551, num_threads=4, force_col_wise=True,
                  feature_fraction=0.92)
    model = lgb.train(params, pool, num_boost_round=160, valid_sets=[val], valid_names=["dev"],
                      callbacks=[lgb.log_evaluation(10), lgb.early_stopping(28)])
    with atomic_output(OUT / "model.txt") as path:
        model.save_model(str(path))
    (OUT / "fit.json").write_text(json.dumps(dict(trees=model.best_iteration,
                                               best=model.best_score, params=params),indent=2))
    del pool, val
    for part in ["dev","holdout","test"]:
        keys = ["feed_id","item_id"]
        reader = pq.ParquetFile(f".avito_cache/{part}_fullprior.parquet")
        with atomic_output(OUT / f"{part}.parquet") as path:
            writer = None
            try:
                for batch in reader.iter_batches(columns=keys+names,batch_size=65536):
                    table = pa.Table.from_batches([batch])
                    score = model.predict(matrix(table, names), num_threads=4)
                    output = table.select(keys).append_column("score", pa.array(score.astype(np.float32)))
                    if writer is None:
                        writer = pq.ParquetWriter(path, output.schema, compression="zstd")
                    writer.write_table(output)
            finally:
                if writer:
                    writer.close()
    print("XENDCG", validate_submission(OUT / "test.parquet", "sample_submission.parquet"),flush=True)
