"""Train an independent large ranker with more weight on long training feeds."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from avito_eval import validate_submission
from avito_final import file_id, write_json
from avito_full_prior import FullPrior
from avito_prior import FEATURE_NAMES
from avito_rank import atomic_output
from avito_v5_scale import FEATURES, RUN as SOURCE
from avito_v5_scale_xendcg import matrix


RUN = Path("runs/v6ranker")
NAMES = FEATURES + list(FEATURE_NAMES)
KEYS = ["feed_id", "item_id"]
PARAMETERS = {
    "objective": "lambdarank", "metric": "ndcg", "eval_at": [300],
    "lambdarank_truncation_level": 10, "lambdarank_norm": True,
    "learning_rate": .10, "num_leaves": 47, "max_depth": 8, "min_data_in_leaf": 450,
    "lambda_l2": 4., "verbosity": -1, "max_bin": 63, "seed": 613, "num_threads": 4,
    "force_col_wise": True, "feature_fraction": .90,
}


def groups(ids):
    return np.diff(np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)])


def training():
    stream = pq.ParquetFile(SOURCE / "train.parquet")
    prior = FullPrior.load(SOURCE / "prior.npz")
    rows = stream.metadata.num_rows
    x = np.empty((rows, len(NAMES)), dtype=np.float32, order="F")
    y = np.empty(rows, dtype=np.int8)
    id_values = np.empty(rows, dtype=np.int32)
    start = 0
    for batch in stream.iter_batches(batch_size=65536, use_threads=False):
        stop = start + len(batch)
        lookup = {name: batch.column(i) for i, name in enumerate(batch.schema.names)}
        for i, name in enumerate(FEATURES):
            x[start:stop, i] = lookup[name].to_numpy()
        x[start:stop, len(FEATURES):] = prior.flat_features(batch)
        y[start:stop] = lookup["target"].to_numpy()
        id_values[start:stop] = lookup["feed_id"].to_numpy()
        start = stop
    if start != rows or x.shape[1] != len(NAMES):
        raise ValueError("Incomplete training matrix")
    # The cached feed_size is the pre-sampling size, not the number of retained candidates.
    weights = np.sqrt(np.maximum(x[:, NAMES.index("feed_size")], 25) / 80).clip(.6, 2)
    return lgb.Dataset(x, label=y, group=groups(id_values), weight=weights, feature_name=NAMES,
                       categorical_feature=["category_id"])


def train():
    data = training()
    print(f"Training on {data.data.shape[0]:,} rows", flush=True)
    model = lgb.train(PARAMETERS, data, num_boost_round=160)
    with atomic_output(RUN / "model.txt") as path:
        model.save_model(str(path))
    write_json(RUN / "fit.json", {"model": file_id(RUN / "model.txt"), "trees": model.num_trees(),
                                 "parameters": PARAMETERS})


def score(period):
    model = lgb.Booster(model_file=str(RUN / "model.txt"))
    src = pq.ParquetFile(f".avito_cache/{period}_fullprior.parquet")
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())])
    with atomic_output(RUN / f"{period}.parquet") as path:
        with pq.ParquetWriter(path, schema, compression="zstd") as sink:
            for batch in src.iter_batches(batch_size=65536, columns=KEYS + NAMES, use_threads=False):
                table = pa.Table.from_batches([batch])
                values = model.predict(matrix(table, NAMES), num_threads=4).astype(np.float32)
                sink.write_table(table.select(KEYS).append_column("score", pa.array(values)).cast(schema))
    if period == "test":
        validate_submission(RUN / "test.parquet", "sample_submission.parquet")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "dev", "holdout", "test"])
    args = cli.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.command == "train":
            train()
        else:
            score(args.command)


if __name__ == "__main__":
    main()
