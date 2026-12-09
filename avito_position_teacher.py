"""Distill original train display ranks into position-free scores for third submission."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoost, CatBoostRegressor, Pool

from avito_data import CompetitionData
from avito_final import write_new
from avito_position import training_positions
from avito_rank import make_pool


def rank_targets(feeds, positions):
    starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    if len(starts) != len(np.unique(feeds)):
        raise ValueError("Training cache splits a feed into noncontiguous blocks")
    targets = np.zeros(len(positions), dtype=np.float32)
    weights = np.zeros_like(targets)
    for start, stop in zip(starts, np.r_[starts[1:], len(feeds)]):
        levels, ids = np.unique(positions[start:stop], return_inverse=True)
        if len(levels) > 1:
            targets[start:stop] = 1 - ids.astype(np.float32) / (len(levels) - 1)
            weights[start:stop] = 1.0 / (stop - start)
    return targets, weights


def train(out, cache, threads):
    ref = CatBoost().load_model("runs/fullprior/model.cbm")
    names = ref.feature_names_
    if set(names).intersection({"pos", "target", "feed_id", "item_id", "train_display_position"}):
        raise ValueError("Forbidden ranking or identity field in feature list")
    path = cache / "train65536_fullprior.parquet"
    keys = pq.read_table(path, columns=["feed_id", "item_id"])
    feeds = keys["feed_id"].to_numpy()
    if len(np.unique(feeds)) != 65536:
        raise ValueError("Unexpected training sample")
    pos = training_positions(keys, CompetitionData("competition.zip", cache), 65536, 666).to_numpy()
    y, w = rank_targets(feeds, pos)
    print(f"Raw source and cache match for all {len(feeds):,} rows of 65,536 feeds", flush=True)
    del keys, feeds, pos
    t = pq.read_table(path, columns=names, use_threads=False)
    if not np.all(w > 0):
        keep = w > 0
        t, w, y = t.filter(pa.array(keep)), w[keep], y[keep]
    frame = t.to_pandas(split_blocks=True)
    pool = Pool(frame, label=y, weight=w, cat_features=ref.get_cat_feature_indices(), thread_count=threads)
    del t, frame, y, w, ref
    gc.collect()
    pool.quantize(border_count=64, random_seed=438)
    model = CatBoostRegressor(loss_function="RMSE", iterations=300, depth=7, learning_rate=0.11,
                              one_hot_max_size=64, random_seed=438, thread_count=threads,
                              task_type="CPU", allow_writing_files=False, verbose=50)
    model.fit(pool)
    write_new(out, lambda p: model.save_model(str(p)))


def score(model, digest, source, dest, threads):
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())],
                       metadata={b"position_teacher_sha256": digest.encode()})
    cache = pq.ParquetFile(source)
    def write(path):
        rows = 0
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for batch in cache.iter_batches(columns=["feed_id", "item_id", *model.feature_names_],
                                            batch_size=131072, use_threads=False):
                t = pa.Table.from_batches([batch])
                scores = np.asarray(model.predict(make_pool(t, model.feature_names_), thread_count=threads),
                                    dtype=np.float32)
                if not np.isfinite(scores).all() or t["feed_id"].null_count or t["item_id"].null_count:
                    raise ValueError("Non-finite predictions or missing keys")
                writer.write_table(pa.Table.from_arrays([t["feed_id"], t["item_id"], pa.array(scores)], schema=schema))
                rows += len(t)
        if rows == 0 or rows != cache.metadata.num_rows:
            raise ValueError("Invalid scoring row count")
        print(f"{dest.name}: {rows:,} predictions", flush=True)
    write_new(dest, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/position_teacher"))
    parser.add_argument("--cache", type=Path, default=Path(".avito_cache"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.cbm"
    if not args.score_only:
        if path.exists():
            raise FileExistsError(path)
        train(path, args.cache, args.threads)
    model = CatBoostRegressor().load_model(str(path))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for split in ("dev", "holdout", "test"):
        dest = args.output / f"{split}.parquet"
        if dest.exists():
            meta = pq.read_schema(dest).metadata or {}
            if meta.get(b"position_teacher_sha256") != digest.encode():
                raise ValueError(f"Existing scores from different model in {dest}")
            continue
        score(model, digest, args.cache / f"{split}_fullprior.parquet", dest, args.threads)
    print(json.dumps({"model": str(path), "sha256": digest}), flush=True)


if __name__ == "__main__":
    main()
