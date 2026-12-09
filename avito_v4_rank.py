"""Train and score the matched v4 CatBoost on time-safe semantic transitions."""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_final import DEV_END, DEV_START, file_id, write_json, write_new
from avito_rank import make_pool


KEYS = ["feed_id", "item_id"]
GRAPH = ["transition_lift16", "transition_lift4", "transition_max_lift", "transition_support"]


def packed(table):
    for name in KEYS:
        if table[name].type != pa.int32() or table[name].null_count:
            raise ValueError(f"Invalid key {name}")
    result = table["feed_id"].to_numpy().view(np.uint32).astype(np.uint64)
    result <<= np.uint64(32)
    result |= table["item_id"].to_numpy().view(np.uint32)
    return result


def aligned_graph(reference, path, part=None):
    parquet = pq.ParquetFile(path)
    if part is not None:
        meta = parquet.schema_arrow.metadata or {}
        expected = {b"transition_model_sha256": file_id(path.parent / "transitions.npz")["sha256"].encode(),
                    b"codebook_sha256": file_id(path.parent / "codebook.npz")["sha256"].encode(),
                    b"transition_part": part.encode()}
        if any(meta.get(name) != value for name, value in expected.items()):
            raise ValueError(f"Wrong graph checkpoint or split for {path}")
    whole = parquet.read(columns=KEYS + GRAPH, use_threads=False)
    left, right = packed(reference), packed(whole)
    if len(left) != len(right) or not len(left):
        raise ValueError(f"Candidate count mismatch: {path}")
    columns = whole.select(GRAPH)
    for name in GRAPH:
        c = columns[name]
        if c.type != pa.float32() or c.null_count or not pc.all(pc.is_finite(c)).as_py():
            raise ValueError(f"Invalid feature {name} in {path}")
    if np.array_equal(left, right):
        ordered = np.sort(left)
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError(f"Duplicate candidate key in {path}")
        return columns
    a = np.argsort(left)
    b = np.argsort(right)
    ordered = left[a]
    if (not np.array_equal(ordered, right[b])) or np.any(ordered[1:] == ordered[:-1]):
        raise ValueError(f"Duplicate or unmatched candidate keys in {path}")
    take = np.empty_like(a)
    take[a] = b
    return columns.take(pa.array(take))


def append_columns(base, graph):
    if len(base) != len(graph):
        raise ValueError("Base/graph row count mismatch")
    for name in GRAPH:
        base = base.append_column(name, graph[name])
    return base


def labelled_pool(cache, run, part, base_names):
    base = pq.ParquetFile(cache / f"{part}_fullprior.parquet").read(
        columns=KEYS + base_names + ["target", "timestamp"], use_threads=False)
    graph = aligned_graph(base.select(KEYS), run / f"{part}_features.parquet", part)
    ts = base["timestamp"].to_numpy()
    if part == "dev" and (ts.min() < DEV_START or ts.max() >= DEV_END):
        raise ValueError("Unexpected dates in development data")
    if part == "train65536" and ts.max() >= DEV_START:
        raise ValueError("Training overlaps validation")
    labels = base["target"].to_numpy()
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("Binary targets required")
    ff = base["feed_id"].to_numpy()
    count = int(1 + np.count_nonzero(ff[1:] != ff[:-1]))
    if count != len(np.unique(ff)) or (part == "train65536" and count != 65536):
        raise ValueError(f"Incorrect group split: {part}")
    table = append_columns(base.select(base_names + ["feed_id", "target"]), graph)
    print(f"{part}: verified {len(table):,} candidate keys in {count:,} complete feeds", flush=True)
    return make_pool(table, base_names + GRAPH, labels=True), len(table), count


def train(cache, run):
    started = time.monotonic()
    ref_path = Path("runs/fullprior/model.cbm")
    config_path = Path("runs/fullprior/metrics.json")
    ref = CatBoostRanker().load_model(str(ref_path))
    config = json.loads(config_path.read_text())
    if config["features"] != ref.feature_names_ or "category_id" != ref.feature_names_[ref.get_cat_feature_indices()[0]]:
        raise ValueError("V2 configuration disagrees with the fitted tree")
    inputs = {"reference": ref_path, "config": config_path}
    for part in ["train65536", "dev"]:
        inputs[part + "_graph"] = run / f"{part}_features.parquet"
        inputs[part + "_base"] = cache / f"{part}_fullprior.parquet"
    contract = {name: file_id(path)["sha256"] for name, path in inputs.items()}
    path = run / "model.cbm"
    if path.exists():
        model = CatBoostRanker().load_model(str(path))
        if (model.feature_names_ != ref.feature_names_ + GRAPH or
                any(model.get_metadata().get(k) != v for k, v in contract.items())):
            raise ValueError("Different inputs were used for the existing v4 model")
        return
    train_pool, nr, nf = labelled_pool(cache, run, "train65536", ref.feature_names_)
    gc.collect()
    dev_pool, dr, df = labelled_pool(cache, run, "dev", ref.feature_names_)
    gc.collect()
    model = CatBoostRanker(**config["parameters"], metadata=contract)
    model.fit(train_pool, eval_set=dev_pool, early_stopping_rounds=32, use_best_model=True, verbose=25)
    write_new(path, lambda tmp: model.save_model(str(tmp)))
    stats = {"features": model.feature_names_, "train_feeds": nf, "train_rows": nr,
             "dev_feeds": df, "dev_rows": dr, "trees": model.tree_count_,
             "parameters": config["parameters"], "early_stopping_rounds": 32,
             "seconds": round(time.monotonic() - started, 2), "inputs": contract,
             "model": file_id(path)}
    write_json(run / "rank_training.json", stats)


def predict(cache, run, part, output=None):
    path = run / "model.cbm"
    model = CatBoostRanker().load_model(str(path))
    names = model.feature_names_
    if names[-len(GRAPH):] != GRAPH:
        raise ValueError("Unexpected tree features")
    base_names = names[:-len(GRAPH)]
    base_path = cache / f"{part}_fullprior.parquet"
    graph_path = run / f"{part}_features.parquet"
    parquet = pq.ParquetFile(base_path)
    target = output or run / f"{part}_tree.parquet"
    meta = {b"v4_model_sha256": file_id(path)["sha256"].encode(), b"v4_part": part.encode(),
            b"v4_features_sha256": file_id(graph_path)["sha256"].encode(),
            b"v4_base_sha256": file_id(base_path)["sha256"].encode()}
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())], metadata=meta)
    if target.exists():
        old = pq.ParquetFile(target)
        if not old.schema_arrow.equals(schema, check_metadata=True) or old.metadata.num_rows != parquet.metadata.num_rows:
            raise ValueError("Existing v4 predictions have different provenance/schema")
        return
    graph = aligned_graph(parquet.read(columns=KEYS, use_threads=False), graph_path, part)
    def write(temp):
        offset = 0
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for batch in parquet.iter_batches(columns=KEYS + base_names, batch_size=65536, use_threads=False):
                table = pa.Table.from_batches([batch])
                enriched = append_columns(table.select(base_names), graph.slice(offset, len(table)))
                values = model.predict(make_pool(enriched, names), thread_count=6).astype(np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite v4 scores")
                writer.write_table(pa.Table.from_arrays([table["feed_id"], table["item_id"], pa.array(values)], schema=schema))
                offset += len(table)
        if offset != len(graph):
            raise ValueError("Incomplete v4 scores")
    write_new(target, write)
    print(f"Scored {part}: {len(graph):,} candidates", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["train", "predict"])
    cli.add_argument("--run", type=Path, default=Path("runs/semantic_transitions"))
    cli.add_argument("--cache", type=Path, default=Path(".avito_cache"))
    cli.add_argument("--part", choices=["dev", "holdout", "test"], default="dev")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "train":
            train(args.cache, args.run)
        else:
            predict(args.cache, args.run, args.part, args.output)


if __name__ == "__main__":
    main()
