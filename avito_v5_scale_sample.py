"""Select v5 training rows and compute strictly historical popularity features."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


FEEDS = 524288
SEED = 1551
NEGATIVES = 10
RUN = Path("runs/v5scale")


def keep_indices(target, offsets, rng):
    """Return ascending indices into the local, flattened batch of full feeds."""
    offsets = np.asarray(offsets) - offsets[0]
    labels = np.asarray(target)
    if offsets[-1] != len(labels):
        raise ValueError("Offsets and flattened targets differ in length")
    keep = labels > 0
    for start, stop in zip(offsets[:-1], offsets[1:]):
        local = keep[start:stop]
        negatives = np.flatnonzero(~local)
        if len(negatives) > NEGATIVES:
            local[rng.choice(negatives, NEGATIVES, replace=False)] = True
        else:
            local[:] = True
    return np.flatnonzero(keep)


def write_queries(path):
    from avito_data import CompetitionData
    from avito_rank import atomic_output, flat_list, select_shards, selected_tables

    data = CompetitionData()
    rng = np.random.default_rng(SEED + 1)
    plan = select_shards(data.shards("train"), "train", FEEDS, SEED)
    columns = ["target", "item_id", "timestamp"]
    feeds = candidates = retained = 0
    schema = pa.schema([("item_id", pa.int64()), ("timestamp", pa.int64())])
    with atomic_output(path) as temporary:
        with pq.ParquetWriter(temporary, schema, compression="zstd", use_dictionary=False) as writer:
            for table in selected_tables(data, plan, SEED, "train", columns):
                for batch in table.to_batches(max_chunksize=256):
                    offsets = batch["target"].offsets.to_numpy()
                    labels = flat_list(batch["target"])
                    index = keep_indices(labels, offsets, rng)
                    items = flat_list(batch["item_id"])[index]
                    times = np.repeat(batch["timestamp"].to_numpy(), np.diff(offsets))[index]
                    writer.write_table(pa.table([items, times], schema=schema))
                    feeds += len(batch)
                    candidates += len(labels)
                    retained += len(index)
        if feeds != FEEDS:
            raise ValueError(f"Expected {FEEDS} feeds, saw {feeds}")
    print(f"Query rows: {retained}/{candidates} candidates, {feeds} feeds", flush=True)


if __name__ == "__main__":
    from avito_full_prior import build

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    RUN.mkdir(exist_ok=True, parents=True)
    cache = RUN / "prior_queries.parquet"
    if not cache.exists():
        write_queries(cache)
    build(Path("competition.zip"), cache, RUN / "prior.npz", RUN / "prior_fit.json")
