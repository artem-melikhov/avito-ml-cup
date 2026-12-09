"""Aggregate historical engagement for known prediction items and users from train only."""
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from avito_data import CompetitionData
from avito_features import _ragged

DIR = Path("runs/v5domain")


def make_index(arrays):
    values = np.unique(np.concatenate(arrays))
    values = values[values > 0]
    # Zero is the unknown address.
    lookup = np.zeros(values[-1] + 1, dtype=np.int32)
    lookup[values] = np.arange(1, len(values) + 1, dtype=np.int32)
    return values, lookup


def addresses(lookup, ids):
    return lookup[np.clip(ids, 0, len(lookup) - 1)] * ((ids > 0) & (ids < len(lookup)))


def build():
    DIR.mkdir(parents=True, exist_ok=True)
    sources = [Path(f".avito_cache/{split}_fullprior.parquet") for split in ("dev", "holdout", "test")]
    def ids(column):
        return [np.unique(pq.read_table(path, columns=[column])[column].to_numpy()) for path in sources]
    item_ids, item_lookup = make_index(ids("item_id"))
    user_ids, user_lookup = make_index(ids("user_id"))
    hist = np.zeros((len(item_ids) + 1, 11), dtype=np.int32)
    impressions = np.zeros((len(user_ids) + 1, 64), dtype=np.int32)
    positives = np.zeros_like(impressions)
    last_day = np.zeros(len(item_ids) + 1, dtype=np.int32)
    total = feeds = 0
    source = CompetitionData()
    columns = ["history__item_id", "history__event_type", "user_id", "timestamp", "category_id", "target"]
    start = time.monotonic()
    for idx, (_, batch) in enumerate(source.iter_shards("train", columns)):
        offsets, items = _ragged(batch["history__item_id"])
        event = _ragged(batch["history__event_type"])[1]
        hist_item = addresses(item_lookup, items)
        row = np.flatnonzero(hist_item)
        addresses_hist = hist_item[row]
        np.add.at(hist, (addresses_hist, np.clip(event[row], 0, 10)), 1)
        days = batch["timestamp"].to_numpy() // 86400
        np.maximum.at(last_day, addresses_hist, np.repeat(days, np.diff(offsets))[row])
        uid = addresses(user_lookup, batch["user_id"].to_numpy())
        cat_offsets, categories = _ragged(batch["category_id"])
        if categories.min() < 0 or categories.max() >= impressions.shape[1]:
            raise ValueError("Unexpected category code")
        uid = np.repeat(uid, np.diff(cat_offsets))
        valid = np.flatnonzero(uid)
        index = uid[valid], categories[valid]
        np.add.at(impressions, index, 1)
        np.add.at(positives, index, _ragged(batch["target"])[1][valid])
        total += len(items)
        feeds += len(batch)
        if (idx + 1) % 64 == 0:
            print(f"{idx+1} shards, {total:,} history entries, {time.monotonic()-start:.1f}s", flush=True)
    # All three prediction periods occur after the training dates.
    np.savez_compressed(DIR / "counts.npz", item_ids=item_ids, hist=hist, last_day=last_day,
                        user_ids=user_ids, impressions=impressions, positives=positives)
    print(f"Done, {feeds} feeds with {total} historical events", flush=True)


if __name__ == "__main__":
    build()
