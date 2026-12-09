"""Compute position-adjusted item priors and recency features from the full train."""

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
from numba import njit

from avito_data import CompetitionData
from avito_features import _ragged
from avito_final import write_json
from avito_rank import atomic_output


PATH = Path("runs/v6/item_priors.npz")
ITEM_VOCAB = Path("runs/v5domain/counts.npz")
N_POSITION = 8
N_SIZE = 5
N_CATEGORY = 64
RECENT_DAY = 20712


@njit
def position_bin(position):
    for i, bound in enumerate((2, 5, 10, 20, 40, 80, 160)):
        if position < bound:
            return i
    return N_POSITION - 1


@njit
def size_bin(size):
    for i, bound in enumerate((25, 60, 120, 200)):
        if size <= bound:
            return i
    return N_SIZE - 1


@njit
def update(offsets, items, positions, target, category, days, lookup, population,
           exposures, clicks, other):
    for i in range(len(days)):
        start, stop = offsets[i], offsets[i + 1]
        group = size_bin(stop - start)
        day = days[i]
        for j in range(start, stop):
            band = position_bin(positions[j])
            cat = category[j]
            positive = target[j]
            population[cat, group, band, 0] += 1
            population[cat, group, band, 1] += positive
            item = items[j]
            index = lookup[item] if 0 < item < len(lookup) else 0
            if index:
                exposures[index, band] += 1
                clicks[index, band] += positive
                other[index, 0] += positions[j]
                other[index, 1] = max(other[index, 1], day)
                if positive:
                    other[index, 2] = max(other[index, 2], day)
                if day >= RECENT_DAY:
                    other[index, 3] += 1
                    other[index, 4] += positive


def build(path=PATH):
    with np.load(ITEM_VOCAB) as source:
        ids = source["item_ids"]
    lookup = np.zeros(ids[-1] + 1, dtype=np.int32)
    lookup[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    exposures = np.zeros((len(ids) + 1, N_POSITION), dtype=np.int32)
    clicks = np.zeros_like(exposures)
    other = np.zeros((len(ids) + 1, 5), dtype=np.int64)
    population = np.zeros((N_CATEGORY, N_SIZE, N_POSITION, 2), dtype=np.int64)
    data = CompetitionData()
    columns = ["timestamp", "item_id", "pos", "target", "category_id"]
    newest = 0
    for i, (_, table) in enumerate(data.iter_shards("train", columns), 1):
        off, items = _ragged(table["item_id"])
        pos, target, cats = [_ragged(table[name])[1] for name in ("pos", "target", "category_id")]
        if not len(items):
            continue
        if cats.min() < 0 or cats.max() >= N_CATEGORY or pos.min() < 0:
            raise ValueError("Unexpected category or position")
        days = table["timestamp"].to_numpy() // 86400
        newest = max(newest, int(days.max()))
        update(off, items, pos, target, cats, days, lookup, population, exposures, clicks, other)
        if i % 64 == 0:
            print(f"Position priors: {i} shards", flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    with atomic_output(path) as tmp, tmp.open("wb") as sink:
        np.savez(sink, ids=ids, exposures=exposures, clicks=clicks, other=other,
                 population=population, newest=newest)
    write_json(path.with_suffix(".json"), {
        "training_shards": i, "train_candidates": int(population[..., 0].sum()),
        "items_with_exposure": int(np.any(exposures, axis=1).sum()),
        "latest_utc_day": newest, "recent_start_utc_day": RECENT_DAY,
    })


class PriorFeatures:
    names = [
        "posprior_log_adjusted", "posprior_top_share", "posprior_tail_share",
        "posprior_log_mean_position", "posprior_exposure_age", "posprior_engagement_age",
        "posprior_recent_share", "posprior_recent_lift", "posprior_top_tail",
        "posprior_residual", "posprior_residual_long",
    ]

    def __init__(self, path=PATH):
        with np.load(path) as archive:
            self.ids = archive["ids"]
            self.exposures = archive["exposures"]
            self.clicks = archive["clicks"]
            self.other = archive["other"]
            self.newest = int(archive["newest"])
            population = archive["population"].sum(axis=1)
        self.rates = ((population[:, :, 1] + .2) / (population[:, :, 0] + 20)).astype(np.float32)

    def features(self, meta, design, names):
        ids = meta["item_id"].to_numpy()
        index = np.searchsorted(self.ids, ids)
        safe = np.minimum(index, len(self.ids) - 1)
        addresses = np.where(self.ids[safe] == ids, index + 1, 0)
        count = self.exposures[addresses]
        clicks = self.clicks[addresses]
        top, tail = count[:, :3].sum(axis=1), count[:, 4:].sum(axis=1)
        total = count.sum(axis=1)
        observed = clicks.sum(axis=1)
        history = self.other[addresses]
        cat = design[:, names.index("category_0"):names.index("category_53") + 1].argmax(axis=1)
        expected = (count * self.rates[cat]).sum(axis=1)
        residual = np.log((observed + 2) / (expected + 2))
        top_rate = (clicks[:, :3].sum(axis=1) + .5) / (top + 20)
        tail_rate = (clicks[:, 4:].sum(axis=1) + .25) / (tail + 30)
        recent_show, recent_click = history[:, 3], history[:, 4]
        recent_lift = np.log((recent_click + 1) / (recent_show * (observed + 1) / (total + 20) + 1))
        age = np.clip(self.newest + 1 - history[:, 1:3], 0, 21)
        position = np.log1p(history[:, 0] / np.maximum(total, 1))
        size = np.log1p(meta.select(pl.len().over("feed_id")).to_series().to_numpy() / 75)
        return np.column_stack([
            (observed + 1) / (expected + 1) - 1, top / (total + 3), tail / (total + 3),
            position, age, recent_show / (total + 3), recent_lift,
            np.log(top_rate / tail_rate) * total / (total + 10), residual, residual * size,
        ]).astype(np.float32)


if __name__ == "__main__":
    pa.set_cpu_count(2)
    build()
