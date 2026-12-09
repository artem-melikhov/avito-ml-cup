"""Prior-day exposure and response features from sampled training feeds."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from avito_data import CompetitionData


FEATURE_NAMES = [
    "prior_item_log_shows", "prior_item_rate",
    "prior_category_log_shows", "prior_category_rate",
]
# Pack the nonnegative int32 object ID and the local day into one sortable key.
DAY_RADIX = 1 << 16
POSITION_EDGES = [0, 5, 10, 30, 100, 301]
TRAIN_COLUMNS = ["timestamp", "item_id", "category_id", "target", "pos"]


def _days(table):
    return (np.asarray(table["timestamp"], dtype=np.int64) + 3 * 3600) // 86400


def _epoch_day(iso_date):
    return (date.fromisoformat(iso_date) - date(1970, 1, 1)).days


def _flat(table, column):
    return pc.list_flatten(table[column]).to_numpy(zero_copy_only=False)


def _daily_counts(keys, labels):
    if not len(keys):
        return np.empty((0, 3), dtype=np.int64)
    order = np.argsort(keys)
    ordered = keys[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    return np.column_stack((ordered[starts], np.diff(np.r_[starts, len(keys)]),
                            np.add.reduceat(labels[order], starts, dtype=np.int64)))


@dataclass
class _Counts:
    keys: np.ndarray
    shows: np.ndarray
    positives: np.ndarray

    @classmethod
    def merge(cls, shards):
        # Shard statistics have already collapsed repeated (object, day) pairs.
        daily = np.concatenate(shards)
        if not len(daily):
            return cls(*(np.empty(0, dtype=np.int64) for _ in range(3)))
        daily = daily[np.argsort(daily[:, 0])]
        keys = daily[:, 0]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        keys = keys[starts].copy()
        objects = keys // DAY_RADIX
        object_starts = np.r_[0, np.flatnonzero(objects[1:] != objects[:-1]) + 1]
        group_lengths = np.diff(np.r_[object_starts, len(keys)])

        def running(column):
            total = np.add.reduceat(daily[:, column], starts).cumsum(dtype=np.int64)
            before = np.r_[0, total[object_starts[1:] - 1]]
            return total - np.repeat(before, group_lengths)

        return cls(keys, running(1), running(2))

    def before(self, ids, days):
        """Strictly earlier local days; no same-day labels or future labels."""
        if not self.keys.size:
            return np.zeros(ids.size, dtype=np.int64), np.zeros(ids.size, dtype=np.int64)
        query = ids.astype(np.int64) * DAY_RADIX + days
        indices = np.searchsorted(self.keys, query, side="left") - 1
        safe = indices.clip(min=0)
        known = (indices >= 0) & ((self.keys[safe] // DAY_RADIX) == ids)
        return np.where(known, self.shows[safe], 0), np.where(known, self.positives[safe], 0)


class TemporalPrior:
    feature_names = FEATURE_NAMES

    def __init__(self, item, category, population):
        self.item, self.category, self.population = item, category, population

    def features(self, table, split):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unexpected split {split}")
        sizes = pc.list_value_length(table["item_id"]).to_numpy(zero_copy_only=False)
        days = np.repeat(_days(table), sizes)
        return self._score(_flat(table, "item_id"), _flat(table, "category_id"), days)

    def flat_features(self, table):
        """Apply the same strictly prior-day statistics to exploded candidate rows."""
        return self._score(np.asarray(table["item_id"]), np.asarray(table["category_id"]),
                           _days(table))

    def _score(self, items, categories, days):
        item_count, item_pos = self.item.before(items, days)
        cat_count, cat_pos = self.category.before(categories, days)
        show, pos = self.population.before(np.zeros_like(days), days)
        base_rate = np.divide(pos, show, out=np.zeros_like(pos, dtype=float), where=show > 0)
        cat_rate = (cat_pos + 100 * base_rate) / (cat_count + 100)
        item_rate = (item_pos + 20 * cat_rate) / (item_count + 20)
        return np.column_stack((np.log1p(item_count), item_rate,
                                np.log1p(cat_count), cat_rate)).astype(np.float32)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        values = {f"{name}_{field}": getattr(getattr(self, name), field)
                  for name in ("item", "category", "population")
                  for field in ("keys", "shows", "positives")}
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as out:
            try:
                np.savez(out, **values)
                out.close()
                os.replace(out.name, path)
            finally:
                Path(out.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(*(_Counts(*(values[f"{name}_{field}"]
                                   for field in ("keys", "shows", "positives")))
                         for name in ("item", "category", "population")))


def build_prior(archive="competition.zip", *, shard_count=8, seed=42, profile=None):
    """Fit on training labels from a reproducible sample of complete train shards."""
    data = archive if isinstance(archive, CompetitionData) else CompetitionData(archive)
    names = data.shards("train")
    if not 1 <= shard_count <= len(names):
        raise ValueError("shard_count must be between 1 and the number of train shards")
    selected = sorted(np.random.default_rng(seed).choice(len(names), shard_count, replace=False).tolist())
    by_item, by_category, by_population = [], [], []
    position_shows = np.zeros(len(POSITION_EDGES) - 1, dtype=np.int64)
    position_pos = np.zeros_like(position_shows)
    total_feeds = 0
    columns = TRAIN_COLUMNS if profile is not None else TRAIN_COLUMNS[:-1]
    for i in selected:
        table = data.read_shard(names[i], columns=columns)
        total_feeds += len(table)
        size = pc.list_value_length(table["item_id"]).to_numpy(zero_copy_only=False)
        days = np.repeat(_days(table), size)
        labels = _flat(table, "target")
        for name, collection in (("item_id", by_item), ("category_id", by_category)):
            ids = _flat(table, name)
            known = ids > 0
            keys = ids[known].astype(np.int64) * DAY_RADIX + days[known]
            collection.append(_daily_counts(keys, labels[known]))
        by_population.append(_daily_counts(days, labels))
        if profile is not None:
            positions = _flat(table, "pos")
            position_shows += np.histogram(positions, POSITION_EDGES)[0]
            position_pos += np.histogram(positions[labels > 0], POSITION_EDGES)[0]
    prior = TemporalPrior(*(_Counts.merge(parts) for parts in (by_item, by_category, by_population)))
    if profile is not None:
        profile.update({
            "seed": seed, "train_shard_indices": selected, "train_feeds": total_feeds,
            "train_candidates": int(position_shows.sum()), "train_positive": int(position_pos.sum()),
            "known_unique_items": int(np.count_nonzero(np.diff(prior.item.keys // DAY_RADIX, prepend=-1))),
            "position_bias": [
                {"min_pos": lo, "max_pos": hi - 1, "shows": int(shows), "positives": int(pos),
                 "positive_rate": pos / shows if shows else None}
                for lo, hi, shows, pos in zip(POSITION_EDGES[:-1], POSITION_EDGES[1:],
                                              position_shows, position_pos)
            ],
            "days_msk": [str(np.datetime64("1970-01-01") + np.timedelta64(int(day), "D"))
                         for day in prior.population.keys],
        })
    return prior


def profile_validation(data, prior):
    """ID coverage, repeated history and a standalone diagnostic on pre-holdout feeds."""
    from avito_eval import per_feed_ndcg

    cutoff = _epoch_day("2026-09-24")
    totals = dict(feeds=0, candidates=0, prior_item_seen=0, prior_category_seen=0,
                  repeated_in_history=0, history_nonempty_feeds=0, history_repeated_feeds=0)
    ndcg_sums = np.zeros(2)
    columns = ["feed_id", "timestamp", "item_id", "category_id", "history__item_id", "target"]
    for _, table in data.iter_shards("val", columns):
        table = table.filter(_days(table) < cutoff)
        if not len(table):
            continue
        features = prior.features(table, "val")
        totals["feeds"] += len(table)
        totals["candidates"] += len(features)
        totals["prior_item_seen"] += int(np.count_nonzero(features[:, 0]))
        totals["prior_category_seen"] += int(np.count_nonzero(features[:, 2]))
        sizes = pc.list_value_length(table["item_id"]).to_numpy(zero_copy_only=False)
        feeds = np.repeat(np.asarray(table["feed_id"]), sizes)
        target = _flat(table, "target")
        for i, j in enumerate((1, 3)):
            ndcg_sums[i] += per_feed_ndcg(feeds, target, features[:, j])["ndcg"].sum()
        for items, history in zip(table["item_id"].to_pylist(), table["history__item_id"].to_pylist()):
            known = {x for x in history if x > 0}
            n_repeat = sum(x in known for x in items)
            totals["history_nonempty_feeds"] += int(bool(known))
            totals["repeated_in_history"] += n_repeat
            totals["history_repeated_feeds"] += int(n_repeat > 0)
    totals["item_coverage"] = totals["prior_item_seen"] / totals["candidates"]
    totals["category_coverage"] = totals["prior_category_seen"] / totals["candidates"]
    totals["standalone_smoothed_item_rate_ndcg"] = ndcg_sums[0] / totals["feeds"]
    totals["standalone_smoothed_category_rate_ndcg"] = ndcg_sums[1] / totals["feeds"]
    return totals


def augment_cache(prior_path, source_path, output_path, *, load_prior=TemporalPrior.load,
                  replace_prior=False):
    """Append temporal features preserving the source rows, schema, and ordering."""
    source_path, output_path = Path(source_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    source = pq.ParquetFile(source_path)
    existing = set(FEATURE_NAMES).intersection(source.schema_arrow.names)
    if existing and (not replace_prior or existing != set(FEATURE_NAMES)):
        raise ValueError("Input already contains temporal prior columns")
    cache = load_prior(prior_path)
    names = [name for name in source.schema_arrow.names if name not in existing]
    schema = pa.schema([source.schema_arrow.field(name) for name in names],
                       metadata=source.schema_arrow.metadata)
    for name in FEATURE_NAMES:
        schema = schema.append(pa.field(name, pa.float32()))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, prefix=output_path.name + ".",
                            suffix=".partial", delete=False) as temp:
        temp.close()
        try:
            with pq.ParquetWriter(temp.name, schema, compression="zstd") as writer:
                for batch in source.iter_batches(batch_size=32768, columns=names):
                    features = cache.flat_features(batch)
                    columns = list(batch.columns)
                    columns.extend(pa.array(features[:, i]) for i in range(len(FEATURE_NAMES)))
                    writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
            if pq.ParquetFile(temp.name).metadata.num_rows != source.metadata.num_rows:
                raise ValueError("Augmented cache row count differs from the source")
            # A retry or concurrent writer must never replace an existing cache.
            os.link(temp.name, output_path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["augment"]:
        parser = argparse.ArgumentParser(description=augment_cache.__doc__)
        parser.add_argument("--prior", type=Path, default=Path("runs/prior.npz"))
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        options = parser.parse_args(sys.argv[2:])
        augment_cache(options.prior, options.input, options.output)
        print(options.output)
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="competition.zip")
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/prior.npz"))
    parser.add_argument("--profile", type=Path, default=Path("runs/prior_profile.json"))
    args = parser.parse_args()
    source = CompetitionData(args.archive)
    summary = {}
    prior = build_prior(source, shard_count=args.shards, seed=args.seed, profile=summary)
    prior.save(args.out)
    summary["dev_pre_2026_09_24_msk"] = profile_validation(source, prior)
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    args.profile.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
