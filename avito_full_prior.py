"""Full-train temporal priors for a known set of candidate IDs and prediction days."""

import argparse
import json
import os
from pathlib import Path
import resource
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from avito_data import CompetitionData
from avito_prior import (DAY_RADIX, FEATURE_NAMES, TemporalPrior, _Counts, _days, _epoch_day,
                         _flat, augment_cache)

# A single snapshot serves all val/test feeds. Rare boundary train records
# extend through September 20 MSK. No label from a val/test feed enters the fit.
AFTER_TRAIN = _epoch_day("2026-09-21")


def _query_keys(archive, train_cache):
    blocks = []
    if train_cache is not None:
        for batch in pq.ParquetFile(train_cache).iter_batches(
                batch_size=65536, columns=["item_id", "timestamp"]):
            ids = np.asarray(batch["item_id"], dtype=np.int64)
            days = _days(batch)
            if np.max(days) >= AFTER_TRAIN:
                raise ValueError("Training candidate cache contains a post-train date")
            valid = ids > 0
            blocks.append(np.unique(ids[valid] * DAY_RADIX + days[valid]))
    source = CompetitionData(archive)
    splits = ("test",) if train_cache is None else ("val", "test")
    for split in splits:
        for _, table in source.iter_shards(split, ["item_id"]):
            ids = _flat(table, "item_id")
            blocks.append(np.unique(ids[ids > 0]).astype(np.int64) * DAY_RADIX + AFTER_TRAIN)
    return np.unique(np.concatenate(blocks))


class _RequestedCounts:
    def __init__(self, keys, shows, positives):
        self.keys, self.shows, self.positives = keys, shows, positives

    def before(self, ids, days):
        # Input contains only sample-train keys and the complete val/test key set.
        # Refuse unsampled training keys rather than return another day's count.
        query = ids.astype(np.int64) * DAY_RADIX + np.minimum(days, AFTER_TRAIN)
        positions = np.searchsorted(self.keys, query)
        pos = np.minimum(positions, len(self.keys) - 1)
        found = self.keys[pos] == query
        if np.any((ids > 0) & ~found):
            raise ValueError("Missing item/day in targeted full prior; rebuild for this training sample")
        return np.where(found, self.shows[pos], 0), np.where(found, self.positives[pos], 0)


class FullPrior(TemporalPrior):
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if "test_id_deltas" in data:
                keys = np.cumsum(data["test_id_deltas"], dtype=np.int64) * DAY_RADIX + AFTER_TRAIN
            else:
                keys = data["item_keys"]
            item = _RequestedCounts(keys, data["item_shows"], data["item_positives"])
            other = [_Counts(*(data[name + "_" + f] for f in ("keys", "shows", "positives")))
                     for name in ("category", "population")]
        return cls(item, *other)

    def save_test(self, path):
        """Compress one post-training count per known test ID."""
        keys = self.item.keys
        if not np.all(keys % DAY_RADIX == AFTER_TRAIN):
            raise ValueError("Can only export a compact state with one post-train key per ID")
        ids = (keys // DAY_RADIX).astype(np.int32)
        payload = {"test_id_deltas": np.diff(ids, prepend=np.int32(0)),
                   "item_shows": self.item.shows, "item_positives": self.item.positives}
        for name in ("category", "population"):
            for field in ("keys", "shows", "positives"):
                payload[f"{name}_{field}"] = getattr(getattr(self, name), field)
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as out:
            try:
                np.savez_compressed(out, **payload)
                out.close()
                os.link(out.name, path)
            finally:
                Path(out.name).unlink(missing_ok=True)


def _query_index(keys):
    item_ids = keys // DAY_RADIX
    starts = np.r_[0, np.flatnonzero(item_ids[1:] != item_ids[:-1]) + 1]
    # Indexing a dense int32 array (425 MiB on this archive) is much faster
    # than searching millions of keys for all 245+ million candidate events.
    first = np.full(int(item_ids[-1]) + 1, -1, dtype=np.int32)
    first[item_ids[starts]] = starts.astype(np.int32)
    if len(keys) >= np.iinfo(np.int32).max:
        raise ValueError("Too many query keys for the compact address table")
    return first, starts


def _accumulate_items(keys_with_sentinel, first, shows, positives, ids, days, labels):
    valid = (ids > 0) & (ids < len(first))
    ids, days, labels = ids[valid], days[valid], labels[valid]
    cursors = first[ids]
    known = cursors >= 0
    ids, days, labels, cursors = ids[known], days[known], labels[known], cursors[known]
    event_keys = ids.astype(np.int64) * DAY_RADIX + days

    # Each event contributes to the nearest strictly later requested day of
    # this item. One final segmented prefix sum spreads it to later requests.
    active = np.flatnonzero(keys_with_sentinel[cursors] <= event_keys)
    while active.size:
        cursors[active] += 1
        active = active[keys_with_sentinel[cursors[active]] <= event_keys[active]]
    same_item = (keys_with_sentinel[cursors] // DAY_RADIX) == ids
    dest = cursors[same_item]
    np.add.at(shows, dest, np.uint32(1))
    np.add.at(positives, dest[labels[same_item] > 0], np.uint32(1))


def _prefix(array, starts):
    prefix = array.cumsum(dtype=np.int64)
    before = np.r_[0, prefix[starts[1:] - 1]]
    prefix -= np.repeat(before, np.diff(np.r_[starts, len(array)]))
    if prefix.max() >= 2**32:
        raise OverflowError("Per-object count exceeds uint32")
    return prefix.astype(np.uint32)


def _small_counts(shows, positives, first_day):
    categories, days = np.nonzero(shows)
    stats = np.column_stack((categories * DAY_RADIX + days + first_day,
                             shows[categories, days], positives[categories, days]))
    return _Counts.merge([stats])


def build(archive, train_cache, output, report):
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    keys = _query_keys(archive, train_cache)
    first, starts = _query_index(keys)
    sentinel = np.r_[keys, np.iinfo(np.int64).max]
    shows = np.zeros(len(keys), dtype=np.uint32)
    positives = np.zeros_like(shows)
    first_day = _epoch_day("2026-09-05")
    day_count = AFTER_TRAIN - first_day
    category_shows = np.zeros((54, day_count), dtype=np.int64)
    category_positives = np.zeros_like(category_shows)
    train_feeds = 0
    source = CompetitionData(archive)
    names = source.shards("train")
    for i, name in enumerate(names):
        # Releasing each short-lived mapping bounds resident archive pages.
        if i % 4 == 0:
            source = CompetitionData(archive)
        table = source.read_shard(name, ["timestamp", "item_id", "category_id", "target"])
        sizes = pc.list_value_length(table["item_id"]).to_numpy(zero_copy_only=False)
        days = np.repeat(_days(table), sizes)
        if days.min() < first_day or days.max() >= AFTER_TRAIN:
            raise ValueError("Unexpected day in the training archive")
        ids, labels, cats = (_flat(table, c) for c in ("item_id", "target", "category_id"))
        _accumulate_items(sentinel, first, shows, positives, ids, days, labels)
        cat_day = cats.astype(np.int64) * day_count + days - first_day
        category_shows += np.bincount(cat_day, minlength=category_shows.size).reshape(category_shows.shape)
        category_positives += np.bincount(cat_day[labels > 0], minlength=category_shows.size).reshape(category_shows.shape)
        train_feeds += len(table)
        if (i + 1) % 64 == 0:
            print(f"{i+1}/{len(names)} train shards, {time.monotonic()-started:.1f}s", flush=True)
    del first, sentinel, source, table, ids, labels, days, cats, cat_day
    population = _small_counts(category_shows.sum(axis=0, keepdims=True),
                               category_positives.sum(axis=0, keepdims=True), first_day)
    # Unknown category receives the population prior, including its contributions.
    category_shows[0] = 0
    category_positives[0] = 0
    category = _small_counts(category_shows, category_positives, first_day)
    obj = FullPrior(_RequestedCounts(keys, _prefix(shows, starts), _prefix(positives, starts)),
                    category, population)
    if train_cache is None:
        obj.save_test(output)
    else:
        obj.save(output)
    summary = dict(train_feeds=train_feeds, train_candidates=int(population.shows[-1]),
                   train_positives=int(population.positives[-1]), distinct_query_items=len(starts),
                   test_only=train_cache is None, size_bytes=output.stat().st_size,
                   query_keys=len(keys), seconds=round(time.monotonic()-started, 2),
                   peak_rss_mib_mac=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def compare(dev_cache, sampled_path, full_path, report):
    """Measure coverage and prior-only ranking on complete development feeds."""
    from avito_eval import per_feed_ndcg

    schema = ["feed_id", "item_id", "category_id", "timestamp", "target"]
    all_rows = pq.read_table(dev_cache, columns=schema)
    if _days(all_rows).max() >= _epoch_day("2026-09-24"):
        raise ValueError("Only pre-holdout development cache can be scored")
    results = {}
    for name, prior_path, loader in (("sampled", sampled_path, TemporalPrior.load),
                                     ("full", full_path, FullPrior.load)):
        prior = loader(prior_path)
        scores = np.concatenate([prior.flat_features(batch)
                                for batch in all_rows.to_batches(max_chunksize=32768)])
        feeds, target = np.asarray(all_rows["feed_id"]), np.asarray(all_rows["target"])
        item = per_feed_ndcg(feeds, target, scores[:, 1])
        category = per_feed_ndcg(feeds, target, scores[:, 3])
        results[name] = {
            "feeds": len(item), "candidates": len(scores),
            "item_seen": int(np.count_nonzero(scores[:, 0])),
            "item_coverage": float(np.count_nonzero(scores[:, 0]) / len(scores)),
            "score_only_item_ndcg": item["ndcg"].mean(),
            "score_only_category_ndcg": category["ndcg"].mean(),
        }
        del prior, scores
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def verify_test(prior_path, reference):
    """Check exact float32 feature equality against the original test feature cache."""
    prior = FullPrior.load(prior_path)
    source = pq.ParquetFile(reference)
    if "target" in source.schema_arrow.names:
        raise ValueError("Expected an unlabeled test reference cache")
    checked = 0
    columns = ["item_id", "category_id", "timestamp", *FEATURE_NAMES]
    for batch in source.iter_batches(batch_size=32768, columns=columns):
        actual = prior.flat_features(batch)
        expected = np.column_stack([np.asarray(batch[name]) for name in FEATURE_NAMES])
        if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
            raise ValueError(f"Prior differs from reference in batch starting at candidate {checked}")
        checked += len(batch)
    if checked == 0:
        raise ValueError("Reference contains no test candidates")
    return {"test_rows": checked, "feature_names": FEATURE_NAMES,
            "float32_values_checked": checked * len(FEATURE_NAMES), "bitwise_equal": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    fit = subs.add_parser("build")
    fit.add_argument("--archive", type=Path, default=Path("competition.zip"))
    fit.add_argument("--train-cache", type=Path)
    fit.add_argument("--test-only", action="store_true",
                     help="Generate a compressed inference-only state from train and test in the archive")
    fit.add_argument("--output", type=Path)
    fit.add_argument("--report", type=Path)
    fit.add_argument("--verify-test-cache", type=Path,
                     help="Check the written state against an existing full-prior test cache")
    attach = subs.add_parser("augment")
    attach.add_argument("--prior", type=Path, default=Path("runs/full_prior.npz"))
    attach.add_argument("--input", type=Path, required=True)
    attach.add_argument("--output", type=Path, required=True)
    comparison = subs.add_parser("compare")
    comparison.add_argument("--dev", type=Path, default=Path(".avito_cache/dev.parquet"))
    comparison.add_argument("--sampled", type=Path, default=Path("runs/prior.npz"))
    comparison.add_argument("--full", type=Path, default=Path("runs/full_prior.npz"))
    comparison.add_argument("--report", type=Path, default=Path("runs/full_prior_dev.json"))
    args = p.parse_args()
    pa.set_cpu_count(1)
    if args.command == "build":
        if args.test_only and args.train_cache is not None:
            p.error("--test-only does not use a training candidate cache")
        train_cache = None if args.test_only else args.train_cache or Path(".avito_cache/train65536.parquet")
        default_state = Path("runs/release/test_prior.npz") if args.test_only else Path("runs/full_prior.npz")
        default_report = default_state.with_name(default_state.stem + "_fit.json")
        state_path = args.output or default_state
        report_path = args.report or default_report
        build(args.archive, train_cache, state_path, report_path)
        if args.verify_test_cache:
            checked = verify_test(state_path, args.verify_test_cache)
            summary = json.loads(report_path.read_text())
            report_path.write_text(json.dumps({**summary, "verification": checked}, indent=2) + "\n")
            print(json.dumps(checked), flush=True)
    elif args.command == "augment":
        augment_cache(args.prior, args.input, args.output,
                      load_prior=FullPrior.load, replace_prior=True)
    else:
        compare(args.dev, args.sampled, args.full, args.report)


if __name__ == "__main__":
    main()
