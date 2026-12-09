"""Feed-level ranking metrics and submission checks for Avito ML Cup 2026."""

from pathlib import Path

import numpy as np
import polars as pl


METRICS = {"ndcg": None, "ndcg_at_10": 10, "ndcg_at_30": 30}


def per_feed_ndcg(feed_ids, targets, scores) -> pl.DataFrame:
    """Score complete feeds, using submission precision and pessimistic ties."""
    feeds = np.asarray(feed_ids)
    labels = np.asarray(targets)
    predictions = np.asarray(scores, dtype=np.float32)
    if not (feeds.ndim == 1 and feeds.shape == labels.shape == predictions.shape and feeds.size):
        raise ValueError("Expected equally sized, nonempty one-dimensional arrays.")
    if feeds.dtype.kind not in "iu":
        raise ValueError("feed_id must be an integer.")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("target must be binary.")
    if not np.isfinite(predictions).all():
        raise ValueError("Scores must be finite at float32 precision.")

    order = np.lexsort((labels, -predictions, feeds))
    sorted_feeds = feeds[order]
    labels = labels[order].astype(np.int8, copy=False)
    starts = np.r_[0, np.flatnonzero(sorted_feeds[1:] != sorted_feeds[:-1]) + 1]
    lengths = np.diff(np.r_[starts, feeds.size])
    positives = np.add.reduceat(labels, starts, dtype=np.int64)
    position = np.arange(feeds.size) - np.repeat(starts, lengths)
    discounts = 1.0 / np.log2(np.arange(lengths.max()) + 2)
    ideal_prefix = np.r_[0.0, discounts.cumsum()]
    gains = discounts[position] * labels

    columns = {"feed_id": sorted_feeds[starts], "candidates": lengths, "positives": positives}
    for name, cutoff in METRICS.items():
        ideal_count = positives if cutoff is None else np.minimum(positives, cutoff)
        ideal = ideal_prefix[ideal_count]
        dcg = np.add.reduceat(gains if cutoff is None else np.where(position < cutoff, gains, 0), starts)
        columns[name] = np.divide(dcg, ideal, out=np.ones_like(dcg), where=ideal > 0)
    return pl.DataFrame(columns)


def _with_metadata(per_feed, feed_meta, column):
    metadata = feed_meta.select("feed_id", column)
    combined = per_feed.join(metadata, on="feed_id", how="left", validate="1:1")
    if combined[column].null_count():
        raise ValueError(f"Missing {column} for one or more feeds.")
    return combined


def summarize_metrics(per_feed: pl.DataFrame, feed_meta: pl.DataFrame | None = None) -> dict:
    """Return equal-feed means, optionally grouped by a per-feed day column."""
    stats = [pl.len().alias("feeds"), *[pl.col(name).mean() for name in METRICS]]
    overall = per_feed.select(stats).row(0, named=True)
    by_day = {}
    if feed_meta is not None:
        frame = _with_metadata(per_feed, feed_meta, "day")
        for row in frame.group_by("day").agg(stats).sort("day").to_dicts():
            by_day[str(row.pop("day"))] = row
    return {"all": overall, "by_day": by_day}


def paired_bootstrap(
    reference: pl.DataFrame,
    candidate: pl.DataFrame,
    feed_meta: pl.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap full-NDCG deltas by user while weighting feeds equally."""
    if not len(reference) or len(reference) != len(candidate) or n_boot <= 0:
        raise ValueError("Need two nonempty results of equal length and a positive n_boot.")
    reference = reference.select("feed_id", pl.col("ndcg").alias("reference"))
    paired = reference.join(candidate.select("feed_id", "ndcg"), on="feed_id", validate="1:1")
    if len(paired) != len(reference):
        raise ValueError("Reference and candidate results contain different feeds.")
    paired = _with_metadata(paired, feed_meta, "user_id").sort("feed_id")
    identifiers = paired["user_id"].to_numpy()
    known = identifiers != 0
    known_users, known_groups = np.unique(identifiers[known], return_inverse=True)
    unknown_count = int((~known).sum())
    user = np.empty(len(identifiers), dtype=np.int64)
    user[known] = known_groups
    # 0 identifies missing users. Give each such feed its own cluster since
    # the data cannot establish whether any two of them share a user.
    user[~known] = len(known_users) + np.arange(unknown_count)
    delta = (paired["ndcg"] - paired["reference"]).to_numpy()
    if not np.isfinite(delta).all():
        raise ValueError("Missing or nonfinite NDCG in comparison.")
    gain = np.bincount(user, weights=delta)
    count = np.bincount(user)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        sampled_users = rng.integers(len(count), size=len(count))
        draws[i] = gain[sampled_users].sum() / count[sampled_users].sum()
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "feeds": len(delta), "users": len(known_users), "unknown_user_feeds": unknown_count,
        "clusters": len(count), "n_boot": n_boot,
        "mean_delta": float(delta.mean()), "ci_low": float(lower), "ci_high": float(upper),
    }


def _sorted_keys(frame: pl.DataFrame) -> np.ndarray:
    """Pack both int32 bit patterns into a uint64 for exact comparison."""
    if any(frame[column].null_count() for column in ("feed_id", "item_id")):
        raise ValueError("Submission and template keys must be non-null.")
    keys = frame["feed_id"].to_numpy().view(np.uint32).astype(np.uint64)
    keys <<= np.uint64(32)
    keys |= frame["item_id"].to_numpy().view(np.uint32)
    keys.sort()
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Found duplicate (feed_id, item_id) keys.")
    return keys


def validate_submission(predictions: str | Path | pl.DataFrame, template: str | Path | pl.DataFrame) -> dict:
    """Validate schema and exact key coverage independently of input row order."""
    pred = predictions if isinstance(predictions, pl.DataFrame) else pl.read_parquet(predictions)
    expected = template if isinstance(template, pl.DataFrame) else pl.read_parquet(template, columns=["feed_id", "item_id"])
    key_schema = {"feed_id": pl.Int32, "item_id": pl.Int32}
    if dict(pred.schema) != {**key_schema, "score": pl.Float32}:
        raise ValueError("Prediction columns must be feed_id:int32, item_id:int32, score:float32.")
    if any(expected.schema.get(column) != dtype for column, dtype in key_schema.items()):
        raise ValueError("Template keys must be feed_id:int32 and item_id:int32.")
    if not len(expected) or len(expected) != len(pred):
        raise ValueError(f"Expected {len(expected)} rows in the submission, found {len(pred)}.")
    scores = pred["score"]
    if scores.null_count() or not scores.is_finite().all():
        raise ValueError("All submitted scores must be finite and non-null.")
    keys = _sorted_keys(pred)
    if not np.array_equal(keys, _sorted_keys(expected)):
        raise ValueError("Submission keys differ from the template.")
    feeds = keys >> np.uint64(32)
    return {"rows": len(pred), "feeds": 1 + int(np.count_nonzero(feeds[1:] != feeds[:-1]))}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify a competition submission against its template.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
    args = parser.parse_args()
    print(json.dumps(validate_submission(args.predictions, args.template)))
