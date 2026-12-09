"""Candidate competition and recent-interest shifts from existing feature caches."""

from __future__ import annotations

import polars as pl


CATEGORY_SIGNALS = ['f1', 'f5', 'embedding_cosine', 'hist_cosine_max_32']
HISTORY_SIGNALS = ['hist_cosine_max_32', 'hist_cosine_top3_mean_32']
CATEGORY_FEATURES = [f'{name}_category_{suffix}' for name in CATEGORY_SIGNALS
                     for suffix in ['percentile', 'delta']]
COMPETITION_FEATURES = [f'{name}_feed_{suffix}' for name in HISTORY_SIGNALS
                        for suffix in ['percentile', 'max_gap']]
SHIFT_FEATURES = ['hist_category_shift_8_32', 'hist_category_shift_8_all', 'hist_centroid_shift_8_all']
NEW_FEATURES = CATEGORY_FEATURES + COMPETITION_FEATURES + SHIFT_FEATURES
INPUT_SIGNALS = list(dict.fromkeys(CATEGORY_SIGNALS + HISTORY_SIGNALS + [
    'hist_category_share_8', 'hist_category_share_32', 'hist_category_share_all',
    'hist_centroid_cosine_8', 'hist_centroid_cosine_all']))


def _percentile(name: str, groups: list[str]) -> pl.Expr:
    count = pl.len().over(groups)
    # Midranks preserve ties. A singleton receives the neutral midpoint.
    return pl.when(count > 1).then((pl.col(name).rank('average').over(groups) - 1) / (
        count - 1)).otherwise(.5)


def add_light_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Append 15 float32 columns, without labels, cross-feed mixing or row changes."""
    if set(NEW_FEATURES) & set(frame.columns):
        raise ValueError('Refusing to replace existing light feature columns')
    if any(frame[name].null_count() or not frame[name].is_finite().all() for name in INPUT_SIGNALS):
        raise ValueError('Expected finite input signals')
    expressions = []
    for name in CATEGORY_SIGNALS:
        groups = ['feed_id', 'category_id']
        expressions.extend([
            _percentile(name, groups).alias(f'{name}_category_percentile'),
            (pl.col(name) - pl.col(name).mean().over(groups)).alias(f'{name}_category_delta'),
        ])
    for name in HISTORY_SIGNALS:
        expressions.extend([
            _percentile(name, ['feed_id']).alias(f'{name}_feed_percentile'),
            (pl.col(name) - pl.col(name).max().over('feed_id')).alias(f'{name}_feed_max_gap'),
        ])
    expressions.extend([
        (pl.col('hist_category_share_8') - pl.col('hist_category_share_32')).alias(SHIFT_FEATURES[0]),
        (pl.col('hist_category_share_8') - pl.col('hist_category_share_all')).alias(SHIFT_FEATURES[1]),
        (pl.col('hist_centroid_cosine_8') - pl.col('hist_centroid_cosine_all')).alias(SHIFT_FEATURES[2]),
    ])
    return frame.with_columns(*[expression.cast(pl.Float32) for expression in expressions])
