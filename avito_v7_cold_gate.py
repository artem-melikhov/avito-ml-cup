"""Use the item-disjoint specialist only for listings absent from train."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import ndtri

from avito_v5_domain_logit import fit, predict
from avito_v6_stack import group_bounds, quantile_scores


ORDER = "cold_order"
MASS = "cold_mass"
RECIPES = (ORDER, MASS)
ORDER_FEATURES = ("specialist_rank_gap", "specialist_logit", "gap_cold_fraction", "gap_top")
MASS_FEATURES = (*ORDER_FEATURES, "cold_bias", "cold_fraction", "global_specialist_rank", "global_rank_gap")


@dataclass
class ColdFeatures:
    mask: np.ndarray
    order: np.ndarray
    mass: np.ndarray
    starts: np.ndarray
    owner: np.ndarray


def prepare(batch, incumbent, raw):
    meta = batch.meta
    mask = batch.design[:, batch.names.index("zero_prior")] > 0
    bounds = group_bounds(meta)
    length = np.diff(bounds)
    cold_share = np.repeat(np.add.reduceat(mask, bounds[:-1]) / length, length)
    local = np.zeros((len(meta), len(ORDER_FEATURES)), np.float32)
    global_features = np.zeros((len(meta), len(MASS_FEATURES)), np.float32)
    if not mask.any():
        empty = np.empty(0, np.int64)
        return ColdFeatures(mask, local, global_features, empty, empty)
    cold_meta = meta.filter(mask)
    raw_cold = raw[mask]
    starts = group_bounds(cold_meta)[:-1]
    sizes = np.diff(np.r_[starts, len(cold_meta)])
    owner = np.repeat(np.arange(len(starts)), sizes)
    pair = np.column_stack([incumbent[mask], raw_cold])
    ranks = quantile_scores(cold_meta, pair, range(2))
    ranks_normal = ndtri(ranks)
    gap = ranks_normal[:, 1] - ranks_normal[:, 0]
    centered = raw_cold - (np.add.reduceat(raw_cold, starts) / sizes)[owner]
    spread = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
    standardized = np.clip(centered / np.maximum(spread[owner], .05), -4., 4.)
    local[mask] = np.column_stack([gap, standardized, gap * cold_share[mask],
                                  gap * np.maximum(0, ranks.max(axis=1) - .8) * 5])
    q = ndtri(quantile_scores(meta, np.column_stack([incumbent, raw]), range(2)))
    global_features[mask] = np.column_stack([local[mask], np.ones(mask.sum()), cold_share[mask],
                                            q[mask, 1], q[mask, 1] - q[mask, 0]])
    return ColdFeatures(mask, local, global_features, starts, owner)


def fit_correction(batch, incumbent, features, train, recipe):
    if recipe == MASS:
        return fit(features.mass, incumbent, batch.meta, train, MASS_FEATURES, penalty=.10)
    meta = batch.meta.with_columns(pl.Series("cold", features.mask))
    eligible = meta.select(
        (pl.col("cold").cast(pl.Int32).sum().over("feed_id") > 1) &
        ((pl.col("cold") & (pl.col("target") > 0)).cast(pl.Int32).sum().over("feed_id") > 0)
    ).to_series().to_numpy()
    selected = train & features.mask & eligible
    if not selected.any():
        return {"coef": np.zeros(len(ORDER_FEATURES), np.float32), "center": np.zeros(len(ORDER_FEATURES), np.float32),
                "scale": np.ones(len(ORDER_FEATURES), np.float32)}
    target_count = meta.select(pl.col("target").sum().over("feed_id")).to_series().to_numpy()
    return fit(features.order, incumbent, meta, selected, ORDER_FEATURES, penalty=.10, discount_count=target_count)


def logarithmic_mass(values, features):
    peaks = np.maximum.reduceat(values, features.starts)
    return peaks + np.log(np.add.reduceat(np.exp(values - peaks[features.owner]), features.starts))


def apply_correction(incumbent, features, state, recipe):
    cold = features.mask
    if not cold.any():
        return incumbent
    baseline = incumbent[cold]
    design = features.order if recipe == ORDER else features.mass
    update = predict(design[cold], baseline, state)
    if recipe == ORDER:
        offset = logarithmic_mass(baseline, features) - logarithmic_mass(update, features)
        update = update + offset[features.owner]
    else:
        # Zero design on warm items contributes a common global shift to all.
        # Remove that shift so those scores exactly reproduce the incumbent.
        origin = predict(np.zeros((1, design.shape[1]), np.float32), np.zeros(1, np.float32), state)[0]
        update -= origin
    scores = incumbent.copy()
    scores[cold] = update
    return scores
