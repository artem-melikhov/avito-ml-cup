"""Calibrate category probability and within-category order independently."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import ndtri

from avito_v5_domain_logit import fit, predict
from avito_v6_stack import quantile_scores


WITHIN = "within_category"
MASS = "category_mass"
BOTH = "factorized"
RECIPES = (WITHIN, MASS, BOTH)
WITHIN_FEATURES = (
    "joint_rank_shift", "tree_rank_shift", "neural_rank_shift", "neighbor_rank_shift", "history_rank_shift",
    "joint_centered", "tree_centered", "neural_centered", "neighbor_centered", "history_centered",
    "joint_rank_shift_size", "joint_rank_shift_interest", "neighbor_rank_shift_cold",
)
MASS_FEATURES = (
    "size", "fraction", "anchor_peak", "anchor_average",
    "joint_peak", "joint_average", "neural_peak", "neural_average", "neighbor_peak", "neighbor_average",
    "history_recent", "history_all", "history_peak", "cold_fraction",
)


@dataclass
class Categories:
    order: np.ndarray
    starts: np.ndarray
    lengths: np.ndarray
    owner: np.ndarray
    meta: pl.DataFrame
    groups: pl.DataFrame
    logits: np.ndarray
    mass_logits: np.ndarray
    within_features: np.ndarray
    mass_features: np.ndarray


def log_mass(values, starts, owner):
    maximum = np.maximum.reduceat(values, starts)
    return maximum + np.log(np.add.reduceat(np.exp(values - maximum[owner]), starts))


def prepare(batch, anchor, joint, neighbor):
    feeds = batch.meta["feed_id"].to_numpy()
    names = {name: i for i, name in enumerate(batch.names)}
    category = batch.design[:, names["category_0"]:names["category_53"] + 1].argmax(axis=1)
    order = np.lexsort((category, feeds))
    sorted_feed, sorted_category = feeds[order], category[order]
    starts = np.r_[0, np.flatnonzero((np.diff(sorted_feed) != 0) | (np.diff(sorted_category) != 0)) + 1]
    lengths = np.diff(np.r_[starts, len(order)])
    owner = np.repeat(np.arange(len(starts), dtype=np.int32), lengths)
    meta = pl.DataFrame({"feed_id": owner})
    groups = pl.DataFrame({"feed_id": sorted_feed[starts]})
    if "target" in batch.meta.columns:
        target = batch.meta["target"].to_numpy()[order]
        meta = meta.with_columns(pl.Series("target", target))
        groups = groups.with_columns(pl.Series("target", np.add.reduceat(target, starts, dtype=np.int32)))
    feats = batch.design
    history = feats[:, names["hist_cosine_top3_mean_32"]]
    expert = np.column_stack([anchor, joint, feats[:, names["tree"]], feats[:, names["neural"]],
                              neighbor, history])[order]
    means = np.add.reduceat(expert, starts, axis=0) / lengths[:, None]
    logits = expert[:, 0]
    mass_logits = log_mass(logits, starts, owner)
    normal = ndtri(quantile_scores(meta, expert, range(expert.shape[1])))
    relative = normal[:, 1:] - normal[:, :1]
    size = np.log1p(lengths)[owner]
    recent_share = feats[order[starts], names["hist_category_share_8"]]
    history_share = feats[order[starts], names["hist_category_share_all"]]
    cold = feats[order, names["zero_prior"]]
    conditional = np.column_stack([
        relative, expert[:, 1:] - means[owner, 1:], relative[:, 0] * size,
        relative[:, 0] * recent_share[owner], relative[:, 3] * cold,
    ]).astype(np.float32)
    feed_bounds = np.r_[0, np.flatnonzero(np.diff(sorted_feed[starts]) != 0) + 1, len(starts)]
    total_items = np.repeat(np.add.reduceat(lengths, feed_bounds[:-1]), np.diff(feed_bounds))
    peaks = np.maximum.reduceat(expert, starts, axis=0)
    group_stats = np.column_stack([
        np.log1p(lengths), lengths / total_items, peaks[:, 0], mass_logits - np.log(lengths),
        peaks[:, 1], means[:, 1], peaks[:, 3], means[:, 3], peaks[:, 4], means[:, 4],
        recent_share, history_share, peaks[:, 5], np.add.reduceat(cold, starts) / lengths,
    ]).astype(np.float32)
    return Categories(order, starts, lengths, owner, meta, groups, logits, mass_logits, conditional, group_stats)


def fit_parts(data, selected, recipes):
    parts = {}
    train_groups = selected[data.order[data.starts]]
    if WITHIN in recipes or BOTH in recipes:
        group_targets = data.groups["target"].to_numpy()
        accepted = train_groups & (group_targets > 0) & (data.lengths > 1)
        feed_targets = data.groups.select(pl.col("target").sum().over("feed_id")).to_series().to_numpy()
        if accepted.any():
            parts["within"] = fit(
                data.within_features, data.logits, data.meta, accepted[data.owner], WITHIN_FEATURES,
                penalty=.12, discount_count=feed_targets[data.owner],
            )
    if MASS in recipes or BOTH in recipes:
        parts["mass"] = fit(
            data.mass_features, data.mass_logits, data.groups, train_groups, MASS_FEATURES, penalty=.12,
        )
    return parts


def reassemble(data, parts):
    logits = data.logits
    mass = data.mass_logits
    if "mass" in parts:
        mass = predict(data.mass_features, mass, parts["mass"])
    if "within" in parts:
        logits = predict(data.within_features, logits, parts["within"])
        logits = logits + (mass - log_mass(logits, data.starts, data.owner))[data.owner]
    else:
        logits = logits + (mass - data.mass_logits)[data.owner]
    result = np.empty(len(logits), np.float32)
    result[data.order] = logits
    return result
