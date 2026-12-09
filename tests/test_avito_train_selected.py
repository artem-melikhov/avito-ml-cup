"""Selection, temporal-prior and feature-join checks for the 51-feature run."""

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from avito_features import HISTORY_TYPE_FEATURES, feature_names
from avito_item_knn import FEATURE_NAMES as KNN_FEATURES
from avito_train_selected import FEATURES, attach_features, fit_frozen_priors, select_feeds


def test_subset_is_seeded_and_taken_only_from_parent():
    parent = pa.table({"feed_id": [40, 10, 30, 20], "timestamp": [4, 1, 3, 2]})
    a = select_feeds(parent, 2, 666)
    b = select_feeds(parent.take(pa.array([3, 1, 0, 2])), 2, 666)
    assert a.equals(b)
    assert len(set(a["feed_id"].to_pylist())) == 2
    assert set(a["feed_id"].to_pylist()).issubset(parent["feed_id"].to_pylist())
    with pytest.raises(ValueError):
        select_feeds(parent, 5, 666)


class Source:
    def iter_shards(self, split, columns):
        assert split == "train"
        table = pa.table({
            "timestamp": [9, 10, 12],
            "item_id": [[1, 2], [1], [3]],
            "category_id": [[1, 2], [1], [1]],
            "target": [[1, 0], [1], [1]],
        })
        yield "test", table.select(columns)


def test_prior_excludes_boundary_and_future_labels():
    prior = fit_frozen_priors(Source(), np.array([1, 2, 3], dtype=np.int32), 10)
    assert prior.source_feeds == 1
    assert prior.total_shows == 2 and prior.total_positives == 1
    np.testing.assert_array_equal(prior.shows, [1, 1, 0])
    np.testing.assert_array_equal(prior.positives, [1, 0, 0])
    score = prior.score(np.array([1, 3, 999]), np.array([1, 1, 0]))
    category_rate = 51 / 101
    np.testing.assert_allclose(score[0], [np.log(2), (1 + 20*category_rate)/21,
                                         np.log(2), category_rate], rtol=1e-6)
    assert score[1, 0] == 0
    assert score[1, 1] == pytest.approx(category_rate)
    assert score[2, 1] == pytest.approx(0.5)


def inputs():
    base = pl.DataFrame({
        "feed_id": pl.Series([20, 10, 10], dtype=pl.Int32),
        "item_id": pl.Series([3, 2, 1], dtype=pl.Int32),
        "user_id": pl.Series([2, 1, 1], dtype=pl.Int32),
        "timestamp": [20, 19, 19], "target": [1, 0, 1],
        **{name: pl.Series([1, 1, 1], dtype=pl.Int16 if name == "category_id" else pl.Float32)
           for name in feature_names("context")},
    })
    knn = base.select("feed_id", "item_id").with_columns(
        *[pl.lit(0, dtype=pl.Float32).alias(name) for name in KNN_FEATURES])
    types = pl.DataFrame({"feed_id": pl.Series([10, 20], dtype=pl.Int32),
                          **{name: [0.25, 0.5] for name in HISTORY_TYPE_FEATURES}})
    prior = fit_frozen_priors(Source(), np.array([1, 2, 3], dtype=np.int32), 10)
    return base, knn, types, prior


def test_exact_feature_set_and_join_alignment():
    assert len(FEATURES) == len(set(FEATURES)) == 51
    frame = attach_features(*inputs())
    assert frame["feed_id"].to_list() == [10, 10, 20]
    assert frame["item_id"].to_list() == [1, 2, 3]
    assert frame[HISTORY_TYPE_FEATURES[0]].to_list() == [0.25, 0.25, 0.5]
    assert frame.select(FEATURES).width == 51
    assert not {"hist_item_count", "hist_item_last_rank", "iknn_history_empty"} & set(frame.columns)


def test_missing_auxiliary_keys_are_rejected():
    base, knn, types, prior = inputs()
    with pytest.raises(ValueError, match="missing"):
        attach_features(base, knn.head(1), types, prior)
