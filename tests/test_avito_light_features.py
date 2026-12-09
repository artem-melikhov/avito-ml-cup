"""Light feature blocks must respect feed/category boundaries and preserve candidates."""

import numpy as np
import polars as pl
import pytest

from avito_light_features import NEW_FEATURES, add_light_features


def frame():
    return pl.DataFrame({
        "feed_id": [1, 1, 1, 1, 2], "item_id": [10, 11, 12, 13, 20],
        "category_id": [3, 3, 3, 4, 3], "target": [1, 0, 0, 0, 1],
        "f1": [1., 1., 3., 99., -5.], "f5": [2., 4., 6., 9., 0.],
        "embedding_cosine": [.2, .4, .6, .9, 0.],
        "hist_cosine_max_32": [.5, .5, .9, .7, .1],
        "hist_cosine_top3_mean_32": [.3, .3, .6, .4, .05],
        "hist_category_share_8": [.5] * 5, "hist_category_share_32": [.25] * 5,
        "hist_category_share_all": [.2] * 5, "hist_centroid_cosine_8": [.8] * 5,
        "hist_centroid_cosine_all": [.3] * 5,
    })


def test_within_category_ties_and_singletons():
    result = add_light_features(frame())
    np.testing.assert_allclose(result['f1_category_percentile'], [.25, .25, 1., .5, .5])
    np.testing.assert_allclose(result['f1_category_delta'], [-2/3, -2/3, 4/3, 0, 0])
    np.testing.assert_allclose(result['f5_category_percentile'], [0., .5, 1., .5, .5])


def test_history_competition_and_interest_shift():
    result = add_light_features(frame())
    np.testing.assert_allclose(result['hist_cosine_max_32_feed_percentile'], [1/6, 1/6, 1, 2/3, .5])
    np.testing.assert_allclose(result['hist_cosine_max_32_feed_max_gap'], [-.4, -.4, 0, -.2, 0], atol=1e-7)
    np.testing.assert_allclose(result['hist_category_shift_8_32'], .25)
    np.testing.assert_allclose(result['hist_category_shift_8_all'], .3)
    np.testing.assert_allclose(result['hist_centroid_shift_8_all'], .5)


def test_no_labels_no_reordering_and_permutation_invariance():
    original = frame()
    out = add_light_features(original)
    assert len(NEW_FEATURES) == len(set(NEW_FEATURES)) == 15
    assert out.select(original.columns).equals(original)
    assert out.select(NEW_FEATURES).equals(add_light_features(original.drop('target')).select(NEW_FEATURES))
    order = [4, 1, 3, 0, 2]
    shuffled = add_light_features(original[order]).sort('feed_id', 'item_id')
    assert shuffled.equals(out.sort('feed_id', 'item_id'))
    assert all(out.schema[name] == pl.Float32 for name in NEW_FEATURES)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError, match='finite'):
        add_light_features(frame().with_columns(pl.lit(float('nan')).alias('f1')))
    with pytest.raises(ValueError, match='finite'):
        add_light_features(frame().with_columns(pl.lit(None, dtype=pl.Float32).alias('f1')))
    with pytest.raises(ValueError, match='existing'):
        add_light_features(add_light_features(frame()))
