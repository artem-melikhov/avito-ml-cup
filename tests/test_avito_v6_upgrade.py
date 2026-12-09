import numpy as np
import polars as pl
import pytest
from catboost import CatBoostRanker

from avito_v6_stack import Batch
from avito_v6_upgrade import CB_PARAMS, augment, choose, forecast, join_new, train_model


def sample():
    meta = pl.DataFrame({'feed_id': [1, 1, 2, 2], 'item_id': [11, 12, 21, 22],
        'user_id': [8, 8, 9, 9], 'timestamp': [100] * 4, 'target': [1, 0, 0, 1]})
    design = np.array([[1., 0.], [0., 1.], [0., 0.], [1., 1.]], np.float32)
    batch = Batch(meta, design, np.array([.3, -.3, -.1, .1], np.float32), ['tree', 'zero_prior'])
    raw = meta.with_columns(pl.Series('score', [1., 2., 0., 1.]))
    return batch, raw


def test_join_checks_labels_and_augmentation_is_label_independent():
    batch, raw = sample()
    rows = join_new(batch, raw.reverse())
    assert rows.select(batch.meta.columns).equals(batch.meta)
    a = augment(batch, rows, 'score')
    b = augment(batch, rows.with_columns((1 - pl.col('target')).alias('target')), 'score')
    np.testing.assert_array_equal(a.design, b.design)
    assert len(a.names) == 7
    with pytest.raises(ValueError, match='target'):
        join_new(batch, raw.with_columns((1 - pl.col('target')).alias('target')))
    with pytest.raises(ValueError):
        join_new(batch, raw.head(3))


def test_selection_requires_positive_gain_in_both_early_checks():
    def trial(name, oof, forward, ndcg):
        return {'recipe': name, 'oof': {'paired': {'mean_delta': oof}, 'candidate': {'ndcg': ndcg}},
                'forward': {'paired': {'mean_delta': forward}}}
    assert choose([trial('bad_oof', -.1, .1, .9), trial('bad_forward', .1, 0, .8)]) == 'blend85_15'
    assert choose([trial('a', .01, .01, .4), trial('b', .02, .01, .41)]) == 'b'


def test_residual_catboost_roundtrip_and_baseline_added_once(tmp_path):
    batch, _ = sample()
    mask = np.ones(4, dtype=bool)
    params = {**CB_PARAMS, 'iterations': 2, 'thread_count': 1}
    model = train_model(batch, mask, 'catboost_stack', cb_parameters=params)
    predicted = forecast(batch, mask, model)
    expected = (model.predict(batch.design) + batch.base).astype(np.float32)
    np.testing.assert_array_equal(predicted, expected)
    path = tmp_path / 'model.cbm'
    model.save_model(path)
    loaded = CatBoostRanker().load_model(path)
    np.testing.assert_array_equal(forecast(batch, mask, loaded), predicted)
