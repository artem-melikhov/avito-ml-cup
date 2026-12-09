import numpy as np
import polars as pl
import pyarrow as pa

from avito_blend import _normalize, _scores
from avito_item_knn import ItemKNNIndex
from avito_large_train import frame_features
from avito_light_experiment import NAMES
from avito_neural_blend import align
from avito_train_selected import FrozenPriors
from avito_v6_catboost_submit import inference_features, ordered_blend
from test_avito_history_types import feature_table


def test_inference_without_labels_matches_training_and_ignores_targets():
    table = feature_table()
    for name, values in [('feed_id', [2, 1]), ('user_id', [7, 8]), ('timestamp', [100, 100])]:
        table = table.append_column(name, pa.array(values, type=pa.int32()))
    index = ItemKNNIndex(np.zeros(8, np.uint64), np.zeros(8, np.float32), np.zeros(8, np.uint32),
                        np.array([101, 102, 103], np.int32), np.ones(3, np.uint32), 32, 0)
    prior = FrozenPriors(np.array([101, 102, 103], np.int32), np.ones(3, np.uint32),
        np.array([1, 0, 0], np.uint32), np.ones(54, np.int64), np.zeros(54, np.int64), 54, 1, 2, 50)
    bank = np.array([[1, 0], [0, 1]], dtype=np.int8)
    labelled = table.append_column('target', pa.array([[1, 0], [1]], type=pa.list_(pa.int8())))
    expected = frame_features(labelled, bank, index, prior).drop('target')
    assert inference_features(table, bank, index, prior).equals(expected)
    assert inference_features(labelled, bank, index, prior).equals(expected)
    sliced = inference_features(table.slice(1, 1), bank, index, prior)
    assert sliced.select(NAMES).equals(expected.filter(pl.col('feed_id') == 1).select(NAMES))


def test_export_preserves_template_order_and_exact_validation_blend(tmp_path):
    schema = {'feed_id': pl.Int32, 'item_id': pl.Int32, 'score': pl.Float32}
    ref = pl.DataFrame({'feed_id': [1, 1, 1, 2, 2], 'item_id': [11, 12, 13, 21, 22],
                        'score': [5., 1., 3., 0., 0.]}, schema=schema)
    cb = ref.with_columns(pl.Series('score', [0., 2., 1., 1., 0.], dtype=pl.Float32))
    template = ref.reverse().select('feed_id', 'item_id')
    for name, rows in [('v6', ref.reverse()), ('cb', cb), ('template', template)]:
        rows.write_parquet(tmp_path / f'{name}.parquet')
    result = ordered_blend(tmp_path / 'v6.parquet', tmp_path / 'cb.parquet',
        {'catboost_weight': .15, 'method': 'percentile'}, tmp_path / 'template.parquet', tmp_path / 'stage.parquet')
    assert result.select('feed_id', 'item_id').equals(template)
    frame = align(ref, cb)
    expected = ref.with_columns(_scores(_normalize(frame, ['percentile']), .15, 'percentile').alias('score'))
    assert result.sort('feed_id', 'item_id').equals(expected.sort('feed_id', 'item_id'))
