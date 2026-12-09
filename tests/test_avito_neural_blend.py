import polars as pl
import pytest

from avito_blend import DEV_START, _scores
from avito_neural_blend import align, evaluate, select_recipe


def sample():
    return pl.DataFrame({'feed_id': [1, 1, 2, 2], 'item_id': [11, 12, 21, 22],
        'user_id': [5, 5, 6, 6], 'timestamp': [DEV_START] * 4, 'target': [1, 0, 0, 1],
        'score': [2., 1., 1., 2.]}, schema_overrides={'score': pl.Float32})


def test_alignment_preserves_order_and_rejects_wrong_keys():
    ref = sample()
    neural = ref.select('feed_id', 'item_id', 'score').reverse()
    frame = align(ref, neural)
    assert frame.drop('challenger').equals(ref)
    assert frame['challenger'].equals(ref['score'], check_names=False)
    with pytest.raises(ValueError):
        align(ref, neural.with_columns(pl.lit(99).alias('item_id')))
    with pytest.raises(ValueError):
        align(ref, pl.concat([neural.head(3), neural.head(1)]))
    with pytest.raises(ValueError):
        align(ref, neural.with_columns(pl.lit(float('inf')).alias('score')))


def test_selection_uses_early_only_and_ties_keep_catboost():
    ref = sample()
    frame = align(ref, ref)
    recipe = select_recipe(frame, weights=(0, .25, .5, 1))['selected']
    assert recipe['neural_weight'] == 0
    assert _scores(frame, 0, 'percentile').equals(ref['score'])
    assert _scores(frame, 1, 'percentile').equals(frame['challenger'])
    from avito_blend import DEV_END
    with pytest.raises(ValueError):
        select_recipe(frame.with_columns(pl.lit(DEV_END).alias('timestamp')))


def test_neural_endpoint_wins_when_catboost_order_is_wrong():
    ref = sample()
    neural = ref.with_columns((-pl.col('score')).alias('score'))
    frame = align(neural, ref)
    choice = select_recipe(frame, weights=(0, 1))['selected']
    assert choice['neural_weight'] == 1
    assert choice['early']['ndcg'] == 1


def test_evaluation_rejects_misaligned_metadata():
    ref = sample()
    with pytest.raises(ValueError, match='metadata'):
        evaluate(ref, ref.reverse(), ref['score'], n_boot=2)
