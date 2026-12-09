import polars as pl

from avito_blend import DEV_END, DEV_START
from avito_v6_catboost_blend import compare, pick


def frame():
    return pl.DataFrame({'feed_id': [1, 1, 2, 2], 'item_id': [10, 11, 20, 21],
        'user_id': [5, 5, 6, 6], 'timestamp': [DEV_START, DEV_START, DEV_END, DEV_END],
        'target': [1, 0, 1, 0], 'score': [2., 1., 2., 1.], 'challenger': [1., 2., 1., 2.]})


def test_ties_and_worse_challenger_keep_v6():
    rows = frame().filter(pl.col('timestamp') < DEV_END)
    for values in (rows, rows.with_columns(pl.col('score').alias('challenger'))):
        selected = pick(values)['selected']
        assert selected['catboost_weight'] == 0
        assert 'neural_weight' not in selected


def test_comparison_keeps_parts_and_delta_direction():
    rows = frame()
    result = compare(rows, rows['challenger'], n_boot=10)
    for part in ('dev_oof', 'holdout', 'all_val'):
        assert result[part]['v6']['ndcg'] == 1
        assert result[part]['ensemble']['ndcg'] == result[part]['catboost']['ndcg']
        assert result[part]['paired_vs_v6']['mean_delta'] < 0
