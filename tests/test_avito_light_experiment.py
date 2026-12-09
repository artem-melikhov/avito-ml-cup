"""Paired light-feature comparison must use the same validation candidates."""

import polars as pl
import pytest

from avito_light_experiment import NAMES, compare
from avito_rank import CUTOFF


def test_paired_comparison_and_metadata_validation():
    reference = pl.DataFrame({'feed_id': [1, 1, 2, 2], 'item_id': [10, 11, 20, 21],
                              'user_id': [0, 0, 5, 5], 'timestamp': [CUTOFF - 1] * 2 + [CUTOFF] * 2,
                              'target': [1, 0, 1, 0], 'score': [0., 1., 0., 1.]})
    candidate = reference.with_columns(pl.Series('score', [1., 0., 1., 0.]))
    result = compare(reference, candidate)
    assert len(NAMES) == len(set(NAMES)) == 66
    assert result['holdout']['light']['ndcg'] == 1
    assert result['holdout']['paired_bootstrap']['mean_delta'] > 0
    with pytest.raises(ValueError, match='metadata'):
        compare(reference, candidate.reverse())
