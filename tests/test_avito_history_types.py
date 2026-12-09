"""History-wide action shares are distinct from category-conditional shares."""

import numpy as np
import pyarrow as pa
import pytest

from avito_features import (
    HISTORY_TYPE_FEATURES,
    build_features,
    feature_names,
    history_type_shares,
    required_columns,
)


def events(values):
    return pa.array(values, type=pa.list_(pa.int8()))


def test_full_history_denominator_includes_other_and_unknown_types():
    actual = history_type_shares(events([[1, 2, 1, 3, 4], [], [1, 0, 2, 4]]))
    np.testing.assert_allclose(actual, [[0.4, 0.2, 0.2], [0, 0, 0], [0.25, 0.25, 0]])
    assert actual.dtype == np.float32


def test_all_events_are_counted_without_a_32_event_limit_or_deduplication():
    actual = history_type_shares(events([[3] * 40 + [1] * 10]))
    np.testing.assert_allclose(actual, [[0.2, 0, 0.8]])


def test_chunked_and_sliced_lists_preserve_feed_boundaries():
    column = pa.chunked_array([events([[2], [1, 1, 2]]), events([[], [3, 4]])])
    actual = history_type_shares(column.slice(1, 3))
    np.testing.assert_allclose(actual, [[2 / 3, 1 / 3, 0], [0, 0, 0], [0, 0, 0.5]])


def feature_table():
    lists = lambda values: pa.array(values, type=pa.list_(pa.int32()))
    columns = {
        "item_id": lists([[101, 102], [103]]),
        "category_id": lists([[5, 7], [5]]),
        "item_id__embedding_idx": lists([[0, 1], [0]]),
        "user_embedding": lists([[1, 0], [0, 1]]),
        "history__item_id": lists([[201, 202, 203, 204, 205], []]),
        "history__category_id": lists([[5, 7, 5, 7, 9], []]),
        "history__event_type": events([[1, 2, 1, 3, 4], []]),
        "history__item_id__embedding_idx": lists([[0, 1, 0, 1, 0], []]),
    }
    columns.update({f"f{i}": pa.array([[0.2, 0.8], [0.5]]) for i in range(1, 6)})
    return pa.table(columns)


@pytest.mark.parametrize("variant", ["baseline", "history", "semantic", "context"])
def test_optional_features_append_three_columns_and_preserve_legacy_values(variant):
    table = feature_table()
    bank = np.eye(2, dtype=np.int8)
    original, old_names = build_features(table, bank, variant)
    extended, names = build_features(table, bank, variant, include_history_types=True)
    assert names == old_names + list(HISTORY_TYPE_FEATURES)
    assert feature_names(variant, include_history_types=True) == names
    assert "history__event_type" in required_columns(variant, include_history_types=True)
    np.testing.assert_array_equal(extended[:, :len(old_names)], original)
    np.testing.assert_allclose(extended[:, -3:], [[0.4, 0.2, 0.2], [0.4, 0.2, 0.2], [0, 0, 0]])
    if variant != "baseline":
        # Both candidates receive global type-1 share 0.4, but their category shares differ.
        assert original[0, old_names.index("hist_category_type1_share")] == 1
        assert original[1, old_names.index("hist_category_type1_share")] == 0
