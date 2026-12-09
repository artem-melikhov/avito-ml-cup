"""Independent examples for the query-scoped collaborative feature block."""

import numpy as np
import pyarrow as pa
import pytest

from avito_item_knn import (
    FEATURE_NAMES,
    ItemKNNIndex,
    features_for_table,
    make_index,
)


def index(width=32):
    return make_index(
        item_ids=np.array([1, 2, 3, 4, 5], dtype=np.int32),
        item_users=np.array([4, 9, 16, 1, 25], dtype=np.uint32),
        left=np.array([1, 2, 1, 4], dtype=np.int32),
        right=np.array([2, 3, 3, 5], dtype=np.int32),
        common_users=np.array([2, 3, 1, 1], dtype=np.uint32),
        history_width=width,
        shrinkage=10.0,
    )


def frame(items, history, feed=7):
    return pa.table({
        "feed_id": pa.array([feed], type=pa.int32()),
        "item_id": pa.array([items], type=pa.list_(pa.int32())),
        "history__item_id": pa.array([history], type=pa.list_(pa.int32())),
    })


def row(table, position=0):
    return {name: table[name][position].as_py() for name in FEATURE_NAMES}


def test_selected_features_and_actual_event_recency():
    assert FEATURE_NAMES == (
        "iknn_max", "iknn_sum", "iknn_top3_mean", "iknn_recency_sum",
        "iknn_links", "iknn_link_share", "iknn_history_empty", "iknn_item_missing",
    )
    result = row(features_for_table(frame([2], [1, 3, 1, 4, 5]), index(4)))
    assert result["iknn_max"] == pytest.approx(1 / 3)
    assert result["iknn_sum"] == pytest.approx(1 / 3 + 1 / 4)
    assert result["iknn_top3_mean"] == pytest.approx((1 / 3 + 1 / 4) / 3)
    assert result["iknn_recency_sum"] == pytest.approx(1 / 3 + 1 / 8)
    assert result["iknn_links"] == 2
    assert result["iknn_link_share"] == pytest.approx(2 / 3)
    assert result["iknn_item_missing"] == 0
    assert result["iknn_history_empty"] == 0


def test_history_window_precedes_deduplication_and_self_links_are_ignored():
    result = row(features_for_table(frame([1], [1] * 32 + [2]), index()))
    assert result["iknn_links"] == 0
    assert result["iknn_history_empty"] == 0


def test_missing_item_empty_history_and_known_item_without_link_are_distinct():
    model = index()
    result = features_for_table(frame([99, 2], [4, 99]), model)
    assert row(result, 0)["iknn_item_missing"] == 1
    assert row(result, 1)["iknn_item_missing"] == 0
    assert row(result, 1)["iknn_links"] == 0
    empty = row(features_for_table(frame([2], []), model))
    assert empty["iknn_history_empty"] == 1
    assert empty["iknn_links"] == 0


def test_symmetry_slices_and_candidate_order_do_not_change_pair_features():
    model = index()
    forward = row(features_for_table(frame([2], [1]), model))
    reverse = row(features_for_table(frame([1], [2]), model))
    assert forward["iknn_max"] == reverse["iknn_max"]
    source = pa.concat_tables([frame([5], [], 6), frame([2, 99, 1], [3], 7)])
    sliced = features_for_table(source.slice(1, 1), model)
    reordered = features_for_table(frame([1, 2, 99], [3]), model)
    expected = {r["item_id"]: r for r in sliced.to_pylist()}
    assert all(r == expected[r["item_id"]] for r in reordered.to_pylist())


def test_persisted_index_reproduces_features(tmp_path):
    model = index()
    path = tmp_path / "index.npz"
    model.save(path)
    loaded = ItemKNNIndex.load(path)
    source = frame([1, 2, 99], [3, 4, 4])
    assert features_for_table(source, loaded).equals(features_for_table(source, model))


def test_invalid_edge_support_is_rejected():
    with pytest.raises(ValueError, match="support"):
        make_index(
            np.array([1, 2]), np.array([1, 2]),
            np.array([1]), np.array([2]), np.array([3]),
        )
