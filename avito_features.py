"""Candidate features for the Avito ranking task, in original feed/item order."""

import numpy as np
import pyarrow as pa


_FLOATS = ["f1", "f2", "f3", "f4", "f5"]
_BASE = [*_FLOATS, "embedding_dot", "embedding_cosine", "embedding_missing", "category_id"]
_HISTORY = [
    "history_size", "hist_category_share_8", "hist_category_share_32",
    "hist_category_share_all", "hist_category_last_rank", "hist_item_count",
    "hist_item_last_rank", "hist_category_type1_share", "hist_category_type2_share",
    "hist_category_type3_share",
]
_SEMANTIC = [
    "hist_centroid_cosine_8", "hist_centroid_cosine_32", "hist_centroid_cosine_all",
    "hist_cosine_max_32", "hist_cosine_top3_mean_32", "hist_vector_coverage_32",
]
_RELATIVE = [*_FLOATS, "embedding_cosine"]
_CONTEXT = [
    "feed_size", "feed_category_share",
    *[f"{name}_feed_percentile" for name in _RELATIVE],
    *[f"{name}_feed_delta" for name in _RELATIVE],
]
_GROUPS = {"baseline": _BASE, "history": _HISTORY, "semantic": _SEMANTIC, "context": _CONTEXT}
_CONTEXT_INDICES = [_BASE.index(name) for name in _RELATIVE]
HISTORY_TYPE_FEATURES = (
    "hist_event_type1_share", "hist_event_type2_share", "hist_event_type3_share",
)


def feature_names(variant="context", *, include_history_types=False):
    """Names up to and including the requested feature group."""
    if variant not in _GROUPS:
        raise ValueError(f"Unknown variant {variant!r}, expected one of {list(_GROUPS)}")
    names = []
    for group, features in _GROUPS.items():
        names.extend(features)
        if group == variant:
            break
    return names + list(HISTORY_TYPE_FEATURES) if include_history_types else names


def required_columns(variant="context", *, include_history_types=False):
    """Input Arrow columns. Labels, timestamps and original positions are never read."""
    feature_names(variant)
    columns = [*_FLOATS, "category_id", "user_embedding", "item_id__embedding_idx"]
    if variant != "baseline":
        columns.extend(["item_id", "history__item_id", "history__category_id", "history__event_type"])
    if variant in ("semantic", "context"):
        columns.append("history__item_id__embedding_idx")
    if include_history_types and "history__event_type" not in columns:
        columns.append("history__event_type")
    return columns


def _ragged(column):
    """Return relative offsets and primitive values, including for sliced Arrow arrays."""
    if isinstance(column, pa.ChunkedArray):
        column = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    offsets = column.offsets.to_numpy()
    start, end = int(offsets[0]), int(offsets[-1])
    return offsets - start, column.values.slice(start, end - start).to_numpy(zero_copy_only=False)


def history_type_shares(column: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Fractions of codes 1, 2, 3 among all supplied events, including other codes.

    Repeated events count separately. There is no 32-event truncation; empty
    histories produce zeros. The result has one row per supplied history.
    """
    offsets, events = _ragged(column)
    lengths = np.diff(offsets)
    result = np.zeros((len(lengths), len(HISTORY_TYPE_FEATURES)), dtype=np.float32)
    for index, event_type in enumerate((1, 2, 3)):
        cumulative = np.r_[np.int64(0), np.cumsum(events == event_type, dtype=np.int64)]
        counts = cumulative[offsets[1:]] - cumulative[offsets[:-1]]
        np.divide(counts, lengths, out=result[:, index], where=lengths > 0)
    return result


def _embedding_rows(table, indices):
    missing = indices < 0
    rows = table[np.maximum(indices, 0)].astype(np.float32)
    rows[missing] = 0
    return rows, missing


def _history_features(out, items, cats, past_items, past_cats, events):
    size = len(past_items)
    out.fill(0)
    out[:, 0] = size
    # History is newest first and has at most 256 events; zero denotes no match.
    if not size:
        return
    cats = np.maximum(cats, 0)
    past_cats = np.maximum(past_cats, 0)
    n_categories = int(max(cats.max(initial=0), past_cats.max(initial=0))) + 1
    for j, window in enumerate((8, 32, size), start=1):
        recent = past_cats[:window]
        counts = np.bincount(recent, minlength=n_categories)
        counts[0] = 0
        out[:, j] = counts[cats] / len(recent)

    first = np.full(n_categories, size + 1)
    np.minimum.at(first, past_cats, np.arange(1, size + 1))
    first[first > size] = 0
    first[0] = 0
    out[:, 4] = first[cats]

    known, first_index, counts = np.unique(past_items, return_index=True, return_counts=True)
    index = np.minimum(np.searchsorted(known, items), len(known) - 1)
    matched = (items > 0) & (known[index] == items)
    out[matched, 5] = counts[index[matched]]
    out[matched, 6] = first_index[index[matched]] + 1

    # Types 1–3 are the three most frequent anonymous codes in the first training shard.
    for j, event_type in enumerate((1, 2, 3), start=7):
        event_categories = past_cats[events == event_type]
        if len(event_categories):
            counts = np.bincount(event_categories, minlength=n_categories)
            counts[0] = 0
            out[:, j] = counts[cats] / len(event_categories)


def _semantic_features(out, item_directions, table, indices):
    out.fill(0)
    if not len(indices):
        return
    history, missing = _embedding_rows(table, indices)
    norms = np.linalg.norm(history, axis=1)
    valid = ~missing & (norms > 0)
    history /= np.where(valid, norms, 1)[:, None]
    for j, window in enumerate((8, 32, len(indices))):
        profile = history[:window].sum(axis=0)
        norm = np.linalg.norm(profile)
        if norm > 0:
            out[:, j] = np.einsum("ij,j->i", item_directions, profile / norm)

    recent = history[:32][valid[:32]]
    out[:, 5] = len(recent) / min(32, len(indices))
    if len(recent):
        scores = item_directions @ recent.T
        out[:, 3] = scores.max(axis=1)
        k = min(3, len(recent))
        out[:, 4] = np.partition(scores, len(recent) - k, axis=1)[:, -k:].mean(axis=1)


def _context_features(out, base, categories):
    size = len(base)
    out[:, 0] = size
    cats = np.maximum(categories, 0)
    counts = np.bincount(cats)
    counts[0] = 0
    out[:, 1] = counts[cats] / size
    for j, index in enumerate(_CONTEXT_INDICES):
        values = base[:, index]
        ordered = np.sort(values)
        # Midranks keep identical values tied regardless of candidate order.
        left = np.searchsorted(ordered, values, side="left")
        right = np.searchsorted(ordered, values, side="right")
        out[:, 2 + j] = (left + right - 1) / (2 * max(size - 1, 1))
        out[:, 2 + len(_RELATIVE) + j] = values - values.mean(dtype=np.float64)


def build_features(batch, embeddings, variant="context", *, include_history_types=False):
    """Return a float32 candidate-by-feature matrix and its column names.

    Each row group in the result corresponds to one input feed. The category_id
    column stores exact integer codes. Pass it as categorical when creating a
    CatBoost pool. Item embedding indices belong to the current split.
    """
    names = feature_names(variant, include_history_types=include_history_types)
    data = {k: _ragged(batch[k]) for k in required_columns(
        variant, include_history_types=include_history_types)}
    offsets, indices = data["item_id__embedding_idx"]
    matrix = np.empty((int(offsets[-1]), len(names)), dtype=np.float32)
    if include_history_types:
        matrix[:, -len(HISTORY_TYPE_FEATURES):] = np.repeat(
            history_type_shares(batch["history__event_type"]), np.diff(offsets), axis=0)
    for j, key in enumerate(_FLOATS):
        matrix[:, j] = data[key][1]
    categories = data["category_id"][1]
    matrix[:, 8] = categories
    user_offsets, users = data["user_embedding"]
    history_start = len(_BASE)
    semantic_start = history_start + len(_HISTORY)
    context_start = semantic_start + len(_SEMANTIC)

    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        if start == stop:
            continue
        rows = slice(start, stop)
        out = matrix[rows]
        item_vectors, missing = _embedding_rows(embeddings, indices[rows])
        user = users[user_offsets[i]:user_offsets[i + 1]].astype(np.float32)
        dot = np.einsum("ij,j->i", item_vectors, user)
        norms = np.linalg.norm(item_vectors, axis=1)
        denominator = norms * np.linalg.norm(user)
        out[:, 5] = dot
        out[:, 6] = np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 0)
        out[:, 7] = missing
        if variant == "baseline":
            continue

        history_offsets = data["history__item_id"][0]
        hist = slice(history_offsets[i], history_offsets[i + 1])
        _history_features(
            out[:, history_start:semantic_start], data["item_id"][1][rows], categories[rows],
            data["history__item_id"][1][hist], data["history__category_id"][1][hist],
            data["history__event_type"][1][hist],
        )
        if variant == "history":
            continue
        item_vectors /= np.where(norms > 0, norms, 1)[:, None]
        _semantic_features(out[:, semantic_start:context_start], item_vectors, embeddings,
                           data["history__item_id__embedding_idx"][1][hist])
        if variant == "context":
            _context_features(out[:, context_start:context_start + len(_CONTEXT)], out, categories[rows])
    return matrix, names
