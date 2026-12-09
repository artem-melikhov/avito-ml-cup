"""Learn item vectors from a train-only graph of user actions."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_features import _ragged
from avito_final import DEV_END, DEV_START, HOLDOUT_END, write_json
from avito_rank import atomic_output


RUN = Path("runs/v6graph")
HISTORY = "history__item_id"
EVENT = "history__event_type"
WIDTH = 64
WINDOW = 4
DIMENSIONS = 48


@njit
def recent_sequences(history, offsets, items, item_offsets, labels):
    """Keep a recent prefix and put observed positive actions at its front."""
    result = np.zeros((len(offsets) - 1, WIDTH), dtype=np.int32)
    for i in range(len(result)):
        used = 0
        for j in range(item_offsets[i], item_offsets[i + 1]):
            if labels[j] and items[j] > 0 and used < 3:
                result[i, used] = items[j]
                used += 1
        for j in range(offsets[i], offsets[i + 1]):
            item = history[j]
            if item <= 0 or (used and result[i, used - 1] == item):
                continue
            result[i, used] = item
            used += 1
            if used == WIDTH:
                break
    return result


def one_snapshot(sequences, users, times):
    """A known user's overlapping histories contribute once."""
    known = np.flatnonzero(users > 0)
    order = known[np.lexsort((times[known], users[known]))]
    last = np.ones(len(order), dtype=bool)
    last[:-1] = users[order[:-1]] != users[order[1:]]
    selected = np.sort(np.concatenate([order[last], np.flatnonzero(users <= 0)]))
    return sequences[selected]


def collect(data, shard_count):
    shards = data.shards("train")
    if shard_count:
        chosen = np.sort(np.random.default_rng(926).choice(len(shards), shard_count, replace=False))
        shards = [shards[i] for i in chosen]
    packed, users, times = [], [], []
    columns = ["user_id", "timestamp", HISTORY, "item_id", "target"]
    for i, (_, table) in enumerate(data.iter_shards("train", columns, shards), 1):
        offsets, history = _ragged(table[HISTORY])
        item_offsets, items = _ragged(table["item_id"])
        labels = _ragged(table["target"])[1]
        packed.append(recent_sequences(history, offsets, items, item_offsets, labels))
        users.append(table["user_id"].to_numpy())
        times.append(table["timestamp"].to_numpy())
        if i % 64 == 0:
            print(f"Read {i}/{len(shards)} train shards", flush=True)
    sessions = np.concatenate(packed)
    del packed
    return one_snapshot(sessions, np.concatenate(users), np.concatenate(times)), len(shards)


@njit
def counts(sequences, max_id):
    count = np.zeros(max_id + 1, dtype=np.int32)
    for session in sequences:
        for item in session:
            if item:
                count[item] += 1
    return count


@njit
def encode_in_place(sequences, lookup):
    for i in range(len(sequences)):
        for j in range(sequences.shape[1]):
            sequences[i, j] = lookup[sequences[i, j]]


@njit
def graph_edges(sequences):
    total = 0
    for session in sequences:
        for i, a in enumerate(session):
            if a:
                for j in range(i + 1, min(len(session), i + WINDOW + 1)):
                    b = session[j]
                    if b and b != a:
                        total += 1
    left = np.empty(total, dtype=np.int32)
    right = np.empty(total, dtype=np.int32)
    weight = np.empty(total, dtype=np.float32)
    k = 0
    for session in sequences:
        for i, a in enumerate(session):
            if a:
                for j in range(i + 1, min(len(session), i + WINDOW + 1)):
                    b = session[j]
                    if b and b != a:
                        left[k] = a - 1
                        right[k] = b - 1
                        weight[k] = 1 / (j - i)
                        k += 1
    return left, right, weight


@njit
def weight_edges(values, indices, offsets, degree, expected_scale):
    for u in range(len(degree)):
        for k in range(offsets[u], offsets[u + 1]):
            v = indices[k]
            count = values[k]
            expected = degree[u] * degree[v] * expected_scale
            # Shrink links observed in only one sequence.
            values[k] = max(0., np.log((count + 0.25) / (expected + 0.25))) * count / (count + 2)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-8)


def build(data, run, shard_count, vocab):
    sequences, shards = collect(data, shard_count)
    sessions = len(sequences)
    max_id = int(sequences.max())
    frequency = counts(sequences, max_id)
    items = np.flatnonzero(frequency >= 3)
    if len(items) > vocab:
        highest = np.argpartition(frequency[items], -vocab)[-vocab:]
        items = np.sort(items[highest])
    support = frequency[items]
    del frequency
    if len(items) <= DIMENSIONS:
        raise ValueError("Training sample has too few distinct graph items")
    lookup = np.zeros(max_id + 1, dtype=np.int32)
    lookup[items] = np.arange(1, len(items) + 1, dtype=np.int32)
    encode_in_place(sequences, lookup)
    del lookup
    left, right, weight = graph_edges(sequences)
    del sequences
    print(f"Graph: {sessions:,} user histories, {len(items):,} items, {len(left):,} transitions", flush=True)
    graph = sparse.coo_matrix((weight, (left, right)), shape=(len(items), len(items))).tocsr()
    del left, right, weight
    graph = (graph + graph.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    weight_edges(graph.data, graph.indices, graph.indptr, degree, 1 / float(degree.sum()))
    graph.eliminate_zeros()
    print(f"Factorizing {graph.nnz:,} weighted edges", flush=True)
    u, singular, _ = randomized_svd(graph, n_components=DIMENSIONS, n_iter=2,
                                    n_oversamples=12, random_state=926)
    vectors = normalize(u * np.sqrt(singular)).astype(np.float32)
    vectors[degree == 0] = 0
    with atomic_output(run / "graph.npz") as path, path.open("wb") as stream:
        np.savez(stream, items=items.astype(np.int32), support=support, vectors=vectors)
    write_json(run / "graph.json", {
        "training_shards": shards, "user_histories": sessions, "items": len(items),
        "weighted_edges": graph.nnz, "dimensions": DIMENSIONS, "window": WINDOW,
    })


def addresses(ids, items):
    loc = np.searchsorted(items, ids)
    safe = loc.clip(max=len(items) - 1)
    return np.where((loc < len(items)) & (items[safe] == ids), loc + 1, 0)


FEATURES = (
    "graph_support", "graph_history_coverage", "graph_max", "graph_max_recent", "graph_top3",
    "graph_profile", "graph_vote", "graph_nonview_max", "graph_max_same_category",
)


def session_features(candidates, past, event, category, past_category, vectors, support):
    out = np.zeros((len(candidates), len(FEATURES)), dtype=np.float32)
    available = support[candidates] > 0
    out[:, 0] = np.log1p(support[candidates])
    valid = support[past] > 0
    if not valid.any() or not available.any():
        return out
    age = np.flatnonzero(valid)
    past, event, past_category = past[valid], event[valid], past_category[valid]
    # A repeat is already represented elsewhere in v5.
    different = candidates[:, None] != past
    similarities = vectors[candidates] @ vectors[past].T
    masked = np.where(different, similarities, -1.)
    out[:, 1] = valid.mean()
    out[:, 2] = masked.max(axis=1).clip(0)
    recent = age < 16
    if recent.any():
        out[:, 3] = masked[:, recent].max(axis=1).clip(0)
    k = min(3, len(age))
    out[:, 4] = np.partition(masked.clip(0), -k, axis=1)[:, -k:].mean(axis=1)
    decay = np.exp2(-age / 24).astype(np.float32)
    out[:, 5] = (similarities * different) @ decay / decay.sum()
    compare = (available[:, None] & different)
    vote = np.exp(8 * (similarities - np.where(compare, similarities, -1.).max(axis=0))) * compare
    vote /= np.maximum(vote.sum(axis=0), 1.e-8)
    out[:, 6] = np.log1p(available.sum() * (vote @ decay) / decay.sum())
    nonview = event >= 2
    if nonview.any():
        out[:, 7] = masked[:, nonview].max(axis=1).clip(0)
    same_category = category[:, None] == past_category
    out[:, 8] = np.where(same_category, masked, -1.).max(axis=1).clip(0)
    out[~available, 1:] = 0
    return out


def features(data, run, period):
    with np.load(run / "graph.npz") as graph:
        items = graph["items"]
        vectors = np.pad(graph["vectors"], [(1, 0), (0, 0)])
        support = np.r_[0, graph["support"]]
    source = "test" if period == "test" else "val"
    start, stop = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    columns = ["feed_id", "timestamp", "item_id", HISTORY, EVENT, "category_id", "history__category_id"]
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()),
                        *[(name, pa.float32()) for name in FEATURES]])
    rows = matched = 0
    with atomic_output(run / f"{period}_graph.parquet") as path:
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for _, table in data.iter_shards(source, columns):
                if source == "val":
                    stamp = table["timestamp"].to_numpy()
                    table = table.filter(pa.array((stamp >= start) & (stamp < stop)))
                if not len(table):
                    continue
                off, candidates = _ragged(table["item_id"])
                hoff, history = _ragged(table[HISTORY])
                category = _ragged(table["category_id"])[1]
                past_category = _ragged(table["history__category_id"])[1]
                event = _ragged(table[EVENT])[1]
                candidate_ids, history_ids = addresses(candidates, items), addresses(history, items)
                matrix = np.empty((len(candidates), len(FEATURES)), dtype=np.float32)
                for i in range(len(table)):
                    c, h = slice(off[i], off[i + 1]), slice(hoff[i], hoff[i + 1])
                    matrix[c] = session_features(candidate_ids[c], history_ids[h], event[h], category[c],
                                                 past_category[h], vectors, support)
                keys = np.repeat(table["feed_id"].to_numpy(), np.diff(off))
                writer.write_table(pa.Table.from_arrays([keys, candidates, *matrix.T], schema=schema))
                rows += len(candidates)
                matched += int(np.count_nonzero(matrix[:, 0]))
    print(f"{period}: {rows:,} candidates, graph coverage {matched / rows:.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "dev", "holdout", "test"])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--shards", type=int, default=0)
    parser.add_argument("--vocab", type=int, default=450_000)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(2)
    with threadpool_limits(limits=4 if args.command == "build" else 1):
        data = CompetitionData()
        if args.command == "build":
            build(data, args.run, args.shards, args.vocab)
        else:
            features(data, args.run, args.command)


if __name__ == "__main__":
    main()
