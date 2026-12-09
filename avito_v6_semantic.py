"""Learn exposure matched semantic preferences from the train impressions."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from threadpoolctl import threadpool_limits

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_features import _ragged
from avito_final import DEV_END, DEV_START, HOLDOUT_END, write_json
from avito_rank import atomic_output


RUN = Path("runs/v6semantic")
ITEM = "item_id__embedding_idx"
HISTORY = "history__item_id__embedding_idx"
EVENT = "history__event_type"
FEATURES = ["metric_user", "metric_recent_history", "metric_strong_history"]


@njit
def sample_controls(off, pos, label, categories, ids):
    """Pair positives with negatives shown at comparable positions."""
    matches = np.full((len(off) - 1, 6), -1, np.int32)
    for i in range(len(matches)):
        start, end = off[i], off[i + 1]
        count = 0
        for j in range(start, end):
            if not label[j] or ids[j] < 0:
                continue
            best_distance, second_distance = 1000, 1000
            best, second = -1, -1
            for k in range(start, end):
                if label[k] or ids[k] < 0:
                    continue
                distance = abs(int(pos[k]) - int(pos[j])) + (0 if categories[j] == categories[k] else 12)
                if distance < best_distance:
                    second, second_distance = best, best_distance
                    best, best_distance = k, distance
                elif distance < second_distance:
                    second, second_distance = k, distance
            if second >= 0:
                matches[i, count] = ids[j]
                matches[i, count + 1] = ids[best]
                matches[i, count + 2] = ids[second]
                count += 3
                if count == matches.shape[1]:
                    break
    return matches


@njit
def sample_history(off, ids, events):
    recent = np.full((len(off) - 1, 12), -1, np.int32)
    strong = np.full_like(recent, -1)
    for i in range(len(recent)):
        nr, ns, last = 0, 0, -1
        for j in range(off[i], min(off[i + 1], off[i] + 64)):
            item = ids[j]
            if item < 0 or last == item:
                continue
            last = item
            if nr < recent.shape[1]:
                recent[i, nr] = item
                nr += 1
            if ns < strong.shape[1] and events[j] >= 2:
                strong[i, ns] = item
                ns += 1
    return recent, strong


def unit(values):
    values = values.astype(np.float32, copy=False)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1.e-6)


def gather(bank, indices):
    known = indices >= 0
    # Read each referenced embedding once in forward file order.
    ids, inverse = np.unique(indices[known], return_inverse=True)
    output = np.zeros((*indices.shape, 128), np.float32)
    output[known] = unit(bank[ids])[inverse]
    return output


def context_indices(table):
    offsets, history = _ragged(table[HISTORY])
    recent, strong = sample_history(offsets, history, _ragged(table[EVENT])[1])
    return np.stack([recent, strong], axis=1)


def contexts(user_vectors, indices, bank):
    profile = gather(bank, indices)
    weights = np.exp2(-np.arange(indices.shape[2], dtype=np.float32) / 5)
    profile = unit((profile * weights[None, None, :, None]).sum(axis=2))
    users = unit(user_vectors.reshape(-1, 128))
    return np.concatenate([users[:, None, :], profile], axis=1)


def fit(data, run, budget):
    bank = data.embeddings("train")
    available = data.shards("train")
    picked = np.sort(np.random.default_rng(3141).choice(len(available), budget, replace=False))
    columns = [ITEM, HISTORY, EVENT, "user_embedding", "pos", "target", "category_id"]
    cross = np.zeros((3, 128, 128), np.float64)
    context_cov = np.zeros_like(cross)
    candidate_cov = np.zeros((128, 128), np.float64)
    training = []
    for i, (_, table) in enumerate(data.iter_shards("train", columns, [available[j] for j in picked]), 1):
        off, indices = _ragged(table[ITEM])
        pos, label, category = [_ragged(table[name])[1] for name in ("pos", "target", "category_id")]
        matched = sample_controls(off, pos, label, category, indices)
        keep = matched[:, 0] >= 0
        table = table.filter(pa.array(keep))
        training.append((matched[keep], context_indices(table),
                         _ragged(table["user_embedding"])[1].reshape(-1, 128)))
        if i % 16 == 0:
            print(f"Matched train impressions in {i}/{budget} shards", flush=True)

    selections = []
    for matched, history, _ in training:
        selections.append(pa.table({
            ITEM: pa.FixedSizeListArray.from_arrays(matched.ravel(), matched.shape[1]),
            HISTORY: pa.FixedSizeListArray.from_arrays(history.ravel(), history.shape[1] * history.shape[2]),
        }))
    bank = compact_embeddings(bank, selections)
    del selections
    seen = 0
    for i, (matched, history, users) in enumerate(training, 1):
        for start in range(0, len(matched), 768):
            stop = start + 768
            context = contexts(users[start:stop], history[start:stop], bank)
            index = matched[start:stop]
            pair = gather(bank, index).reshape(-1, 2, 3, 128)
            residual = pair[:, :, 0] - pair[:, :, 1:].mean(axis=2)
            present = (index[:, ::3] >= 0).sum(axis=1)
            residual = residual.sum(axis=1) / present[:, None]
            noisy_candidates = pair.reshape(-1, 128)
            candidate_cov += noisy_candidates.T @ noisy_candidates
            for j in range(len(cross)):
                context_cov[j] += context[:, j].T @ context[:, j]
                cross[j] += context[:, j].T @ residual
            seen += len(context)
        if i % 8 == 0:
            print(f"Semantic training: {i}/{budget} shards, {seen:,} matched feeds", flush=True)
    if not seen:
        raise ValueError("No matched training impressions")
    matrices = []
    for cov, signal in zip(context_cov, cross):
        # Ridge whitening reduces the influence of the dominant embedding directions.
        def whiten(covariance):
            vals, vec = np.linalg.eigh(covariance / max(1., np.trace(covariance) / len(covariance)))
            return (vec / np.sqrt(np.maximum(vals, 0.) + .5)) @ vec.T

        matrix = whiten(cov) @ signal @ whiten(candidate_cov)
        matrices.append(matrix / max(np.linalg.norm(matrix), 1.e-8))
    with atomic_output(run / "metric.npz") as path, path.open("wb") as sink:
        np.savez(sink, matrices=np.asarray(matrices, dtype=np.float32))
    write_json(run / "metric.json", {"train_shards": budget, "matched_train_feeds": seen})


def export(data, run, period):
    with np.load(run / "metric.npz") as stored:
        matrices = stored["matrices"]
    split = "test" if period == "test" else "val"
    bank = np.asarray(data.embeddings(split)).copy()
    start, stop = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    columns = ["feed_id", "timestamp", "item_id", ITEM, HISTORY, EVENT, "user_embedding"]
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()),
                        *[(name, pa.float32()) for name in FEATURES]])
    rows = 0
    with atomic_output(run / f"{period}_metric.parquet") as path:
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for _, table in data.iter_shards(split, columns):
                if split == "val":
                    timestamps = table["timestamp"].to_numpy()
                    table = table.filter(pa.array((timestamps >= start) & (timestamps < stop)))
                for offset in range(0, len(table), 384):
                    batch = table.slice(offset, 384)
                    off, indices = _ragged(batch[ITEM])
                    lengths = np.diff(off)
                    candidates = gather(bank, indices)
                    context = contexts(_ragged(batch["user_embedding"])[1], context_indices(batch), bank)
                    users = np.einsum("nki,kij->nkj", context, matrices)
                    values = np.empty((len(indices), len(FEATURES)), np.float32)
                    for j in range(len(FEATURES)):
                        values[:, j] = np.einsum("ij,ij->i", candidates, np.repeat(users[:, j], lengths, axis=0))
                    keys = np.repeat(batch["feed_id"].to_numpy(), lengths)
                    writer.write_table(pa.Table.from_arrays(
                        [keys, _ragged(batch["item_id"])[1], *values.T], schema=schema
                    ))
                    rows += len(indices)
    print(f"Semantic {period}: {rows:,} candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "dev", "holdout", "test"])
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(2)
    with threadpool_limits(limits=4 if args.command == "train" else 1):
        data = CompetitionData()
        if args.command == "train":
            fit(data, args.run, args.shards)
        else:
            export(data, args.run, args.command)


if __name__ == "__main__":
    main()
