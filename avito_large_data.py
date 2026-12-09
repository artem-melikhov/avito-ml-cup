"""Bounded-memory exact early itemKNN preparation for an expanded CatBoost sample."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit

from avito_data import CompetitionData
from avito_features import _ragged
from avito_item_knn import make_index, publish, query_tables, sha256, write_json


def save_array(path: Path, values: np.ndarray) -> None:
    with publish(path) as temporary, temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)


def select_nested(metadata: pl.DataFrame, baseline: pl.DataFrame, count: int,
                  cutoff: int, seed: int = 666) -> pl.DataFrame:
    """Keep all original feeds and uniformly sample the remaining eligible complete feeds."""
    eligible = metadata.filter(pl.col('timestamp') >= cutoff).sort('feed_id')
    if eligible['feed_id'].n_unique() != len(eligible) or baseline['feed_id'].n_unique() != len(baseline):
        raise ValueError('Duplicate feed metadata')
    kept = eligible.join(baseline.select('feed_id'), on='feed_id', how='semi')
    if len(kept) != len(baseline) or not len(kept) <= count <= len(eligible):
        raise ValueError('Invalid nested training sample')
    remaining = eligible.join(baseline.select('feed_id'), on='feed_id', how='anti').sort('feed_id')
    selected = np.random.default_rng(seed).choice(len(remaining), count - len(kept), replace=False)
    return pl.concat([kept, remaining[selected.tolist()]]).sort(['timestamp', 'feed_id'])


def pack_user_items(users: np.ndarray, items: np.ndarray) -> np.ndarray:
    """Pack positive int32 user/item identifiers, excluding anonymous and unknown IDs."""
    valid = (users > 0) & (items > 0)
    return (users[valid].astype(np.uint64) << np.uint64(32)) | items[valid].astype(np.uint64)


def select_stage(data: CompetitionData, run: Path, source: Path, count: int) -> dict:
    source_manifest = json.loads((source / 'manifest.json').read_text())
    cutoff = source_manifest['auxiliary_cutoff']
    tables = []
    for shard, table in data.iter_shards('train', ['feed_id', 'user_id', 'timestamp', 'item_id']):
        frame = pl.from_arrow(table.select(['feed_id', 'user_id', 'timestamp']))
        frame = frame.with_columns(pl.Series('candidate_count', pc.list_value_length(table['item_id']).to_numpy()),
                                   pl.Series('row_in_shard', np.arange(len(table), dtype=np.int32)),
                                   pl.lit(shard).alias('shard'))
        tables.append(frame)
    metadata = pl.concat(tables)
    baseline = pl.read_parquet(source / 'catboost_feeds.parquet')
    chosen = select_nested(metadata, baseline, count, cutoff)
    latest = (metadata.filter((pl.col('timestamp') < cutoff) & (pl.col('user_id') > 0))
              .sort(['user_id', 'timestamp', 'feed_id']).unique('user_id', keep='last', maintain_order=True))
    chosen.write_parquet(run / 'catboost_feeds.parquet')
    latest.write_parquet(run / 'early_latest.parquet')
    result = {'feeds': len(chosen), 'rows': int(chosen['candidate_count'].sum()),
              'known_early_users': len(latest), 'cutoff': cutoff,
              'eligible_feeds': metadata.filter(pl.col('timestamp') >= cutoff).height,
              'nested_original_feeds': len(baseline), 'selection_sha256': sha256(run / 'catboost_feeds.parquet')}
    result['early_latest_sha256'] = sha256(run / 'early_latest.parquet')
    write_json(run / 'selection.json', result)
    print(json.dumps({'stage': 'selected', **result}), flush=True)
    return result


def profiles_stage(data: CompetitionData, run: Path) -> dict:
    selection = json.loads((run / 'selection.json').read_text())
    latest = pl.read_parquet(run / 'early_latest.parquet')
    locations = {name: set(rows['row_in_shard'].to_list())
                 for (name,), rows in latest.group_by('shard')}
    packed = []
    for number, (shard, table) in enumerate(data.iter_shards('train', [
            'feed_id', 'user_id', 'timestamp', 'item_id', 'target', 'history__item_id']), 1):
        users = table['user_id'].to_numpy()
        early = (table['timestamp'].to_numpy() < selection['cutoff']) & (users > 0)
        rows = sorted(locations.get(shard, set()))
        if rows:
            snapshot = table.take(pa.array(rows))
            history = pc.list_slice(snapshot['history__item_id'], 0, 32)
            offsets, items = _ragged(history)
            packed.append(pack_user_items(np.repeat(snapshot['user_id'].to_numpy(), np.diff(offsets)), items))
        positive = table.filter(pa.array(early))
        offsets, items = _ragged(positive['item_id'])
        labels = _ragged(positive['target'])[1]
        owners = np.repeat(positive['user_id'].to_numpy(), np.diff(offsets))
        packed.append(pack_user_items(owners[labels == 1], items[labels == 1]))
        if number % 64 == 0:
            print(json.dumps({'stage': 'early_profiles', 'shards': number}), flush=True)
    profiles = np.unique(np.concatenate(packed))
    del packed;gc.collect()
    save_array(run / 'profiles.npy', profiles)
    items = (profiles & np.uint64(0xffffffff)).astype(np.int32)
    item_ids, counts = np.unique(items, return_counts=True)
    support = np.zeros(int(item_ids.max()) + 1, dtype=np.uint32)
    support[item_ids] = counts.astype(np.uint32)
    save_array(run / 'support.npy', support)
    result = {'unique_user_item_pairs': len(profiles), 'unique_items': len(item_ids),
              'profile_sha256': sha256(run / 'profiles.npy'), 'support_sha256': sha256(run / 'support.npy')}
    write_json(run / 'profiles.json', result)
    print(json.dumps({'stage': 'profiles_complete', **result}), flush=True)
    return result


@njit(cache=True)
def requested_pairs(offsets, items, history_offsets, histories, support):
    """Canonical supported candidate/history pairs; truncate before seed deduplication."""
    size = 0
    for row in range(len(offsets) - 1):
        for c in range(offsets[row], offsets[row + 1]):
            item = items[c]
            if item <= 0 or item >= len(support) or support[item] == 0:
                continue
            for h in range(history_offsets[row], min(history_offsets[row + 1], history_offsets[row] + 32)):
                seed = histories[h]
                if seed > 0 and seed < len(support) and support[seed] > 0 and item != seed:
                    size += 1
    output = np.empty(size, np.uint64)
    at = 0
    for row in range(len(offsets) - 1):
        for c in range(offsets[row], offsets[row + 1]):
            item = items[c]
            if item <= 0 or item >= len(support) or support[item] == 0:
                continue
            for h in range(history_offsets[row], min(history_offsets[row + 1], history_offsets[row] + 32)):
                seed = histories[h]
                if seed > 0 and seed < len(support) and support[seed] > 0 and item != seed:
                    output[at] = (np.uint64(min(item, seed)) << np.uint64(32)) | np.uint64(max(item, seed))
                    at += 1
    return output


def requests_stage(data: CompetitionData, run: Path) -> dict:
    support = np.load(run / 'support.npy', mmap_mode='r')
    # query roles: candidate=1, history=2, independent of train/val/test.
    roles = np.zeros(len(support), dtype=np.uint8)
    chunks = []
    for part in ['catboost', 'val', 'test']:
        for table in query_tables(data, run, part):
            offsets, items = _ragged(table['item_id'])
            history = pc.list_slice(table['history__item_id'], 0, 32)
            hoff, histories = _ragged(history)
            for values, bit in [(items, 1), (histories, 2)]:
                known = np.unique(values[(values > 0) & (values < len(roles))])
                roles[known] |= bit
            chunks.append(np.unique(requested_pairs(offsets, items, hoff, histories, support)))
        print(json.dumps({'stage': 'requested_pairs', 'part': part}), flush=True)
    requested = np.unique(np.concatenate(chunks))
    save_array(run / 'requested_pairs.npy', requested)
    save_array(run / 'roles.npy', roles)
    result = {'unique_supported_requested_pairs': len(requested), 'sha256': sha256(run / 'requested_pairs.npy'),
              'roles_sha256': sha256(run / 'roles.npy')}
    write_json(run / 'requests.json', result)
    print(json.dumps({'stage': 'requests_complete', **result}), flush=True)
    return result


@njit(cache=True)
def role_pair_count(offsets, items, roles):
    total = 0
    for row in range(len(offsets) - 1):
        candidates = histories = both = 0
        for at in range(offsets[row], offsets[row + 1]):
            role = roles[items[at]]
            candidates += int((role & 1) != 0)
            histories += int((role & 2) != 0)
            both += int(role == 3)
        total += candidates * histories - both * (both + 1) // 2
    return total


@njit(cache=True)
def role_pairs(offsets, items, roles):
    output = np.empty(role_pair_count(offsets, items, roles), np.uint64)
    at = 0
    for row in range(len(offsets) - 1):
        for a in range(offsets[row], offsets[row + 1]):
            left = items[a];lr = roles[left]
            for b in range(a + 1, offsets[row + 1]):
                right = items[b];rr = roles[right]
                if ((lr & 1) and (rr & 2)) or ((lr & 2) and (rr & 1)):
                    output[at] = (np.uint64(left) << np.uint64(32)) | np.uint64(right)
                    at += 1
    return output


def aggregate_counts(keys: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(keys):
        return np.empty(0, np.uint64), np.empty(0, np.uint32)
    order = np.argsort(keys);keys, weights = keys[order], weights[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    return keys[starts], np.add.reduceat(weights, starts, dtype=np.uint64).astype(np.uint32)


def count_stage(run: Path) -> dict:
    profiles = np.load(run / 'profiles.npy', mmap_mode='r')
    roles = np.load(run / 'roles.npy', mmap_mode='r')
    items = (profiles & np.uint64(0xffffffff)).astype(np.int32)
    wanted = roles[items] > 0
    profiles = np.asarray(profiles[wanted])
    users = (profiles >> np.uint64(32)).astype(np.int32)
    items = (profiles & np.uint64(0xffffffff)).astype(np.int32)
    del profiles, wanted;gc.collect()
    offsets = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)].astype(np.int64)
    del users
    requested = np.load(run / 'requested_pairs.npy', mmap_mode='r')
    keys, weights = [], []
    first = 0
    while first < len(offsets) - 1:
        stop = min(first + 32768, len(offsets) - 1)
        while role_pair_count(offsets[first:stop + 1] - offsets[first], items[offsets[first]:offsets[stop]], roles) > 32000000:
            if stop - first == 1:
                raise MemoryError('One source profile exceeds the pair buffer budget')
            stop = first + (stop - first) // 2
        part = role_pairs(offsets[first:stop + 1] - offsets[first], items[offsets[first]:offsets[stop]], roles)
        unique, counts = np.unique(part, return_counts=True)
        address = np.searchsorted(requested, unique)
        valid = address < len(requested)
        valid[valid] &= requested[address[valid]] == unique[valid]
        keys.append(unique[valid]);weights.append(counts[valid].astype(np.uint32))
        first = stop
        print(json.dumps({'stage': 'cointeractions', 'users': first, 'total_users': len(offsets) - 1}), flush=True)
    unique, counts = aggregate_counts(np.concatenate(keys), np.concatenate(weights))
    support = np.load(run / 'support.npy', mmap_mode='r')
    ids = np.flatnonzero((roles > 0) & (support > 0)).astype(np.int32)
    index = make_index(ids, support[ids], (unique >> np.uint64(32)).astype(np.int32),
                       (unique & np.uint64(0xffffffff)).astype(np.int32), counts)
    index.save(run / 'index.npz')
    result = {'nonzero_pairs': len(unique), 'supported_query_items': len(ids),
              'index_sha256': sha256(run / 'index.npz'), 'index_bytes': (run / 'index.npz').stat().st_size}
    write_json(run / 'knn.json', result)
    print(json.dumps({'stage': 'knn_complete', **result}), flush=True)
    return result
