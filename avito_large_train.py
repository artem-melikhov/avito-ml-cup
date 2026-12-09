"""Server run: nested 262144 feeds, exact frozen 66 features, quantized CPU CatBoost."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool
from threadpoolctl import threadpool_limits

from avito_catboost_current import PARAMETERS, DEFAULT_REFERENCE
from avito_data import CompetitionData
from avito_features import build_features, history_type_shares, _ragged, required_columns
from avito_item_knn import FEATURE_NAMES as KNN_FEATURES, ItemKNNIndex, features_for_table, publish, query_tables, sha256, write_json
from avito_large_data import select_stage, profiles_stage, requests_stage, count_stage
from avito_light_experiment import NAMES, compare
from avito_light_features import NEW_FEATURES, add_light_features
from avito_rank import META, CUTOFF, make_pool, labeled_predictions, summarize
from avito_train_selected import FEATURES, FrozenPriors, fit_frozen_priors


MARKERS = {'select': 'selection.json', 'profiles': 'profiles.json', 'requests': 'requests.json',
           'count': 'knn.json', 'priors': 'priors.json', 'features': 'features.json',
           'merge': 'merge.json', 'quantize': 'quantize.json', 'train': 'training.json', 'compare': 'comparison.json'}


def record(path: Path, value: dict) -> None:
    write_json(path, value, overwrite=path.exists())


def archive_fingerprint(path: Path) -> str:
    with ZipFile(path) as archive:
        members = [(x.filename, x.CRC, x.file_size, x.compress_size) for x in archive.infolist()
                   if '/impressions/' in x.filename and x.filename.endswith('.parquet')]
    return hashlib.sha256(json.dumps(sorted(members), separators=(',', ':')).encode()).hexdigest()


def bind_protocol(run: Path, config: dict) -> None:
    path = run / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError('Resume recipe/code identity changed; inspect completed stages first')
    else:record(path, config)


def verify_stage(run: Path, stage: str) -> None:
    value = json.loads((run / MARKERS[stage]).read_text())
    files = {
        'select': [('catboost_feeds.parquet', 'selection_sha256'), ('early_latest.parquet', 'early_latest_sha256')],
        'profiles': [('profiles.npy', 'profile_sha256'), ('support.npy', 'support_sha256')],
        'requests': [('requested_pairs.npy', 'sha256'), ('roles.npy', 'roles_sha256')],
        'count': [('index.npz', 'index_sha256')], 'priors': [('early_prior.npz', 'sha256')],
        'merge': [('train.tsv', 'sha256'), ('columns.cd', 'columns_sha256')],
        'quantize': [('train.quantized', 'pool_sha256'), ('borders.tsv', 'borders_sha256')],
        'train': [('model.cbm', 'model_sha256'), ('val_scores.parquet', 'scores_sha256')],
    }.get(stage, [])
    if stage == 'features':
        files = [(info['file'], info['sha256']) for info in value['files']]
    else:files = [(name, value[key]) for name, key in files]
    for name, expected in files:
        if sha256(run / name) != expected:
            raise ValueError(f'Completed {stage} artifact changed: {name}')


def priors_stage(args) -> dict:
    wanted = []
    data = CompetitionData(args.archive)
    for part in ['catboost', 'val', 'test']:
        for table in query_tables(data, args.run, part, ['feed_id', 'item_id']):
            wanted.append(np.unique(_ragged(table['item_id'])[1]))
    ids = np.unique(np.concatenate(wanted));ids = ids[ids > 0]
    prior = fit_frozen_priors(data, ids, json.loads((args.run / 'selection.json').read_text())['cutoff'])
    prior.save(args.run / 'early_prior.npz')
    result = {'source_feeds': prior.source_feeds, 'shows': prior.total_shows,
              'positives': prior.total_positives, 'items': len(ids), 'sha256': sha256(args.run / 'early_prior.npz')}
    record(args.run / 'priors.json', result)
    return result


def frame_features(table: pa.Table, bank, index: ItemKNNIndex, prior: FrozenPriors) -> pl.DataFrame:
    matrix, names = build_features(table, bank, 'context', include_history_types=True)
    offsets, items = _ragged(table['item_id']);sizes = np.diff(offsets)
    values = {name: np.repeat(table[name].to_numpy(), sizes) for name in ['feed_id', 'user_id', 'timestamp']}
    values.update(item_id=items, target=_ragged(table['target'])[1])
    values.update({name: matrix[:, column] for column, name in enumerate(names)})
    values['category_id'] = values['category_id'].astype(np.int16)
    base = pl.DataFrame(values)
    categories = base['category_id'].to_numpy()
    scores = prior.score(items, categories)
    from avito_prior import FEATURE_NAMES as PRIOR_NAMES
    base = base.with_columns(*[pl.Series(name, scores[:, column]) for column, name in enumerate(PRIOR_NAMES)])
    knn = pl.from_arrow(features_for_table(table, index))
    # Both helpers preserve complete input-feed/candidate order.
    if not base.select('feed_id', 'item_id').equals(knn.select('feed_id', 'item_id')):
        raise ValueError('itemKNN keys changed')
    base = base.with_columns(*[knn[name] for name in KNN_FEATURES])
    result = add_light_features(base.select(META + ['target'] + FEATURES))
    if any(result[name].null_count() or not result[name].is_finite().all() for name in NAMES):
        raise ValueError('Nonfinite or missing features')
    return result.select(META + ['target'] + NAMES).sort(['feed_id', 'item_id'])


def reuse_reference_features(frame: pl.DataFrame, reference: pl.DataFrame) -> tuple[pl.DataFrame, dict, dict]:
    """Audit recomputation, then retain original cached bytes on the nested baseline feeds.

    One-ULP BLAS differences can split a tied cosine and change its percentile.
    Such differences are accepted only when the corresponding input signal
    changed within the tight scalar tolerance in that same ranking group.
    """
    if not len(reference):return frame, {}, {}
    keys = ['feed_id', 'item_id'];suffix = '__reference'
    joined = frame.join(reference.with_columns(pl.lit(True).alias('_cached')), on=keys,
                        how='left', validate='1:1', maintain_order='left', suffix=suffix)
    overlap = joined.filter(pl.col('_cached').fill_null(False))
    if len(overlap) != len(reference):raise ValueError('Incomplete nested reference keys')
    for name in ['user_id', 'timestamp', 'target']:
        if not overlap[name].equals(overlap[name + suffix]):raise ValueError('Nested metadata changed')
    rebuilt = add_light_features(reference.select(META + ['target'] + FEATURES))
    for name in NEW_FEATURES:
        if not np.allclose(rebuilt[name], reference[name], rtol=2e-6, atol=2e-6):
            raise ValueError('Cached light features are not reproducible from cached inputs')
    roundoff_ranks = {
        'embedding_cosine_feed_percentile': ('embedding_cosine', ['feed_id']),
        'embedding_cosine_category_percentile': ('embedding_cosine', ['feed_id', 'category_id']),
        'hist_cosine_max_32_category_percentile': ('hist_cosine_max_32', ['feed_id', 'category_id']),
        'hist_cosine_max_32_feed_percentile': ('hist_cosine_max_32', ['feed_id']),
        'hist_cosine_top3_mean_32_feed_percentile': ('hist_cosine_top3_mean_32', ['feed_id']),
    }
    maximum = {};counts = {}
    for name in NAMES:
        a, b = overlap[name].to_numpy(), overlap[name + suffix].to_numpy()
        maximum[name] = float(np.max(np.abs(a.astype(np.float64) - b)))
        close = np.isclose(a, b, rtol=2e-6, atol=2e-6)
        if name.startswith('iknn_') and not np.array_equal(a, b):
            raise ValueError(f'Exact historical itemKNN audit failed: {name}')
        if not close.all():
            if name not in roundoff_ranks:raise ValueError(f'Historical scalar audit failed: {name}')
            signal, groups = roundoff_ranks[name]
            size = pl.len().over(groups)
            neutral = .5 if name in NEW_FEATURES else 0.
            midrank = overlap.select(pl.when(size > 1).then(
                (pl.col(signal).rank('average').over(groups) - 1) / (size - 1)
            ).otherwise(neutral).cast(pl.Float32)).to_series().to_numpy()
            if not np.array_equal(a, midrank):
                raise ValueError(f'Current percentile does not match its signal midrank: {name}')
            if not np.allclose(overlap[signal], overlap[signal + suffix], rtol=2e-6, atol=2e-6):
                raise ValueError('Rank differences exceed scalar roundoff')
            changed = overlap.select((pl.col(signal) != pl.col(signal + suffix)).any().over(groups)).to_series().to_numpy()
            if np.any((~close) & (~changed)):raise ValueError(f'Unexplained rank difference: {name}')
            counts[name] = int((~close).sum())
    result = joined.with_columns(*[pl.when(pl.col('_cached').fill_null(False)).then(
        pl.col(name + suffix)).otherwise(pl.col(name)).alias(name) for name in NAMES]).select(frame.columns)
    return result, maximum, counts


def features_stage(args) -> dict:
    index = ItemKNNIndex.load(args.run / 'index.npz')
    prior = FrozenPriors.load(args.run / 'early_prior.npz')
    baseline = pl.read_parquet(args.source / 'train.parquet', columns=META + ['target'] + FEATURES)
    baseline = baseline.join(pl.read_parquet(args.reference.parent / 'train_features.parquet'),
                             on=['feed_id', 'item_id'], validate='1:1', maintain_order='left')
    baseline_ids = baseline['feed_id'].unique()
    data = CompetitionData(args.archive);bank = data.embeddings('train')
    output = args.run / 'feature_chunks';output.mkdir(exist_ok=True)
    columns = list(dict.fromkeys(META + ['target'] + required_columns('context', include_history_types=True)))
    rows = feeds = audited = 0;maximum = {name: 0. for name in NAMES};files = []
    raw_maximum = {name: 0. for name in NAMES};roundoff_counts = {}
    for number, table in enumerate(query_tables(data, args.run, 'catboost', columns)):
        frames = [frame_features(batch, bank, index, prior) for batch in table.to_batches(max_chunksize=128)]
        frame = pl.concat(frames)
        overlap = frame.filter(pl.col('feed_id').is_in(baseline_ids.implode())).sort(['feed_id', 'item_id'])
        expected = baseline.filter(pl.col('feed_id').is_in(overlap['feed_id'].unique().implode())).sort(['feed_id', 'item_id'])
        frame, raw_delta, rank_counts = reuse_reference_features(frame, expected)
        for name, value in raw_delta.items():raw_maximum[name] = max(raw_maximum[name], value)
        for name, value in rank_counts.items():roundoff_counts[name] = roundoff_counts.get(name, 0) + value
        overlap = frame.filter(pl.col('feed_id').is_in(expected['feed_id'].unique().implode())).sort(['feed_id', 'item_id'])
        if not overlap.select(META + ['target']).equals(expected.select(META + ['target'])):
            raise ValueError('Nested baseline metadata changed')
        for name in NAMES:
            a, b = overlap[name].to_numpy(), expected[name].to_numpy()
            if len(a):
                maximum[name] = max(maximum[name], float(np.max(np.abs(a.astype(np.float64) - b))))
                if name.startswith('iknn_'):
                    if not np.array_equal(a, b):
                        raise ValueError(f'Exact historical itemKNN audit failed: {name}')
                elif not np.allclose(a, b, rtol=2e-6, atol=2e-6):
                    raise ValueError(f'Historical feature audit failed: {name}; delta={maximum[name]}')
        audited += len(overlap);rows += len(frame);feeds += len(table)
        path = output / f'part-{number:04d}.parquet'
        with publish(path, overwrite=path.exists()) as temporary:
            frame.write_parquet(temporary, compression='zstd')
        files.append({'file': str(path.relative_to(args.run)), 'sha256': sha256(path), 'rows': len(frame)})
        print(json.dumps({'stage': 'features', 'feeds': feeds, 'rows': rows, 'audited_rows': audited}), flush=True)
    selected = json.loads((args.run / 'selection.json').read_text())
    if feeds != selected['feeds'] or rows != selected['rows'] or audited != len(baseline):
        raise ValueError('Feature coverage or nested-baseline audit incomplete')
    result = {'feeds': feeds, 'rows': rows, 'audited_original_rows': audited,
              'feature_max_abs_delta': maximum, 'files': files, 'recomputed_raw_max_abs_delta': raw_maximum,
              'roundoff_rank_value_counts': roundoff_counts,
              'reference_cache_policy': 'Audit scalars and exact itemKNN; explain percentile drift only by tiny signal changes within the same group; reuse original cached 66 features for all nested baseline rows.'}
    record(args.run / 'features.json', result)
    return result


def merge_stage(args) -> dict:
    features = json.loads((args.run / 'features.json').read_text())
    paths = []
    for info in features['files']:
        path = args.run / info['file']
        if sha256(path) != info['sha256']:
            raise ValueError('A feature chunk changed')
        paths.append(path)
    path = args.run / 'train.tsv'
    with publish(path) as temporary:
        pl.scan_parquet(paths).sort(['feed_id', 'item_id']).select(['feed_id', 'target'] + NAMES).sink_csv(
            temporary, separator='\t', include_header=False, maintain_order=True, engine='streaming')
    lines = ['0\tGroupId', '1\tLabel']
    lines += [f"{column + 2}\t{'Categ' if name == 'category_id' else 'Num'}\t{name}" for column, name in enumerate(NAMES)]
    (args.run / 'columns.cd').write_text('\n'.join(lines) + '\n')
    result = {'file': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size, 'rows': features['rows'],
              'columns_sha256': sha256(args.run / 'columns.cd')}
    record(args.run / 'merge.json', result)
    return result


def quantize_stage(args) -> dict:
    merged = json.loads((args.run / 'merge.json').read_text())
    if sha256(args.run / merged['file']) != merged['sha256']:
        raise ValueError('Training TSV changed')
    pool = Pool(str(args.run / 'train.tsv'), column_description=str(args.run / 'columns.cd'), thread_count=6)
    if pool.num_row() != merged['rows'] or pool.get_feature_names() != NAMES:
        raise ValueError('On-disk Pool rows/features changed')
    pool.quantize(border_count=254, feature_border_type='GreedyLogSum', nan_mode='Min',
                  task_type='CPU', random_seed=666, used_ram_limit='20gb')
    pool.save(str(args.run / 'train.quantized'))
    pool.save_quantization_borders(str(args.run / 'borders.tsv'))
    result = {'rows': pool.num_row(), 'features': pool.num_col(),
              'pool_sha256': sha256(args.run / 'train.quantized'),
              'borders_sha256': sha256(args.run / 'borders.tsv')}
    record(args.run / 'quantize.json', result)
    return result


def validation_frame(args) -> pl.DataFrame:
    base = pl.read_parquet(args.source / 'val.parquet', columns=META + ['target'] + FEATURES)
    auxiliary = pl.read_parquet(args.reference.parent / 'val_features.parquet')
    return base.join(auxiliary, on=['feed_id', 'item_id'], validate='1:1', maintain_order='left')


def train_stage(args) -> dict:
    quantized = json.loads((args.run / 'quantize.json').read_text())
    if sha256(args.run / 'train.quantized') != quantized['pool_sha256']:
        raise ValueError('Quantized training data changed')
    train = Pool('quantized://' + str((args.run / 'train.quantized').resolve()), thread_count=6)
    val = validation_frame(args)
    dev = make_pool(val.filter(pl.col('timestamp') < CUTOFF).to_arrow(), NAMES, labels=True)
    dev.quantize(input_borders=str(args.run / 'borders.tsv'), task_type='CPU')
    snapshot = str((args.run / 'catboost.snapshot').resolve())
    params = {**PARAMETERS, 'allow_writing_files': True, 'train_dir': str(args.run / 'catboost_work')}
    model = CatBoostRanker(**params)
    started = time.monotonic()
    model.fit(train, eval_set=dev, early_stopping_rounds=32, use_best_model=True, verbose=10,
              save_snapshot=True, snapshot_file=snapshot, snapshot_interval=60)
    fit_seconds = time.monotonic() - started
    del train, dev;gc.collect()
    model.save_model(str(args.run / 'model.cbm'))
    predictions = labeled_predictions(val.to_arrow(), model.predict(make_pool(val.to_arrow(), NAMES), thread_count=6))
    predictions.write_parquet(args.run / 'val_scores.parquet')
    metrics = {name: summarize(predictions.filter(condition)) for name, condition in [
        ('dev', pl.col('timestamp') < CUTOFF), ('holdout', pl.col('timestamp') >= CUTOFF), ('all_val', pl.lit(True))]}
    curve = model.get_evals_result();record(args.run / 'training_curve.json', curve)
    importance = model.get_feature_importance(type='PredictionValuesChange', thread_count=6)
    record(args.run / 'feature_importance.json', dict(zip(NAMES, importance.tolist())))
    result = {'features': NAMES, 'parameters': PARAMETERS, 'runtime_parameters': params,
              'trees': model.tree_count_, 'best_iteration': model.get_best_iteration(),
              'resolved_parameters': model.get_all_params(), 'fit_seconds': fit_seconds,
              'model_sha256': sha256(args.run / 'model.cbm'), 'scores_sha256': sha256(args.run / 'val_scores.parquet'),
              'metrics': metrics, 'train_rows': quantized['rows'], 'train_feeds': args.feeds}
    record(args.run / 'training.json', result)
    print(json.dumps({'stage': 'trained', **result}), flush=True)
    return result


def compare_stage(args) -> dict:
    old = pl.read_parquet(args.reference / 'val_scores.parquet')
    new = pl.read_parquet(args.run / 'val_scores.parquet')
    result = compare(old, new)
    for part in result.values():part['large'] = part.pop('light')
    record(args.run / 'comparison.json', result)
    lines = ['# QuerySoftMax: 262144 против 32256 лент', '',
             'Те же 66 признаков и ранний временной источник статистик; расширенная выборка включает все прежние ленты.', '',
             '| Период | База 32256 | Расширенная модель | Δ NDCG | 95% интервал |', '|---|---:|---:|---:|---:|']
    for name, value in result.items():
        b = value['paired_bootstrap']
        lines.append(f"| {name} | {value['baseline']['ndcg']:.6f} | {value['large']['ndcg']:.6f} | {b['mean_delta']:+.6f} | [{b['ci_low']:+.6f}; {b['ci_high']:+.6f}] |")
    lines += ['', 'Float32, полная NDCG, пессимистичные равенства. Парный bootstrap по пользователям: 1000 повторов, seed 666. Поздняя val уже просматривалась в предыдущих опытах.', '']
    (args.run / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'stage': 'comparison_complete', 'comparison': result}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['all', *MARKERS])
    parser.add_argument('--run', type=Path, default=Path('runs/catboost_262144_66'))
    parser.add_argument('--source', type=Path, default=Path('runs/catboost_32256_54'))
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--archive', type=Path, default=Path('competition.zip'))
    parser.add_argument('--feeds', type=int, default=262144)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    source = json.loads((args.source / 'manifest.json').read_text())
    parent = json.loads((Path(source['parent']) / 'manifest.json').read_text())
    if archive_fingerprint(args.archive) != parent['impression_members_fingerprint_sha256']:
        raise ValueError('Archive identity changed')
    baseline = json.loads((args.reference / 'metrics.json').read_text())
    if baseline['features'] != NAMES or baseline['parameters'] != PARAMETERS:
        raise ValueError('Reference is not the accepted 66-feature QuerySoftMax')
    for name, key in [('model.cbm', 'model_sha256'), ('val_scores.parquet', 'scores_sha256')]:
        if sha256(args.reference / name) != baseline[key]:raise ValueError('Reference artifact changed')
    config = {'feeds': args.feeds, 'parameters': PARAMETERS, 'features': NAMES,
                  'source_sha256': sha256(args.source / 'manifest.json'),
                  'reference_sha256': sha256(args.reference / 'metrics.json'),
                  'source_protocol': parent['history'], 'cutoff': source['auxiliary_cutoff'],
                  'code_sha256': {name: sha256(Path(__file__).resolve().with_name(name)) for name in [
                      'avito_large_data.py', 'avito_large_train.py', 'avito_features.py', 'avito_item_knn.py',
                      'avito_light_features.py', 'avito_train_selected.py']},
                  'policy': 'Nested complete feeds; same strictly early priors/itemKNN, first32 latest history plus early positives; exclude anonymous users from collaborative source. No ALS/SASRec/new feature groups. Select trees on early val only. Late val previously inspected.'}
    bind_protocol(args.run, config)
    if (args.run / 'selection.json').exists():
        if json.loads((args.run / 'selection.json').read_text())['feeds'] != args.feeds:
            raise ValueError('Existing selection uses a different feed count')
    if args.stage == 'all':
        started = time.monotonic()
        for info in source['datasets'].values():
            if sha256(args.source / info['file']) != info['sha256']:
                raise ValueError('Frozen source candidate cache changed')
        previous = json.loads((args.reference.parent / 'manifest.json').read_text())
        for part in ['train', 'val']:
            if sha256(args.reference.parent / f'{part}_features.parquet') != previous[f'{part}_features_sha256']:
                raise ValueError('Accepted light feature cache changed')
        for stage, marker in MARKERS.items():
            if (args.run / marker).exists():
                verify_stage(args.run, stage)
                continue
            record(args.run / 'progress.json', {'stage': stage, 'status': 'running'})
            command = [sys.executable, '-u', __file__, stage, '--run', str(args.run), '--source', str(args.source),
                       '--reference', str(args.reference), '--archive', str(args.archive), '--feeds', str(args.feeds)]
            subprocess.run(command, check=True)
        record(args.run / 'progress.json', {'stage': 'complete', 'seconds': time.monotonic() - started})
        return
    if (args.run / MARKERS[args.stage]).exists():raise FileExistsError('Stage already complete')
    dependencies = {'profiles': ['select'], 'requests': ['select', 'profiles'], 'count': ['profiles', 'requests'],
                    'priors': ['select'], 'features': ['select', 'count', 'priors'], 'merge': ['features'],
                    'quantize': ['merge'], 'train': ['quantize'], 'compare': ['train']}
    for dependency in dependencies.get(args.stage, []):verify_stage(args.run, dependency)
    with threadpool_limits(limits=1):
        if args.stage in ['select', 'profiles', 'requests']:
            data = CompetitionData(args.archive)
            if args.stage == 'select':select_stage(data, args.run, args.source, args.feeds)
            elif args.stage == 'profiles':
                result = profiles_stage(data, args.run)
                expected = parent['training_source']
                if (result['unique_user_item_pairs'] != expected['positive_history_unique_pairs_all_items']
                        or result['unique_items'] != expected['positive_history_unique_items_all']):
                    (args.run / 'profiles.json').unlink()
                    raise ValueError('Early collaborative source differs from the frozen protocol')
            else:requests_stage(data, args.run)
        elif args.stage == 'count':count_stage(args.run)
        else:globals()[args.stage + '_stage'](args)


if __name__ == '__main__':main()
