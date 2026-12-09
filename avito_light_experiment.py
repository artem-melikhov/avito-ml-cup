"""One 66-feature CatBoost fit against the verified saved 51-feature baseline."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
from threadpoolctl import threadpool_limits

from avito_catboost_als import fit_one
from avito_eval import paired_bootstrap, per_feed_ndcg
from avito_item_knn import publish, sha256, write_json
from avito_light_features import CATEGORY_FEATURES, COMPETITION_FEATURES, NEW_FEATURES, SHIFT_FEATURES, add_light_features
from avito_rank import CUTOFF, META, summarize
from avito_train_selected import FEATURES, PARAMETERS


KEYS = ['feed_id', 'item_id']
NAMES = FEATURES + NEW_FEATURES


def compare(reference: pl.DataFrame, candidate: pl.DataFrame) -> dict:
    """Score paired predictions after enforcing exact candidate metadata equality."""
    if not reference.drop('score').equals(candidate.drop('score')):
        raise ValueError('Prediction metadata or row order differ')
    result = {}
    for part, condition in [('dev', pl.col('timestamp') < CUTOFF),
                            ('holdout', pl.col('timestamp') >= CUTOFF), ('all_val', pl.lit(True))]:
        before, after = reference.filter(condition), candidate.filter(condition)
        result[part] = {'baseline': summarize(before)['all'], 'light': summarize(after)['all'],
                        'paired_bootstrap': paired_bootstrap(
                            per_feed_ndcg(before['feed_id'], before['target'], before['score']),
                            per_feed_ndcg(after['feed_id'], after['target'], after['score']),
                            before.select('feed_id', 'user_id').unique('feed_id'), n_boot=1000, seed=666)}
    return result


def run(args: argparse.Namespace) -> None:
    """Reuse identical cached training rows and train exactly one new model."""
    started = time.monotonic()
    source = json.loads((args.source / 'manifest.json').read_text())
    baseline = json.loads((args.reference / 'metrics.json').read_text())
    if source['status'] != 'complete' or source['train_feeds'] != 32256 or source['train_rows'] != 2510039:
        raise ValueError('Expected original complete 32,256-feed caches')
    if baseline['features'] != FEATURES or baseline['parameters'] != PARAMETERS:
        raise ValueError('Baseline features or parameters changed')
    selected_path = args.source / 'catboost_feeds.parquet'
    if sha256(selected_path) != source['selection_sha256'] or baseline['selection_sha256'] != source['selection_sha256']:
        raise ValueError('Baseline and source feed selections differ')
    for info in source['datasets'].values():
        if sha256(args.source / info['file']) != info['sha256']:
            raise ValueError('Source cache checksum mismatch')
    for filename, key in [('model.cbm', 'model_sha256'), ('val_scores.parquet', 'scores_sha256')]:
        if sha256(args.reference / filename) != baseline[key]:
            raise ValueError('Saved baseline checksum mismatch')
    training = pl.read_parquet(args.source / 'train.parquet', columns=META + ['target'] + FEATURES)
    validation = pl.read_parquet(args.source / 'val.parquet', columns=META + ['target'] + FEATURES)
    selected = pl.read_parquet(selected_path)
    expected = selected.select('feed_id', pl.col('candidate_count').alias('len')).sort('feed_id')
    if len(selected) != 32256 or len(training) != source['train_rows'] or not training.group_by(
            'feed_id').len().sort('feed_id').equals(expected):
        raise ValueError('Training candidates differ from frozen selection')
    if validation.filter(pl.col('timestamp') < CUTOFF)['feed_id'].n_unique() != 7543 or validation.filter(
            pl.col('timestamp') >= CUTOFF)['feed_id'].n_unique() != 6880:
        raise ValueError('Validation periods changed')
    reference = pl.read_parquet(args.reference / 'val_scores.parquet')
    if not validation.select(META + ['target']).equals(reference.drop('score')):
        raise ValueError('Baseline predictions do not match cached validation metadata')
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(selected_path, args.output / 'catboost_feeds.parquet')
    manifest = {'status': 'preparing', 'train_feeds': 32256, 'train_rows': source['train_rows'],
                'selection_sha256': source['selection_sha256'], 'parameters': PARAMETERS,
                'features': NAMES, 'new_blocks': {'within_category': CATEGORY_FEATURES,
                                                 'history_competition': COMPETITION_FEATURES,
                                                 'interest_shift': SHIFT_FEATURES},
                'reference': str(args.reference), 'reference_scores_sha256': baseline['scores_sha256'],
                'reference_metrics_sha256': sha256(args.reference / 'metrics.json'),
                'source_manifest_sha256': sha256(args.source / 'manifest.json'),
                'code_sha256': {name: sha256(Path(name)) for name in ['avito_light_features.py',
                    'avito_light_experiment.py', 'avito_catboost_als.py', 'avito_train_selected.py',
                    'avito_rank.py', 'avito_eval.py']},
                'policy': 'Existing candidate inputs only; window groups are feed or feed/category. Ties use midranks; singleton percentile=0.5, delta=0. No target aggregates or new learned auxiliary models.',
                'validation_policy': 'Same early-val stopping as saved baseline. Late val has been inspected in previous experiments.'}
    write_json(args.output / 'manifest.json', manifest)
    enriched = []
    for part, frame in [('train', training), ('val', validation)]:
        augmented = add_light_features(frame)
        if not augmented.select(frame.columns).equals(frame):
            raise ValueError('An existing feature or candidate changed')
        feature_path = args.output / f'{part}_features.parquet'
        with publish(feature_path) as temporary:
            augmented.select(KEYS + NEW_FEATURES).write_parquet(temporary, compression='zstd')
        manifest[f'{part}_features_sha256'] = sha256(feature_path)
        enriched.append(augmented)
    manifest.update(status='training', preparation_seconds=round(time.monotonic() - started, 2))
    write_json(args.output / 'manifest.json', manifest, overwrite=True)
    report = fit_one(args.output / 'light_66', NAMES, enriched[0], enriched[1], manifest)
    candidate = pl.read_parquet(args.output / 'light_66/val_scores.parquet')
    comparison = compare(reference, candidate)
    write_json(args.output / 'comparison.json', comparison)
    lines = ['# Первые три блока лёгких признаков: один CatBoost', '',
             '32 256 прежних лент / 2 510 039 кандидатов. База — 51 признак, новая модель — 66.',
             'Добавлены 8 сравнений внутри категории, 4 относительных признака сходства с историей и 3 разницы недавнего и общего интереса.',
             'Базовая модель переиспользована с проверкой параметров, отбора лент и контрольных сумм. Обучена только одна новая модель.',
             'Признаки рассчитаны без меток по готовому кэшу, исходные столбцы не изменены. Число деревьев выбирается по ранней val; поздняя val уже просматривалась раньше.', '',
             '| Проверка | База (51) | Три блока (66) | Δ NDCG | 95% интервал |',
             '|---|---:|---:|---:|---:|']
    for part, values in comparison.items():
        ci = values['paired_bootstrap']
        lines.append(f"| {part} | {values['baseline']['ndcg']:.9f} | {values['light']['ndcg']:.9f} | {ci['mean_delta']:+.9f} | [{ci['ci_low']:+.9f}; {ci['ci_high']:+.9f}] |")
    manifest.update(status='complete', seconds=round(time.monotonic() - started, 2), trees=report['trees'])
    lines.extend(['', f"Деревьев: {report['trees']}. Время запуска: {manifest['seconds']:.1f} с.", ''])
    with publish(args.output / 'REPORT.md') as temporary:
        temporary.write_text('\n'.join(lines))
    write_json(args.output / 'manifest.json', manifest, overwrite=True)
    print(json.dumps({'stage': 'complete', 'comparison': comparison, 'seconds': manifest['seconds']}), flush=True)


def main() -> None:
    """Run the controlled light-feature experiment in a new artifact directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/catboost_32256_54'))
    parser.add_argument('--reference', type=Path, default=Path('runs/catboost_32256_time/baseline_51'))
    parser.add_argument('--output', type=Path, default=Path('runs/catboost_32256_light3'))
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
