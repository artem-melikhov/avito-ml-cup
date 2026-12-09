"""Current 66-feature CatBoost recipe: QuerySoftMax, selected on the 32256-feed comparison."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
from threadpoolctl import threadpool_limits

from avito_item_knn import sha256, write_json
from avito_light_experiment import NAMES as FEATURES, compare
from avito_loss_experiment import attach_light, fit_variant, validate_whole_feeds
from avito_rank import CUTOFF, META, make_pool
from avito_train_selected import FEATURES as ORIGINAL_FEATURES, PARAMETERS as HISTORICAL_PARAMETERS


PARAMETERS = dict(HISTORICAL_PARAMETERS)
DEFAULT_RUN = Path('runs/catboost_32256_querysoftmax_66')
DEFAULT_REFERENCE = Path('runs/catboost_32256_light3/light_66')


def load_inputs(source: Path, reference: Path) -> tuple[dict, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Reuse verified original candidate rows, accepted features and historical scores."""
    manifest = json.loads((source / 'manifest.json').read_text())
    previous = json.loads((reference.parent / 'manifest.json').read_text())
    baseline = json.loads((reference / 'metrics.json').read_text())
    if manifest['status'] != 'complete' or previous['status'] != 'complete':
        raise ValueError('Source or accepted features are incomplete')
    if baseline['features'] != FEATURES or baseline['parameters'] != HISTORICAL_PARAMETERS:
        raise ValueError('Historical 66-feature reference recipe changed')
    if previous['source_manifest_sha256'] != sha256(source / 'manifest.json'):
        raise ValueError('Accepted features use another source')
    selection = sha256(source / 'catboost_feeds.parquet')
    if manifest['selection_sha256'] != selection or baseline['selection_sha256'] != selection:
        raise ValueError('Training feed selection changed')
    hashes = {}
    for info in manifest['datasets'].values():
        path = source / info['file']
        if sha256(path) != info['sha256']:
            raise ValueError('Original candidate cache changed')
        hashes[str(path)] = info['sha256']
    frames = []
    for part in ['train', 'val']:
        path = reference.parent / f'{part}_features.parquet'
        if sha256(path) != previous[f'{part}_features_sha256']:
            raise ValueError('Accepted feature cache changed')
        hashes[str(path)] = previous[f'{part}_features_sha256']
        frame = pl.read_parquet(source / f'{part}.parquet', columns=META + ['target'] + ORIGINAL_FEATURES)
        frames.append(attach_light(frame, pl.read_parquet(path)))
    for name, key in [('model.cbm', 'model_sha256'), ('val_scores.parquet', 'scores_sha256')]:
        if sha256(reference / name) != baseline[key]:
            raise ValueError('Historical reference artifact changed')
    training, validation = frames
    selected = pl.read_parquet(source / 'catboost_feeds.parquet')
    validate_whole_feeds(training, selected)
    if len(selected) != manifest['train_feeds'] or len(training) != manifest['train_rows']:
        raise ValueError('Frozen training budget changed')
    if training['timestamp'].min() < manifest['auxiliary_cutoff']:
        raise ValueError('Training overlaps auxiliary data')
    reference_scores = pl.read_parquet(reference / 'val_scores.parquet')
    if not validation.select(META + ['target']).equals(reference_scores.drop('score')):
        raise ValueError('Validation metadata differ from the historical reference')
    return {'source': manifest, 'input_sha256': hashes, 'selection_sha256': selection,
            'reference_metrics_sha256': sha256(reference / 'metrics.json'),
            'reference_scores_sha256': baseline['scores_sha256']}, training, validation, reference_scores


def complete_reference(output: Path, source: Path, reference: Path, manifest: dict) -> None:
    """Publish the metadata and accepted feature caches expected of a reusable baseline."""
    path = output / 'model/metrics.json'
    report = json.loads(path.read_text())
    report.update({key: manifest[key] for key in ['selection_sha256', 'train_feeds', 'train_rows']})
    report['source_manifest_sha256'] = sha256(source / 'manifest.json')
    write_json(path, report, overwrite=True)
    manifest['source_manifest_sha256'] = report['source_manifest_sha256']
    for part in ['train', 'val']:
        original = reference.parent / f'{part}_features.parquet'
        expected = manifest['input_sha256'][str(original)]
        destination = output / original.name
        if not destination.exists():
            shutil.copyfile(original, destination)
        if sha256(destination) != expected:
            raise ValueError('Current reference feature cache changed')
        manifest[f'{part}_features_sha256'] = expected


def run(args: argparse.Namespace) -> dict:
    """Train the current loss once and report its comparison with the historical baseline."""
    started = time.monotonic()
    verified, training, validation, reference = load_inputs(args.source, args.reference)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source / 'catboost_feeds.parquet', args.output / 'catboost_feeds.parquet')
    parameters = {**PARAMETERS, 'iterations': args.iterations}
    manifest = {'status': 'training', 'recipe': 'current_66_querysoftmax',
                'features': FEATURES, 'parameters': parameters,
                'train_feeds': verified['source']['train_feeds'], 'train_rows': len(training),
                'selection_sha256': verified['selection_sha256'], 'input_sha256': verified['input_sha256'],
                'reference': str(args.reference),
                'reference_metrics_sha256': verified['reference_metrics_sha256'],
                'reference_scores_sha256': verified['reference_scores_sha256'],
                'policy': 'QuerySoftMax is the accepted default after the 32256-feed loss comparison. Same frozen candidates/features and early-val stopping; late validation previously inspected.',
                'code_sha256': {name: sha256(Path(__file__).resolve().with_name(name)) for name in [
                    'avito_catboost_current.py', 'avito_loss_experiment.py']}}
    write_json(args.output / 'manifest.json', manifest)
    with threadpool_limits(limits=1):
        train_pool = make_pool(training.to_arrow(), FEATURES, labels=True)
        dev_pool = make_pool(validation.filter(pl.col('timestamp') < CUTOFF).to_arrow(), FEATURES, labels=True)
        val_pool = make_pool(validation.to_arrow(), FEATURES)
        report = fit_variant(args.output / 'model', parameters, train_pool, dev_pool, val_pool, validation)
        predictions = pl.read_parquet(args.output / 'model/val_scores.parquet')
        comparison = compare(reference, predictions)
        for period in comparison.values():
            period['current'] = period.pop('light')
        write_json(args.output / 'comparison.json', comparison)
    complete_reference(args.output, args.source, args.reference, manifest)
    manifest.update(status='complete', model_directory=str(args.output / 'model'),
                    model_sha256=report['model_sha256'], scores_sha256=report['scores_sha256'],
                    trees=report['trees'], fit_seconds=report['fit_seconds'],
                    seconds=round(time.monotonic() - started, 3))
    write_json(args.output / 'manifest.json', manifest, overwrite=True)
    lines = ['# Текущая база CatBoost: 66 признаков, QuerySoftMax', '',
             f"{manifest['train_feeds']} целых лент / {len(training)} кандидатов, seed 666.",
             f"Loss: `{parameters['loss_function']}`; до {args.iterations} итераций, stopping 32 по ранней val.",
             'Принятые 66 признаков и параметры QuerySoftMax. Основная сохранённая база — runs/catboost_32256_light3/light_66/.',
             'QuerySoftMax восстановлен как основной после проверки YetiRank на 32 256 лентах.', '',
             '| Период | Сохранённый QuerySoftMax | Новый QuerySoftMax | Δ NDCG | 95% интервал |',
             '|---|---:|---:|---:|---:|']
    for name, value in comparison.items():
        ci = value['paired_bootstrap']
        lines.append(f"| {name} | {value['baseline']['ndcg']:.6f} | {value['current']['ndcg']:.6f} | {ci['mean_delta']:+.6f} | [{ci['ci_low']:+.6f}; {ci['ci_high']:+.6f}] |")
    lines.extend(['', f"Деревьев: {report['trees']}; выполнено итераций: {report['iterations_trained']}; fit: {report['fit_seconds']:.3f} с; весь запуск: {manifest['seconds']:.3f} с.",
                  'Bootstrap парный по пользователям, 1000 повторов, seed 666. Один seed; поздняя val уже использовалась ранее.', '',
                  'Исторический QuerySoftMax и его результаты сохранены. Для будущих экспериментов импортировать FEATURES, PARAMETERS, DEFAULT_REFERENCE из avito_catboost_current. Рядом с моделью сохранены исходные 15-feature caches и полные метаданные отбора лент.', ''])
    (args.output / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'stage': 'complete', 'fit_seconds': report['fit_seconds'],
                      'seconds': manifest['seconds'], 'comparison': comparison}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/catboost_32256_54'))
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--iterations', type=int, default=PARAMETERS['iterations'])
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    run(args)


if __name__ == '__main__':
    main()
