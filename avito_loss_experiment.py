"""Local whole-feed pilot: accepted 66 features, QuerySoftMax versus YetiRank NDCG."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import catboost
import polars as pl
import pyarrow as pa
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_item_knn import sha256, write_json
from avito_light_experiment import NAMES, compare
from avito_light_features import NEW_FEATURES
from avito_rank import CUTOFF, META, labeled_predictions, make_pool, summarize
from avito_train_selected import FEATURES, PARAMETERS, select_feeds


KEYS = ['feed_id', 'item_id']
YETI_LOSS = 'YetiRank:mode=NDCG;dcg_type=Base;dcg_denominator=LogPosition'


def validate_whole_feeds(frame: pl.DataFrame, selected: pl.DataFrame) -> None:
    """Reject truncated feeds, unexpected candidates and duplicate keys."""
    expected = selected.select('feed_id', pl.col('candidate_count').cast(pl.UInt32).alias('len')).sort('feed_id')
    actual = frame.group_by('feed_id').len().sort('feed_id')
    if not actual.equals(expected) or frame.select(pl.struct(KEYS).n_unique()).item() != len(frame):
        raise ValueError('Training candidates do not match complete selected feeds')


def attach_light(frame: pl.DataFrame, auxiliary: pl.DataFrame) -> pl.DataFrame:
    """Attach the already accepted 15 columns with exact keys and stable metadata."""
    joined = frame.join(auxiliary.select(KEYS + NEW_FEATURES), on=KEYS, how='left',
                        validate='1:1', maintain_order='left')
    if len(joined) != len(frame) or any(joined[name].null_count() for name in NEW_FEATURES):
        raise ValueError('Missing accepted feature rows')
    if not joined.select(frame.columns).equals(frame):
        raise ValueError('Original features changed')
    return joined


def fit_variant(output: Path, parameters: dict, train_pool, dev_pool, val_pool,
                validation: pl.DataFrame) -> dict:
    """Fit with early validation only and preserve exact timing, curve and parameters."""
    output.mkdir()
    model = CatBoostRanker(**parameters)
    started = time.monotonic()
    print(json.dumps({'stage': 'fit', 'variant': output.name, 'loss': parameters['loss_function']}), flush=True)
    model.fit(train_pool, eval_set=dev_pool, early_stopping_rounds=32,
              use_best_model=True, verbose=25)
    fit_seconds = time.monotonic() - started
    curve = model.get_evals_result()
    metric = next(name for name in curve['validation'] if name.startswith('NDCG'))
    iterations = len(curve['validation'][metric])
    prediction_started = time.monotonic()
    predictions = labeled_predictions(validation.to_arrow(), model.predict(val_pool, thread_count=6))
    prediction_seconds = time.monotonic() - prediction_started
    model.save_model(str(output / 'model.cbm'))
    predictions.write_parquet(output / 'val_scores.parquet')
    metrics = {name: summarize(predictions.filter(condition)) for name, condition in [
        ('dev', pl.col('timestamp') < CUTOFF), ('holdout', pl.col('timestamp') >= CUTOFF),
        ('all_val', pl.lit(True))]}
    report = {'features': NAMES, 'parameters': parameters, 'resolved_parameters': model.get_all_params(),
              'trees': model.tree_count_, 'best_iteration': model.get_best_iteration(),
              'iterations_trained': iterations, 'iteration_cap_reached': iterations == parameters['iterations'],
              'fit_seconds': round(fit_seconds, 3), 'fit_seconds_per_iteration': fit_seconds / iterations,
              'prediction_seconds': round(prediction_seconds, 3), 'metrics': metrics,
              'model_sha256': sha256(output / 'model.cbm'),
              'scores_sha256': sha256(output / 'val_scores.parquet')}
    write_json(output / 'training_curve.json', curve)
    write_json(output / 'metrics.json', report)
    print(json.dumps({'stage': 'model_complete', 'variant': output.name, 'trees': report['trees'],
                      'fit_seconds': report['fit_seconds'],
                      'metrics': {k: v['all'] for k, v in metrics.items()}}), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/catboost_32256_54'))
    parser.add_argument('--accepted', type=Path, default=Path('runs/catboost_32256_light3'))
    parser.add_argument('--output', type=Path, default=Path('runs/catboost_loss_8192'))
    parser.add_argument('--feeds', type=int, default=8192)
    args = parser.parse_args()
    started = time.monotonic()
    source = json.loads((args.source / 'manifest.json').read_text())
    previous = json.loads((args.accepted / 'manifest.json').read_text())
    accepted = json.loads((args.accepted / 'light_66/metrics.json').read_text())
    if (source['status'] != 'complete' or previous['status'] != 'complete'
            or accepted['features'] != NAMES or accepted['parameters'] != PARAMETERS):
        raise ValueError('Expected the frozen source and accepted 66-feature recipe')
    if previous['source_manifest_sha256'] != sha256(args.source / 'manifest.json'):
        raise ValueError('Accepted feature source changed')
    selection_path = args.source / 'catboost_feeds.parquet'
    if sha256(selection_path) != source['selection_sha256']:
        raise ValueError('Original feed selection changed')
    hashes = {}
    for info in source['datasets'].values():
        path = args.source / info['file']
        if sha256(path) != info['sha256']:
            raise ValueError('Source cache changed')
        hashes[str(path)] = info['sha256']
    for part in ['train', 'val']:
        path = args.accepted / f'{part}_features.parquet'
        if sha256(path) != previous[f'{part}_features_sha256']:
            raise ValueError('Accepted 15-feature cache changed')
        hashes[str(path)] = previous[f'{part}_features_sha256']
    selected = pl.from_arrow(select_feeds(pl.read_parquet(selection_path).to_arrow(), args.feeds, 666))
    training = pl.read_parquet(args.source / 'train.parquet', columns=META + ['target'] + FEATURES).filter(
        pl.col('feed_id').is_in(selected['feed_id'].implode()))
    validate_whole_feeds(training, selected)
    if training['timestamp'].min() < source['auxiliary_cutoff']:
        raise ValueError('Training overlaps the auxiliary-data period')
    validation = pl.read_parquet(args.source / 'val.parquet', columns=META + ['target'] + FEATURES)
    if validation.filter(pl.col('timestamp') < CUTOFF)['feed_id'].n_unique() != 7543 or validation.filter(
            pl.col('timestamp') >= CUTOFF)['feed_id'].n_unique() != 6880:
        raise ValueError('Validation periods changed')
    frames = []
    for part, frame in [('train', training), ('val', validation)]:
        auxiliary = pl.read_parquet(args.accepted / f'{part}_features.parquet')
        frames.append(attach_light(frame, auxiliary))
    training, validation = frames
    args.output.mkdir(exist_ok=False)
    selected.write_parquet(args.output / 'catboost_feeds.parquet')
    manifest = {'status': 'preparing', 'catboost': catboost.__version__, 'train_feeds': len(selected),
                'train_rows': len(training), 'validation_feeds': validation['feed_id'].n_unique(),
                'validation_rows': len(validation), 'features': NAMES,
                'selection_sha256': sha256(args.output / 'catboost_feeds.parquet'),
                'source_selection_sha256': source['selection_sha256'], 'input_sha256': hashes,
                'code_sha256': sha256(Path(__file__)),
                'policy': 'Local CPU pilot; one shared seeded whole-feed sample and exactly the same 66 features/pools. Common explicit parameters unchanged except loss. Keep objective-specific leaf-estimation defaults; record resolved differences. 175 iterations max, early stopping32 on early val only. Full late val reporting only; inspected previously. No hyperparameter search or model promotion.',
                'documentation': 'https://catboost.ai/docs/en/concepts/loss-functions-ranking#YetiRank'}
    write_json(args.output / 'manifest.json', manifest)
    print(json.dumps({'stage': 'prepared', 'feeds': len(selected), 'rows': len(training), 'features': len(NAMES)}), flush=True)
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    with threadpool_limits(limits=1):
        train_pool = make_pool(training.to_arrow(), NAMES, labels=True)
        dev_pool = make_pool(validation.filter(pl.col('timestamp') < CUTOFF).to_arrow(), NAMES, labels=True)
        val_pool = make_pool(validation.to_arrow(), NAMES)
        manifest.update(status='training', preparation_seconds=round(time.monotonic() - started, 3))
        write_json(args.output / 'manifest.json', manifest, overwrite=True)
        reports = {}
        for name, loss in [('querysoftmax', 'QuerySoftMax'), ('yetirank_ndcg', YETI_LOSS)]:
            params = {**PARAMETERS, 'loss_function': loss}
            reports[name] = fit_variant(args.output / name, params, train_pool, dev_pool, val_pool, validation)
        reference = pl.read_parquet(args.output / 'querysoftmax/val_scores.parquet')
        candidate = pl.read_parquet(args.output / 'yetirank_ndcg/val_scores.parquet')
        comparison = compare(reference, candidate)
        for values in comparison.values():
            values['yetirank'] = values.pop('light')
        write_json(args.output / 'comparison.json', comparison)
        a, b = (reports[name]['resolved_parameters'] for name in ['querysoftmax', 'yetirank_ndcg'])
        differences = {key: [a.get(key), b.get(key)] for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)}
        manifest.update(status='complete', seconds=round(time.monotonic() - started, 3),
                        resolved_parameter_differences=differences,
                        fit_time_ratio_yeti_to_query=reports['yetirank_ndcg']['fit_seconds'] / reports['querysoftmax']['fit_seconds'])
        write_json(args.output / 'manifest.json', manifest, overwrite=True)
        lines = ['# QuerySoftMax против YetiRank NDCG: локальный пилот', '',
                 f'{len(selected)} целых лент / {len(training)} строк; seed 666, принятые 66 признаков.',
                 'Полная val: 7543 ранних и 6880 поздних лент. Отбор деревьев только по ранней val.',
                 'Общие явные параметры прежние; 175 итераций максимум, patience 32. Стандартные внутренние параметры каждого loss сохранены и перечислены ниже.', '',
                 f'Loss: `{YETI_LOSS}`. Полная NDCG с логарифмическим дисконтом. [Документация CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-ranking#YetiRank).', '',
                 '| Период | QuerySoftMax | YetiRank NDCG | Δ NDCG | 95% интервал |',
                 '|---|---:|---:|---:|---:|']
        for period, values in comparison.items():
            ci = values['paired_bootstrap']
            lines.append(f"| {period} | {values['baseline']['ndcg']:.6f} | {values['yetirank']['ndcg']:.6f} | {ci['mean_delta']:+.6f} | [{ci['ci_low']:+.6f}; {ci['ci_high']:+.6f}] |")
        lines += ['', '| Модель | Выбрано деревьев | Выполнено итераций | Fit, с | Секунд/итерацию |',
                  '|---|---:|---:|---:|---:|']
        for name, report in reports.items():
            lines.append(f"| {name} | {report['trees']} | {report['iterations_trained']} | {report['fit_seconds']:.3f} | {report['fit_seconds_per_iteration']:.4f} |")
        lines += ['', f"Отношение fit-времени YetiRank / QuerySoftMax: {manifest['fit_time_ratio_yeti_to_query']:.3f}.", '',
                  'Resolved-параметры, которые различались:', '', '```json', json.dumps(differences, indent=2), '```', '',
                  'Метрика пересчитана независимо по float32-предсказаниям с пессимистичными равенствами. Интервалы: парный bootstrap по пользователям, 1000 повторов, seed 666.',
                  'Пилот на одном малом семпле и одном seed. Поздняя val использовалась ранее. Это сравнение стандартных режимов обучения при общих явных параметрах, а не полная настройка YetiRank. Исходная принятая модель не менялась.', '']
        (args.output / 'REPORT.md').write_text('\n'.join(lines))
        print(json.dumps({'stage': 'complete', 'seconds': manifest['seconds'], 'comparison': comparison}), flush=True)


if __name__ == '__main__':
    main()
