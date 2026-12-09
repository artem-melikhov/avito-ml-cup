"""Blend the large CatBoost with the saved neural component of the original v6."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import polars as pl

from avito_blend import DEV_END, DEV_START, KEYS, METHODS, _normalize, _scores
from avito_eval import paired_bootstrap, per_feed_ndcg, summarize_metrics


WEIGHTS = (0.0, .05, .1, .15, .2, .25, .35, .5, .75, 1.0)
DEFAULT_REFERENCE = Path('runs/catboost_262144_66_t4/val_scores.parquet')
DEFAULT_NEURAL = Path('runs/second/neural')
DEFAULT_OUTPUT = Path('runs/catboost_262144_neural_v6')


def identity(path: Path) -> dict:
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def align(reference: pl.DataFrame, neural: pl.DataFrame) -> pl.DataFrame:
    """Require exact key coverage and preserve reference metadata and row order."""
    neural = neural.select(KEYS + ['score']).with_columns(pl.col('score').cast(pl.Float32))
    if reference.is_empty() or reference.height != neural.height:
        raise ValueError('Candidate counts differ or are empty')
    for frame in (reference, neural):
        if (any(frame.null_count().row(0)) or not frame['score'].is_finite().all()
                or frame.select(KEYS).n_unique() != frame.height):
            raise ValueError('Duplicate keys, nulls or nonfinite predictions')
    joined = reference.join(neural.rename({'score': 'challenger'}), on=KEYS,
                            how='left', validate='1:1', maintain_order='left')
    if joined['challenger'].null_count():
        raise ValueError('Prediction keys differ')
    return joined


def measured(frame: pl.DataFrame, scores: pl.Series) -> pl.DataFrame:
    return per_feed_ndcg(frame['feed_id'], frame['target'], scores)


def select_recipe(early: pl.DataFrame, weights=WEIGHTS) -> dict:
    """Choose using early labels only; keep smaller neural weight for ties."""
    if early.is_empty() or early['timestamp'].min() < DEV_START or early['timestamp'].max() >= DEV_END:
        raise ValueError('Selection accepts only early validation feeds')
    normalized = _normalize(early, METHODS)
    trials = []
    for weight in sorted(set(weights) | {0.0, 1.0}):
        for method in (METHODS[:1] if weight in (0, 1) else METHODS):
            metrics = summarize_metrics(measured(normalized, _scores(normalized, weight, method)))['all']
            trials.append({'neural_weight': weight, 'method': method, 'early': metrics})
    selected = max(trials, key=lambda trial: trial['early']['ndcg'])
    return {'selected': selected, 'trials': trials, 'selection': 'maximum early full NDCG; smaller neural weight breaks ties'}


def evaluate(reference: pl.DataFrame, ensemble: pl.DataFrame, neural: pl.Series,
             *, n_boot: int = 1000) -> dict:
    if not reference.drop('score').equals(ensemble.drop('score')):
        raise ValueError('Prediction metadata or row order differ')
    incoming = reference.with_columns(neural.alias('neural'), ensemble['score'].alias('ensemble'))
    result = {}
    for part, condition in [('dev', pl.col('timestamp') < DEV_END),
                            ('holdout', pl.col('timestamp') >= DEV_END), ('all_val', pl.lit(True))]:
        frame = incoming.filter(condition)
        per_model = {name: measured(frame, frame[column]) for name, column in
                     [('catboost', 'score'), ('neural', 'neural'), ('ensemble', 'ensemble')]}
        result[part] = {name: summarize_metrics(values)['all'] for name, values in per_model.items()}
        result[part]['paired_vs_catboost'] = paired_bootstrap(
            per_model['catboost'], per_model['ensemble'],
            frame.select('feed_id', 'user_id').unique('feed_id'), n_boot=n_boot, seed=666)
    return result


def run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    reference = pl.read_parquet(args.reference).with_columns(pl.col('score').cast(pl.Float32))
    metadata = reference.select('feed_id', 'user_id', 'timestamp').unique()
    if metadata.height != metadata['feed_id'].n_unique():
        raise ValueError('Each feed must have exactly one user and timestamp')
    if reference['timestamp'].min() < DEV_START:
        raise ValueError('Reference contains feeds before validation')
    neural_parts = []
    for split, condition, expected in [('dev', pl.col('timestamp') < DEV_END, 7543),
                                       ('holdout', pl.col('timestamp') >= DEV_END, 6880)]:
        subset = reference.filter(condition)
        if subset['feed_id'].n_unique() != expected:
            raise ValueError(f'Unexpected validation feed count: {split}')
        # Checking each split separately also detects accidentally swapped files.
        joined = align(subset, pl.read_parquet(args.neural / f'{split}.parquet'))
        neural_parts.append(joined.select(KEYS + [pl.col('challenger').alias('score')]))
    frame = align(reference, pl.concat(neural_parts))
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {
        'catboost': identity(args.reference),
        'neural': {split: identity(args.neural / f'{split}.parquet') for split in ('dev', 'holdout')},
        'code': {name: identity(Path(name)) for name in ('avito_neural_blend.py', 'avito_blend.py', 'avito_eval.py')},
        'v6_neural_provenance': 'avito_v6_stack.complete_batches -> avito_v5_stack.enriched -> avito_v5_domain.score_sources -> runs/second/neural',
        'protocol': 'Weight and normalization selected on early 7543 feeds only. Late 6880 feeds evaluated after saving selection. Late validation has been inspected in previous experiments; this is not a fresh holdout.',
        'weights': WEIGHTS, 'methods': METHODS, 'seed': 666,
    }
    write_json(args.output / 'manifest.json', provenance)
    selection = select_recipe(frame.filter(pl.col('timestamp') < DEV_END))
    # Freeze selection on disk before computing any late metrics.
    write_json(args.output / 'selection.json', selection)
    recipe = selection['selected']
    normalized = _normalize(frame, [recipe['method']])
    ensemble = reference.with_columns(_scores(normalized, recipe['neural_weight'], recipe['method']).alias('score'))
    ensemble.write_parquet(args.output / 'val_scores.parquet', compression='zstd')
    comparison = evaluate(reference, ensemble, frame['challenger'])
    late = frame.filter(pl.col('timestamp') >= DEV_END)
    v6 = align(late.select(reference.columns), pl.read_parquet(args.v6_holdout))
    v6_metrics = measured(v6, v6['challenger'])
    ensemble_late = ensemble.filter(pl.col('timestamp') >= DEV_END)
    historical = {
        'source': identity(args.v6_holdout), 'metrics': summarize_metrics(v6_metrics)['all'],
        'ensemble_minus_v6': paired_bootstrap(v6_metrics, measured(ensemble_late, ensemble_late['score']),
            late.select('feed_id', 'user_id').unique('feed_id'), n_boot=1000, seed=666),
    }
    write_json(args.output / 'comparison.json', comparison)
    write_json(args.output / 'v6_comparison.json', historical)
    write_json(args.output / 'verification.json', {
        'metadata_equal': reference.drop('score').equals(ensemble.drop('score')),
        'rows': frame.height, 'feeds': metadata.height, 'finite_float32_scores': ensemble['score'].is_finite().all(),
        'recipe': identity(args.output / 'selection.json'), 'scores': identity(args.output / 'val_scores.parquet'),
        'seconds': time.monotonic() - started,
    })
    lines = ['# Новый CatBoost + нейросеть из v6', '',
        f"Доля нейросети: {recipe['neural_weight']:.0%}; нормализация: {recipe['method']}. Выбор только по ранней val.",
        'Нейросеть: runs/second/neural, кандидат-зависимый ранжировщик с историей из 32 событий, без нового обучения.',
        'Поздняя val просматривалась в прошлых опытах; это повторно используемая проверка.', '',
        '| Проверка | CatBoost 262k | Нейросеть | Смесь | Δ смеси | 95% интервал |',
        '|---|---:|---:|---:|---:|---:|']
    for part, values in comparison.items():
        ci = values['paired_vs_catboost']
        lines.append(f"| {part} | {values['catboost']['ndcg']:.9f} | {values['neural']['ndcg']:.9f} | {values['ensemble']['ndcg']:.9f} | {ci['mean_delta']:+.9f} | [{ci['ci_low']:+.9f}; {ci['ci_high']:+.9f}] |")
    ci = historical['ensemble_minus_v6']
    lines.extend(['', f"Полный прежний v6 на поздней val: {historical['metrics']['ndcg']:.9f}. Смесь минус v6: {ci['mean_delta']:+.9f}, 95% [{ci['ci_low']:+.9f}; {ci['ci_high']:+.9f}].",
        '', 'Исходные модели, рабочий default и submission не менялись. Метрика: полный NDCG с pessimistic ties после float32. Bootstrap по пользователям, 1000 повторов, seed 666.'])
    (args.output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'selected': recipe, 'comparison': comparison, 'historical_v6': historical}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--neural', type=Path, default=DEFAULT_NEURAL)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--v6-holdout', type=Path, default=Path('runs/v6/holdout.parquet'))
    run(parser.parse_args())
