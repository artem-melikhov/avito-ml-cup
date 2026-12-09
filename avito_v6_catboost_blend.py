"""Select a blend of the locked v6 stack and the new large CatBoost on early OOF."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from avito_blend import DEV_END, KEYS, _normalize, _scores
from avito_eval import paired_bootstrap, per_feed_ndcg, summarize_metrics
from avito_neural_blend import WEIGHTS, align, identity, select_recipe, write_json


RUN = Path('runs/v6_catboost_262144_blend')
CATBOOST = Path('runs/catboost_262144_66_t4/val_scores.parquet')


def restore_early(output: Path) -> dict:
    """Recreate the original user-grouped OOF without touching historical models."""
    import avito_v6_stack as stack
    from avito_v5_domain import DIR, Inputs
    from avito_v6_priors import PriorFeatures

    locked = json.loads((stack.RUN / 'lock.json').read_text())
    if locked['recipe'] != 'prior_semantic':
        raise ValueError('Expected original prior_semantic v6')
    for name in ('model', 'priors', 'metric', 'reference'):
        source = locked[name]
        if identity(Path(source['path'])) != source:
            raise ValueError(f'Locked v6 source changed: {name}')
    with np.load(DIR / 'counts.npz') as archive, threadpool_limits(limits=2):
        state = Inputs(archive)
        base = stack.merge(list(stack.complete_batches('dev', state)))
        metric = pl.read_parquet(stack.METRIC / 'dev_metric.parquet')
        batch = stack.add_features(base, locked['recipe'], priors=PriorFeatures(), metric=metric)
        historical = json.loads((stack.RUN / 'prior_semantic.json').read_text())
        if batch.names != historical['features']:
            raise ValueError('Historical v6 feature names differ')
        users = batch.meta['user_id'].to_numpy().astype(np.int64)
        feeds = batch.meta['feed_id'].to_numpy().astype(np.int64)
        fold = pl.Series(np.where(users > 0, users, -(feeds + 1))).hash(seed=129).to_numpy() % 3
        values = np.empty(len(feeds), dtype=np.float32)
        for index in range(3):
            stack.fold_predictions(batch, fold == index, values, locked['recipe'])
            print(f'Restored original v6 OOF fold {index + 1}/3', flush=True)
        result = batch.meta.select(KEYS).with_columns(pl.Series('score', values))
        ndcg = per_feed_ndcg(feeds, batch.meta['target'], values)['ndcg'].mean()
        expected = historical['oof']['v6']
        if abs(ndcg - expected) > 1e-10:
            raise ValueError(f'OOF reproduction differs: {ndcg} vs {expected}')
        result.write_parquet(output / 'v6_dev_oof.parquet', compression='zstd')
        audit = {'ndcg': ndcg, 'historical_ndcg': expected, 'absolute_error': abs(ndcg - expected),
                 'folds': 3, 'user_hash_seed': 129, 'rows': result.height,
                 'feeds': result['feed_id'].n_unique(), 'locked_recipe': identity(stack.RUN / 'lock.json'),
                 'note': 'Original final-layer OOF protocol reproduced; existing upstream features reused. Not a new nested evaluation of all v6 model selection.'}
        write_json(output / 'oof_verification.json', audit)
        return audit


def pick(early: pl.DataFrame) -> dict:
    """Reuse the existing blend grid, naming the challenger as CatBoost."""
    selection = select_recipe(early)
    for trial in selection['trials']:
        trial['catboost_weight'] = trial.pop('neural_weight')
    selection['selection'] = 'maximum early OOF full NDCG; smaller CatBoost weight breaks ties'
    return selection


def compare(frame: pl.DataFrame, blended: pl.Series, *, n_boot: int = 1000) -> dict:
    incoming = frame.with_columns(blended.alias('ensemble'))
    result = {}
    for part, condition in [('dev_oof', pl.col('timestamp') < DEV_END),
                            ('holdout', pl.col('timestamp') >= DEV_END), ('all_val', pl.lit(True))]:
        rows = incoming.filter(condition)
        per_model = {name: per_feed_ndcg(rows['feed_id'], rows['target'], rows[column])
                     for name, column in [('v6', 'score'), ('catboost', 'challenger'), ('ensemble', 'ensemble')]}
        result[part] = {name: summarize_metrics(values)['all'] for name, values in per_model.items()}
        result[part]['paired_vs_v6'] = paired_bootstrap(per_model['v6'], per_model['ensemble'],
            rows.select('feed_id', 'user_id').unique('feed_id'), n_boot=n_boot, seed=666)
    return result


def run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'manifest.json', {
        'catboost': identity(args.catboost), 'v6_holdout': identity(Path('runs/v6/holdout.parquet')),
        'grid_catboost_weight': WEIGHTS, 'methods': ['percentile', 'zscore'],
        'protocol': 'Original v6 final-layer user-grouped early OOF restored. Select weight/method only on early 7543 feeds; save selection before late metric calculation. Late validation was inspected in previous experiments.',
        'code': {name: identity(Path(name)) for name in ['avito_v6_catboost_blend.py', 'avito_neural_blend.py',
            'avito_blend.py', 'avito_eval.py', 'avito_v6_stack.py', 'avito_v5_stack.py',
            'avito_v5_domain.py', 'avito_v5_domain_logit.py', 'avito_v6_priors.py']},
    })
    audit = restore_early(args.output)
    catboost = pl.read_parquet(args.catboost).with_columns(pl.col('score').cast(pl.Float32))
    metadata = catboost.select('feed_id', 'user_id', 'timestamp').unique()
    if metadata.height != metadata['feed_id'].n_unique():
        raise ValueError('Each feed must have exactly one user and timestamp')
    v6_parts = []
    for split, path, condition, expected in [
        ('dev', args.output / 'v6_dev_oof.parquet', pl.col('timestamp') < DEV_END, 7543),
        ('holdout', Path('runs/v6/holdout.parquet'), pl.col('timestamp') >= DEV_END, 6880),
    ]:
        subset = catboost.filter(condition)
        if subset['feed_id'].n_unique() != expected:
            raise ValueError(f'Unexpected number of {split} feeds')
        rows = align(subset, pl.read_parquet(path))
        v6_parts.append(rows.select(KEYS + [pl.col('challenger').alias('score')]))
    v6 = align(catboost, pl.concat(v6_parts)).select(
        *catboost.drop('score').columns, pl.col('challenger').alias('score'))
    frame = align(v6, catboost)
    selection = pick(frame.filter(pl.col('timestamp') < DEV_END))
    write_json(args.output / 'selection.json', selection)
    chosen = selection['selected']
    scores = _scores(_normalize(frame, [chosen['method']]), chosen['catboost_weight'], chosen['method'])
    comparison = compare(frame, scores)
    predictions = v6.with_columns(scores.alias('score'))
    predictions.write_parquet(args.output / 'val_scores.parquet', compression='zstd')
    write_json(args.output / 'comparison.json', comparison)
    write_json(args.output / 'verification.json', {
        'oof_reproduction': audit, 'metadata_equal': predictions.drop('score').equals(catboost.drop('score')),
        'finite_float32_scores': predictions['score'].is_finite().all(), 'rows': predictions.height,
        'selection': identity(args.output / 'selection.json'), 'predictions': identity(args.output / 'val_scores.parquet'),
        'seconds': time.monotonic() - started,
    })
    lines = ['# Полный v6 + новый CatBoost на 262 144 лентах', '',
        f"Вес нового CatBoost: {chosen['catboost_weight']:.0%}; нормализация: {chosen['method']}. Выбор только по ранней OOF val.",
        'Восстановлены три прежних пользовательских фолда верхнего слоя v6; исходные модели не перезаписаны.',
        'Это прежний протокол OOF финального слоя, не новая вложенная проверка всего отбора v6. Поздняя val использовалась в прошлых опытах.', '',
        '| Проверка | v6 | Новый CatBoost | Смесь | Δ к v6 | 95% интервал |',
        '|---|---:|---:|---:|---:|---:|']
    for part, values in comparison.items():
        ci = values['paired_vs_v6']
        lines.append(f"| {part} | {values['v6']['ndcg']:.9f} | {values['catboost']['ndcg']:.9f} | {values['ensemble']['ndcg']:.9f} | {ci['mean_delta']:+.9f} | [{ci['ci_low']:+.9f}; {ci['ci_high']:+.9f}] |")
    lines.extend(['', 'All val сочетает ранние OOF и поздние прогнозы; основное сравнение — поздний блок.',
                  'Float32, полный NDCG с pessimistic ties; bootstrap по пользователям, 1000 повторов, seed 666.',
                  'Рабочая модель и submission не менялись.'])
    (args.output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'selected': chosen, 'comparison': comparison}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catboost', type=Path, default=CATBOOST)
    parser.add_argument('--output', type=Path, default=RUN)
    run(parser.parse_args())
