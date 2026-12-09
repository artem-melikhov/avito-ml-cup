"""Compare new CatBoost signals in the v6 stack, selecting only on early data."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from avito_blend import DEV_END, KEYS, _normalize, _scores
from avito_eval import paired_bootstrap, per_feed_ndcg, summarize_metrics
from avito_light_experiment import NAMES
from avito_light_features import NEW_FEATURES
from avito_neural_blend import align, identity, write_json
from avito_rank import META
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import Batch, DIR, Inputs, merge, quantile_scores
from avito_v7_compare import inputs, ref_scores, user_folds


RUN = Path('runs/v6_upgrade_catboost')
CB = Path('runs/catboost_262144_66_t4/val_scores.parquet')
RECIPES = ('score', 'score_light', 'score_all', 'catboost_stack')
CB_PARAMS = dict(iterations=100, depth=4, learning_rate=.08, l2_leaf_reg=20,
                 loss_function='QuerySoftMax', thread_count=6, random_seed=666,
                 allow_writing_files=False, boosting_type='Plain', task_type='CPU')


def load_new() -> pl.DataFrame:
    raw = pl.read_parquet('runs/catboost_32256_54/val.parquet', columns=META + ['target'] + NAMES[:51])
    raw = raw.join(pl.read_parquet('runs/catboost_32256_light3/val_features.parquet'), on=KEYS,
                   how='left', validate='1:1', maintain_order='left')
    cb = pl.read_parquet(CB)
    if not raw.select(cb.drop('score').columns).equals(cb.drop('score')):
        raise ValueError('New signals and CatBoost prediction metadata differ')
    return raw.with_columns(cb['score'])


def join_new(batch: Batch, raw: pl.DataFrame) -> pl.DataFrame:
    """Align complete feeds, auditing labels and user identity before training."""
    rows = batch.meta.select(KEYS).join(raw, on=KEYS, how='left', validate='1:1', maintain_order='left')
    if any(rows.null_count().row(0)) or not rows['score'].is_finite().all():
        raise ValueError('Missing or nonfinite new signals')
    for name in ('user_id', 'timestamp', 'target'):
        if name in batch.meta.columns and not rows[name].equals(batch.meta[name]):
            raise ValueError(f'New signal metadata differs: {name}')
    return rows


def augment(batch: Batch, rows: pl.DataFrame, recipe: str) -> Batch:
    values = rows['score'].to_numpy()
    old = batch.design[:, batch.names.index('tree')]
    normal = ndtri(quantile_scores(batch.meta, np.column_stack([values, old]), ['new', 'old']))
    cold = batch.design[:, batch.names.index('zero_prior')]
    count = batch.meta.select(pl.len().over('feed_id')).to_series().to_numpy()
    extra = [values, normal[:, 0], normal[:, 0] - normal[:, 1],
             normal[:, 0] * cold, normal[:, 0] * np.log((count + 10) / 90)]
    names = ['newcb_raw', 'newcb_normal', 'newcb_minus_tree', 'newcb_cold', 'newcb_size']
    added = NEW_FEATURES if recipe == 'score_light' else (NAMES if recipe in ('score_all', 'catboost_stack') else [])
    extra.extend(rows[name].to_numpy() for name in added)
    names.extend('newcb_feature_' + name for name in added)
    matrix = np.column_stack([batch.design, *extra]).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite stack features')
    return Batch(batch.meta, matrix, batch.base, batch.names + names)


def train_model(batch: Batch, selected: np.ndarray, recipe: str, *, cb_parameters=None):
    if recipe != 'catboost_stack':
        return fit(batch.design, batch.base, batch.meta, selected, batch.names)
    # The original v2 offset uses models trained before validation. Do not
    # initialize from an in-sample fitted v6 prediction in the training rows.
    meta = batch.meta.filter(selected)
    pool = Pool(batch.design[selected], label=meta['target'].to_numpy(),
                group_id=meta['feed_id'].to_numpy(), baseline=batch.base[selected], feature_names=batch.names)
    model = CatBoostRanker(**(CB_PARAMS if cb_parameters is None else cb_parameters))
    model.fit(pool, verbose=False)
    return model


def forecast(batch: Batch, selected: np.ndarray, model) -> np.ndarray:
    if isinstance(model, dict):
        return predict(batch.design[selected], batch.base[selected], model).astype(np.float32)
    # A fresh prediction Pool deliberately has no baseline, so add it once.
    pool = Pool(batch.design[selected], feature_names=batch.names)
    return (batch.base[selected] + model.predict(pool, thread_count=6)).astype(np.float32)


def blend(meta: pl.DataFrame, reference: np.ndarray, challenger: pl.Series) -> np.ndarray:
    frame = meta.select(KEYS).with_columns(pl.Series('score', reference), challenger.alias('challenger'))
    return _scores(_normalize(frame, ['percentile']), .15, 'percentile').to_numpy()


def comparison(meta, reference, challenger) -> dict:
    before = per_feed_ndcg(meta['feed_id'], meta['target'], reference)
    after = per_feed_ndcg(meta['feed_id'], meta['target'], challenger)
    return {'reference': summarize_metrics(before)['all'], 'candidate': summarize_metrics(after)['all'],
            'paired': paired_bootstrap(before, after, meta.select('feed_id', 'user_id').unique(),
                                       n_boot=1000, seed=666)}


def choose(trials: list[dict]) -> str:
    eligible = [trial for trial in trials if trial['oof']['paired']['mean_delta'] > 0
                and trial['forward']['paired']['mean_delta'] > 0]
    return max(eligible, key=lambda trial: trial['oof']['candidate']['ndcg'])['recipe'] if eligible else 'blend85_15'


def run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path('runs/v6_catboost_262144_blend')
    old_manifest = json.loads((source / 'manifest.json').read_text())
    if identity(CB) != old_manifest['catboost']:
        raise ValueError('New CatBoost source changed')
    verification = json.loads((source / 'verification.json').read_text())
    if identity(source / 'selection.json') != verification['selection']:
        raise ValueError('Blend reference changed')
    recipe = json.loads((source / 'selection.json').read_text())['selected']
    if recipe['catboost_weight'] != .15 or recipe['method'] != 'percentile':
        raise ValueError('Expected frozen blend85_15 reference')
    write_json(args.output / 'protocol.json', {
        'recipes': RECIPES, 'cb_parameters': CB_PARAMS,
        'selection': 'Highest early OOF NDCG among candidates with positive OOF and forward deltas vs locked blend85_15; otherwise retain blend85_15. No late-based reselection.',
        'validation': 'Original final-layer OOF and chronological early checks with reused upstream models/features; not a new nested evaluation. New CatBoost tree count was previously selected on all early val. Late data has been inspected in prior experiments.',
        'sources': {str(p): identity(p) for p in [CB, source / 'selection.json', Path('runs/v6/lock.json'),
            Path('runs/v6/prior_semantic.json'), Path('runs/catboost_32256_54/val.parquet'),
            Path('runs/catboost_32256_light3/val_features.parquet')]},
        'code': {name: identity(Path(name)) for name in ['avito_v6_upgrade.py', 'avito_v6_stack.py',
            'avito_v7_compare.py', 'avito_v5_domain_logit.py', 'avito_blend.py', 'avito_eval.py']},
    })
    raw = load_new()
    with np.load(DIR / 'counts.npz') as archive, threadpool_limits(limits=2):
        state = Inputs(archive)
        base = merge(list(inputs('dev', state)))
        rows = join_new(base, raw.filter(pl.col('timestamp') < DEV_END))
        fold = user_folds(base.meta)
        original = ref_scores(base.meta, source / 'v6_dev_oof.parquet').to_numpy()
        historical = json.loads(Path('runs/v6/prior_semantic.json').read_text())
        ndcg = per_feed_ndcg(base.meta['feed_id'], base.meta['target'], original)['ndcg'].mean()
        if abs(ndcg - historical['oof']['v6']) > 1e-10:
            raise ValueError('Historical early OOF differs')
        times = base.meta.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy()
        later = base.meta['timestamp'].to_numpy() >= np.median(times)
        control_model = train_model(base, ~later, 'score')
        original_forward = forecast(base, later, control_model)
        if abs(per_feed_ndcg(base.meta.filter(later)['feed_id'], base.meta.filter(later)['target'],
                             original_forward)['ndcg'].mean() - historical['forward']['v6']) > 1e-10:
            raise ValueError('Historical early forward score differs')
        reference_oof = blend(base.meta, original, rows['score'])
        reference_forward = blend(base.meta.filter(later), original_forward, rows['score'].filter(pl.Series(later)))
        base.meta.with_columns(pl.Series('score', reference_oof)).write_parquet(args.output / 'reference_oof.parquet')
        trials = []
        for name in RECIPES:
            begin = time.monotonic()
            candidate = augment(base, rows, name)
            scores = np.empty(len(base.meta), np.float32)
            for index in range(3):
                selected = fold == index
                model = train_model(candidate, ~selected, name)
                scores[selected] = forecast(candidate, selected, model)
                print(f'{name}: OOF fold {index + 1}/3', flush=True)
            model = train_model(candidate, ~later, name)
            forward = forecast(candidate, later, model)
            report = {'recipe': name, 'features': len(candidate.names),
                      'oof': comparison(base.meta, reference_oof, scores),
                      'forward': comparison(base.meta.filter(later), reference_forward, forward),
                      'seconds': time.monotonic() - begin}
            base.meta.with_columns(pl.Series('score', scores)).write_parquet(args.output / f'{name}_oof.parquet')
            trials.append(report)
            write_json(args.output / 'early_trials.json', {'trials': trials})
            print(json.dumps(report), flush=True)
            del candidate, model
            gc.collect()
        chosen = choose(trials)
        write_json(args.output / 'selection.json', {'chosen': chosen, 'trials': trials})
        if chosen != 'blend85_15':
            candidate = augment(base, rows, chosen)
            model = train_model(candidate, np.ones(len(base.meta), dtype=bool), chosen)
            names = candidate.names
            if isinstance(model, dict):
                np.savez(args.output / 'model.npz', **model)
            else:
                model.save_model(args.output / 'model.cbm')
            write_json(args.output / 'features.json', {'names': names, 'recipe': chosen})
            del candidate
        del base, rows
        gc.collect()
        # Selection and any fitted model are fixed before preparing late inputs.
        cb = raw.filter(pl.col('timestamp') >= DEV_END).select(META + ['target', 'score'])
        v6 = align(cb, pl.read_parquet('runs/v6/holdout.parquet'))['challenger'].to_numpy()
        reference = blend(cb, v6, cb['score'])
        if chosen == 'blend85_15':
            result = reference
        else:
            late = merge(list(inputs('holdout', state)))
            late_rows = join_new(late, raw.filter(pl.col('timestamp') >= DEV_END))
            candidate = augment(late, late_rows, chosen)
            if candidate.names != names:
                raise ValueError('Early/late feature names differ')
            values = forecast(candidate, np.ones(len(candidate.meta), dtype=bool), model)
            scored = candidate.meta.select(KEYS).with_columns(pl.Series('score', values))
            result = align(cb, scored)['challenger'].to_numpy()
        comparison_late = {'chosen': chosen, 'vs_blend85_15': comparison(cb, reference, result),
                           'vs_v6': comparison(cb, v6, result)}
        cb.with_columns(pl.Series('score', result)).write_parquet(args.output / 'holdout.parquet')
        write_json(args.output / 'holdout.json', comparison_late)
        write_json(args.output / 'timing.json', {'seconds': time.monotonic() - started})
        print(json.dumps(comparison_late), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    run(parser.parse_args())
