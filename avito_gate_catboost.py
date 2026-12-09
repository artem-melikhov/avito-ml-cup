"""Test new CatBoost signals on the stronger saved feed-dependent v6 gate."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from avito_blend import DEV_END, METHODS, _normalize, _scores
from avito_eval import per_feed_ndcg
from avito_light_features import NEW_FEATURES
from avito_neural_blend import WEIGHTS, align, identity, write_json
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import DIR, Inputs, merge, quantile_scores
from avito_v6_upgrade import CB, comparison, join_new, load_new
from avito_v7_compare import inputs, user_folds
import avito_v7_gate as gate


RUN = Path('runs/v7gate_new_catboost')
RECIPES = ('gate_cb', 'gate_cb_light')


def design(batch, old, sources, rows, recipe):
    matrix, names = gate.design(batch, old, sources, 'feed_gate')
    normal = ndtri(quantile_scores(batch.meta, np.column_stack([old, rows['score'].to_numpy()]), ['old', 'cb']))
    difference = normal[:, 1] - normal[:, 0]
    cold = batch.design[:, batch.names.index('zero_prior')]
    groups = batch.meta.select('feed_id').with_columns(pl.Series('cold', cold))
    size = groups.select(pl.len().over('feed_id')).to_series().to_numpy()
    cold_share = groups.select(pl.col('cold').mean().over('feed_id')).to_series().to_numpy()
    disagreement = groups.with_columns(pl.Series('gap', np.abs(difference))).select(
        pl.col('gap').mean().over('feed_id')).to_series().to_numpy()
    extra = [difference, difference * np.log1p(size), difference * cold_share,
             difference * disagreement, difference * cold]
    new_names = ['cb_gap', 'cb_gap_size', 'cb_gap_cold_share', 'cb_gap_disagreement', 'cb_gap_cold']
    if recipe == 'gate_cb_light':
        extra.extend(rows[name].to_numpy() for name in NEW_FEATURES)
        new_names.extend('cb_' + name for name in NEW_FEATURES)
    return np.column_stack([matrix, *extra]).astype(np.float32), names + new_names


def choose(trials):
    eligible = [t for t in trials if t['oof']['paired']['mean_delta'] > 0
                and t['forward']['paired']['mean_delta'] > 0]
    return max(eligible, key=lambda t: min(t['oof']['paired']['mean_delta'],
                                         t['forward']['paired']['mean_delta'])) if eligible else None


def run(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    locked = json.loads((gate.RUN / 'lock.json').read_text())
    if locked['winner'] != 'feed_gate' or identity(Path(locked['weights']['path'])) != locked['weights']:
        raise ValueError('Original feed gate changed')
    audit = json.loads((gate.RUN / 'audit.json').read_text())
    if identity(gate.RUN / 'holdout.parquet') != audit['scores']:
        raise ValueError('Original gate holdout changed')
    write_json(args.output / 'protocol.json', {
        'gate': identity(gate.RUN / 'lock.json'), 'new_cb': identity(CB),
        'recipes': RECIPES, 'linear_penalty': .075, 'blend_weights': WEIGHTS, 'blend_methods': METHODS,
        'selection': 'Choose largest minimum OOF/forward gain vs original gate, requiring both positive. Otherwise retain original gate. Freeze before late evaluation.',
        'limitation': 'Reuses historical final-layer OOF and upstream models; not fresh nested validation. Late labels already inspected in previous work.',
        'code': {name: identity(Path(name)) for name in ['avito_gate_catboost.py', 'avito_v6_upgrade.py',
                 'avito_v7_gate.py', 'avito_v5_domain_logit.py', 'avito_blend.py', 'avito_eval.py']},
    })
    raw = load_new()
    with np.load(DIR / 'counts.npz') as archive, threadpool_limits(limits=2):
        state = Inputs(archive)
        batch = merge(list(inputs('dev', state)))
        rows = join_new(batch, raw.filter(pl.col('timestamp') < DEV_END))
        sources = gate.load_sources('dev', locked.get('joint'), locked.get('complement'))
        folds = user_folds(batch.meta)
        times = batch.meta.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy()
        later = batch.meta['timestamp'].to_numpy() >= np.median(times)
        old_oof = np.empty(len(batch.meta), np.float32)
        reference = np.empty_like(old_oof)
        oof = {name: np.empty_like(old_oof) for name in RECIPES}
        for index in range(4):
            test = (folds == index) if index < 3 else later
            _, old = gate.fit_baseline(batch, ~test)
            baseline_x, baseline_names = gate.design(batch, old, sources, 'feed_gate')
            baseline = fit(baseline_x, old, batch.meta, ~test, baseline_names, penalty=.075)
            incumbent = predict(baseline_x, old, baseline).astype(np.float32)
            predictions = {}
            for name in RECIPES:
                x, names = design(batch, old, sources, rows, name)
                model = fit(x, old, batch.meta, ~test, names, penalty=.075)
                predictions[name] = predict(x[test], old[test], model).astype(np.float32)
            if index < 3:
                old_oof[test], reference[test] = old[test], incumbent[test]
                for name in RECIPES:
                    oof[name][test] = predictions[name]
            else:
                original_forward, reference_forward, forward = old[test], incumbent[test], predictions
            print(f'gate extension: early check {index + 1}/4 complete', flush=True)
        for part, meta, original, values in [
            ('oof', batch.meta, old_oof, reference),
            ('forward', batch.meta.filter(later), original_forward, reference_forward),
        ]:
            actual = per_feed_ndcg(meta['feed_id'], meta['target'], values)['ndcg'].mean()
            expected = locked['development']['feed_gate'][part]['challenger']
            if abs(actual - expected) > 1e-10:
                raise ValueError(f'Original gate {part} mismatch: {actual} vs {expected}')
        trials = []
        stored = {}
        for name in RECIPES:
            trial = {'kind': 'learned', 'recipe': name,
                     'oof': comparison(batch.meta, reference, oof[name]),
                     'forward': comparison(batch.meta.filter(later), reference_forward, forward[name])}
            trials.append(trial)
            stored[name] = oof[name]
        normalized = _normalize(rows.select('feed_id').with_columns(
            pl.Series('score', reference), rows['score'].alias('challenger')), METHODS)
        normalized_forward = _normalize(rows.filter(pl.Series(later)).select('feed_id').with_columns(
            pl.Series('score', reference_forward), rows['score'].filter(pl.Series(later)).alias('challenger')), METHODS)
        for weight in WEIGHTS[1:]:
            for method in (METHODS[:1] if weight == 1 else METHODS):
                name = f'blend_{weight}_{method}'
                values = _scores(normalized, weight, method).to_numpy()
                check = _scores(normalized_forward, weight, method).to_numpy()
                trials.append({'kind': 'blend', 'recipe': name, 'weight': weight, 'method': method,
                    'oof': comparison(batch.meta, reference, values),
                    'forward': comparison(batch.meta.filter(later), reference_forward, check)})
                stored[name] = values
        chosen = choose(trials)
        write_json(args.output / 'selection.json', {'chosen': chosen, 'trials': trials})
        selected_oof = reference if chosen is None else stored[chosen['recipe']]
        batch.meta.with_columns(pl.Series('score', selected_oof)).write_parquet(args.output / 'dev_oof.parquet')
        batch.meta.with_columns(pl.Series('score', reference)).write_parquet(args.output / 'gate_dev_oof.parquet')
        print(json.dumps({'chosen': chosen}), flush=True)
        if chosen is not None and chosen['kind'] == 'learned':
            mask = np.ones(len(batch.meta), bool)
            baseline, old = gate.fit_baseline(batch, mask)
            x, names = design(batch, old, sources, rows, chosen['recipe'])
            model = fit(x, old, batch.meta, mask, names, penalty=.075)
            np.savez(args.output / 'weights.npz', **{'baseline_' + k: v for k, v in baseline.items()},
                     **{'gate_' + k: v for k, v in model.items()})
        del batch, rows, sources, x, normalized, normalized_forward
        gc.collect()
        # No late-dependent changes to chosen or its fitted weights below.
        late_cb = raw.filter(pl.col('timestamp') >= DEV_END)
        original_gate = align(late_cb.select('feed_id', 'item_id', 'user_id', 'timestamp', 'target', 'score'),
                              pl.read_parquet(gate.RUN / 'holdout.parquet'))['challenger'].to_numpy()
        if chosen is None:
            result = original_gate
        elif chosen['kind'] == 'blend':
            frame = late_cb.select('feed_id').with_columns(
                pl.Series('score', original_gate), late_cb['score'].alias('challenger'))
            result = _scores(_normalize(frame, [chosen['method']]), chosen['weight'], chosen['method']).to_numpy()
        else:
            batch = merge(list(inputs('holdout', state)))
            rows = join_new(batch, late_cb)
            sources = gate.load_sources('holdout', locked.get('joint'), locked.get('complement'))
            old = predict(batch.design, batch.base, baseline)
            x, late_names = design(batch, old, sources, rows, chosen['recipe'])
            if names != late_names:
                raise ValueError('Late feature names differ')
            values = predict(x, old, model).astype(np.float32)
            scored = batch.meta.select('feed_id', 'item_id').with_columns(pl.Series('score', values))
            result = align(late_cb.select('feed_id', 'item_id', 'score'), scored)['challenger'].to_numpy()
        old_v6 = align(late_cb.select('feed_id', 'item_id', 'score'), pl.read_parquet('runs/v6/holdout.parquet'))['challenger'].to_numpy()
        current = align(late_cb.select('feed_id', 'item_id', 'score'),
            pl.read_parquet('runs/v6_catboost_262144_blend/val_scores.parquet').filter(pl.col('timestamp') >= DEV_END)
            .select('feed_id', 'item_id', 'score'))['challenger'].to_numpy()
        report = {'chosen': chosen, 'vs_gate': comparison(late_cb, original_gate, result),
                  'vs_v6': comparison(late_cb, old_v6, result), 'vs_blend85_15': comparison(late_cb, current, result),
                  'seconds': time.monotonic() - started}
        late_cb.select('feed_id', 'item_id', 'user_id', 'timestamp', 'target').with_columns(
            pl.Series('score', result)).write_parquet(args.output / 'holdout.parquet')
        write_json(args.output / 'holdout.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    run(parser.parse_args())
