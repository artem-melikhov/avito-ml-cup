"""Prepare a manual-review submission for the selected gate + new CatBoost."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
from threadpoolctl import threadpool_limits

from avito_blend import KEYS, apply
from avito_eval import validate_submission
from avito_item_knn import publish
from avito_neural_blend import align, identity, write_json


RUN = Path('runs/v7gate_new_catboost_submission')
EXPERIMENT = Path('runs/v7gate_new_catboost')
OUTPUT = Path('submission_v7gate_catboost_262144.parquet')
STAGES = ('joint', 'neighbor', 'gate', 'blend')


def checked(entry):
    if identity(Path(entry['path'])) != entry:
        raise ValueError(f"Locked source changed: {entry['path']}")


def setup(run):
    selection = json.loads((EXPERIMENT / 'selection.json').read_text())['chosen']
    report = json.loads((EXPERIMENT / 'holdout.json').read_text())
    if selection != report['chosen'] or selection is None or selection['kind'] != 'blend':
        raise ValueError('Expected the selected, audited blend recipe')
    gate_lock = json.loads(Path('runs/v7gate/lock.json').read_text())
    joint = json.loads(Path('runs/v7joint/lock.json').read_text())['network']
    index = json.loads(Path('runs/neighbor_rank/lock.json').read_text())['index']
    cb = json.loads(Path('runs/v6_catboost_262144_submission/verification.json').read_text())['catboost_file']
    for entry in (gate_lock['weights'], joint, index, cb):
        checked(entry)
    manifest = {'selection': selection, 'selection_source': identity(EXPERIMENT / 'selection.json'),
                'gate_lock': identity(Path('runs/v7gate/lock.json')), 'joint': joint, 'index': index, 'catboost_test': cb,
                'template': identity(Path('sample_submission.parquet')), 'code': identity(Path(__file__)),
                'policy': 'Experimental local file for manual review under current user request. Historical +0.003 release gates and source submissions remain unchanged. No training or external submission.'}
    path = run / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Export recipe changed')
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(path, manifest)
    return manifest, gate_lock


def stage(args):
    manifest, lock = setup(args.run)
    marker = args.run / f'{args.command}.json'
    if marker.exists():
        checked(json.loads(marker.read_text())['output'])
        print(f'{args.command}: verified existing output', flush=True)
        return
    if args.command == 'joint':
        import pyarrow as pa
        import torch
        from avito_v7_joint import checkpoint_predictions

        path = Path('runs/v7joint/raw_test.parquet')
        if path.exists():
            raise FileExistsError('Unverified joint test file already exists')
        torch.set_num_threads(4)
        pa.set_cpu_count(2)
        result = checkpoint_predictions(manifest['joint']['path'], 'test', 64, torch.device('cpu'))
        validate_submission(result, 'sample_submission.parquet')
        with publish(path) as temporary:
            result.write_parquet(temporary, compression='zstd')
    elif args.command == 'neighbor':
        from avito_neighbor_rank import features

        path = Path('runs/neighbor_rank/test_features.parquet')
        if path.exists():
            raise FileExistsError('Unverified neighbor test file already exists')
        with threadpool_limits(limits=1):
            features(Path('runs/neighbor_rank'), 'test')
        keys = pl.read_parquet(path, columns=KEYS).with_columns(pl.lit(0, dtype=pl.Float32).alias('score'))
        validate_submission(keys, 'sample_submission.parquet')
    elif args.command == 'gate':
        import numpy as np
        from avito_v7_gate import forecast

        for name in ('joint', 'neighbor'):
            checked(json.loads((args.run / f'{name}.json').read_text())['output'])
        with threadpool_limits(limits=2):
            late = forecast(Path('runs/v7gate'), lock, 'holdout')
            saved = pl.read_parquet('runs/v7gate/holdout.parquet')
            equal = np.array_equal(align(saved, late)['challenger'].to_numpy(), saved['score'].to_numpy())
            if not equal:
                raise ValueError('Gate late predictions are not reproduced bitwise')
            write_json(args.run / 'gate_reproduction.json', {'late_bitwise_equal': equal})
            result = forecast(Path('runs/v7gate'), lock, 'test')
        validate_submission(result, 'sample_submission.parquet')
        path = args.run / 'gate_test.parquet'
        with publish(path) as temporary:
            result.write_parquet(temporary, compression='zstd')
    else:
        checked(json.loads((args.run / 'gate.json').read_text())['output'])
        if args.output.exists():
            raise FileExistsError(args.output)
        recipe = manifest['selection']
        apply(args.run / 'gate_test.parquet', Path(manifest['catboost_test']['path']), recipe['weight'],
              args.run / 'blend_test.parquet', 'sample_submission.parquet', method=recipe['method'])
        keys = pl.read_parquet('sample_submission.parquet', columns=KEYS)
        result = keys.join(pl.read_parquet(args.run / 'blend_test.parquet'), on=KEYS,
                           how='left', validate='1:1', maintain_order='left')
        counts = validate_submission(result, 'sample_submission.parquet')
        path = args.output
        with publish(path) as temporary:
            result.write_parquet(temporary, compression='zstd')
        write_json(args.run / 'verification.json', {**counts, 'selection': recipe,
            'template_order_equal': result.select(KEYS).equals(keys), 'file': identity(path), 'bytes': path.stat().st_size})
    write_json(marker, {'output': identity(path)})
    print(f'{args.command}: completed {path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['all', *STAGES], nargs='?', default='all')
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.command == 'all':
        started = time.monotonic()
        setup(args.run)
        for name in STAGES:
            subprocess.run([sys.executable, __file__, name, '--run', str(args.run), '--output', str(args.output)], check=True)
        write_json(args.run / 'timing.json', {'seconds': time.monotonic() - started})
    else:
        stage(args)
