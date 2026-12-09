"""Export test predictions for the frozen v6 + large CatBoost blend."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_blend import KEYS, apply
from avito_data import CompetitionData
from avito_eval import validate_submission
from avito_features import _ragged, required_columns
from avito_item_knn import ItemKNNIndex, publish, sha256
from avito_large_train import frame_features
from avito_light_experiment import NAMES
from avito_neural_blend import identity, write_json
from avito_rank import META, make_pool
from avito_train_selected import FrozenPriors


def inference_features(table: pa.Table, bank, index: ItemKNNIndex, prior: FrozenPriors) -> pl.DataFrame:
    """Reuse the training feature recipe, ignoring any supplied target values."""
    if 'target' in table.column_names:
        table = table.drop(['target'])
    offsets, items = _ragged(table['item_id'])
    # frame_features carries target as metadata only. Supply inert metadata;
    # no target column is requested from test, or exposed to feature functions.
    dummy = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()),
                                    pa.array(np.zeros(len(items), dtype=np.int8)))
    return frame_features(table.append_column('target', dummy), bank, index, prior).drop('target')


def verify_inputs(model_run: Path, blend_run: Path, v6_test: Path) -> dict:
    training = json.loads((model_run / 'training.json').read_text())
    priors = json.loads((model_run / 'priors.json').read_text())
    knn = json.loads((model_run / 'knn.json').read_text())
    protocol = json.loads((model_run / 'protocol.json').read_text())
    selection_path = blend_run / 'selection.json'
    verification = json.loads((blend_run / 'verification.json').read_text())
    manifest = json.loads((blend_run / 'manifest.json').read_text())
    if identity(selection_path) != verification['selection']:
        raise ValueError('Locked blend selection changed')
    selection = json.loads(selection_path.read_text())['selected']
    if not 0 <= selection['catboost_weight'] <= 1 or selection['method'] not in ('percentile', 'zscore'):
        raise ValueError('Invalid locked blend recipe')
    if manifest['catboost'] != identity(model_run / 'val_scores.parquet'):
        raise ValueError('CatBoost validation source differs from blend experiment')
    expected = {'model.cbm': training['model_sha256'], 'val_scores.parquet': training['scores_sha256'],
                'early_prior.npz': priors['sha256'], 'index.npz': knn['index_sha256']}
    for name, digest in expected.items():
        if sha256(model_run / name) != digest:
            raise ValueError(f'CatBoost artifact changed: {name}')
    for name in ('avito_large_train.py', 'avito_features.py', 'avito_item_knn.py',
                 'avito_light_features.py', 'avito_train_selected.py'):
        if sha256(Path(name)) != protocol['code_sha256'][name]:
            raise ValueError(f'Training feature code changed: {name}')
    for name in ('avito_blend.py', 'avito_eval.py'):
        if identity(Path(name)) != manifest['code'][name]:
            raise ValueError(f'Blend implementation changed: {name}')
    historical = json.loads(Path('runs/v6/submission.json').read_text())
    if sha256(v6_test) != historical['source']['sha256']:
        raise ValueError('Original v6 test predictions changed')
    return {'selection': selection, 'selection_source': identity(selection_path),
            'catboost': {name: identity(model_run / name) for name in expected},
            'v6_test': identity(v6_test), 'feature_code_sha256': protocol['code_sha256']}


def ordered_blend(v6: Path, catboost: Path, recipe: dict, template: Path, staging: Path) -> pl.DataFrame:
    """Apply the same normalization and tie rule as the validation experiment."""
    apply(v6, catboost, recipe['catboost_weight'], staging, template, method=recipe['method'])
    predictions = pl.read_parquet(staging)
    keys = pl.read_parquet(template, columns=KEYS)
    result = keys.join(predictions, on=KEYS, how='left', validate='1:1', maintain_order='left')
    validate_submission(result, template)
    return result


def run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = verify_inputs(args.model_run, args.blend_run, args.v6_test)
    args.run.mkdir(parents=True, exist_ok=False)
    write_json(args.run / 'manifest.json', {**inputs, 'template': identity(args.template),
        'archive_bytes': args.archive.stat().st_size,
        'code': identity(Path(__file__)), 'batch_feeds': 128,
        'policy': 'Frozen model, early source priors/itemKNN, locked blend selection; test labels are never read.'})
    model = CatBoostRanker().load_model(args.model_run / 'model.cbm')
    if model.feature_names_ != NAMES:
        raise ValueError('Model feature names/order differ')
    prior = FrozenPriors.load(args.model_run / 'early_prior.npz')
    protocol = json.loads((args.model_run / 'protocol.json').read_text())
    if prior.cutoff != protocol['cutoff']:
        raise ValueError('Frozen prior cutoff differs')
    index = ItemKNNIndex.load(args.model_run / 'index.npz')
    data = CompetitionData(args.archive)
    columns = list(dict.fromkeys(META + required_columns('context', include_history_types=True)))
    if 'target' in columns:
        raise ValueError('Inference cannot request labels')
    predictions = []
    with threadpool_limits(limits=2):
        bank = data.embeddings('test')
        for number, (name, table) in enumerate(data.iter_shards('test', columns), 1):
            for batch in table.to_batches(max_chunksize=128):
                frame = inference_features(pa.Table.from_batches([batch]), bank, index, prior)
                scores = model.predict(make_pool(frame.to_arrow(), NAMES), thread_count=6)
                predictions.append(frame.select(KEYS).with_columns(pl.Series('score', scores, dtype=pl.Float32)))
            print(json.dumps({'shard': number, 'name': name, 'candidate_rows': sum(len(p) for p in predictions)}), flush=True)
    catboost = pl.concat(predictions)
    cb_checks = validate_submission(catboost, args.template)
    cb_path = args.run / 'catboost_test.parquet'
    catboost.write_parquet(cb_path, compression='zstd')
    result = ordered_blend(args.v6_test, cb_path, inputs['selection'], args.template, args.run / 'blend_test.parquet')
    with publish(args.output) as temporary:
        result.write_parquet(temporary, compression='zstd')
    checks = {'catboost': cb_checks, 'submission': validate_submission(args.output, args.template),
              'template_order_equal': result.select(KEYS).equals(pl.read_parquet(args.template, columns=KEYS)),
              'catboost_file': identity(cb_path), 'submission_file': identity(args.output),
              'selection': inputs['selection'], 'seconds': time.monotonic() - started}
    write_json(args.run / 'verification.json', checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('competition.zip'))
    parser.add_argument('--model-run', type=Path, default=Path('runs/catboost_262144_66_t4'))
    parser.add_argument('--blend-run', type=Path, default=Path('runs/v6_catboost_262144_blend'))
    parser.add_argument('--v6-test', type=Path, default=Path('runs/v6/test.parquet'))
    parser.add_argument('--template', type=Path, default=Path('sample_submission.parquet'))
    parser.add_argument('--run', type=Path, default=Path('runs/v6_catboost_262144_submission'))
    parser.add_argument('--output', type=Path, default=Path('submission_v6_catboost_262144.parquet'))
    run(parser.parse_args())
