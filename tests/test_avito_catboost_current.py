"""The current recipe must train QuerySoftMax and retain the accepted baseline."""

import json
from types import SimpleNamespace

import pytest

from avito_catboost_current import PARAMETERS, load_inputs, run
from avito_train_selected import PARAMETERS as HISTORICAL_PARAMETERS
from catboost_fixture import fixture_project


def test_current_recipe_trains_once_without_changing_historical_loss(tmp_path,monkeypatch):
    old=fixture_project(tmp_path,monkeypatch)
    args=SimpleNamespace(source=old.source,reference=old.reference,output=tmp_path/'current',iterations=3)
    original=dict(HISTORICAL_PARAMETERS)
    result=run(args)
    report=json.loads((args.output/'model/metrics.json').read_text())
    assert result['status']=='complete' and result['train_feeds']==2
    assert report['parameters']['loss_function']==PARAMETERS['loss_function']
    assert report['resolved_parameters']['loss_function']=='QuerySoftMax'
    assert HISTORICAL_PARAMETERS==original and HISTORICAL_PARAMETERS['loss_function']=='QuerySoftMax'
    assert len(report['features'])==66
    assert report['train_feeds']==2 and report['train_rows']==4
    assert report['selection_sha256']==result['selection_sha256']
    assert (args.output/'train_features.parquet').read_bytes()==(old.reference.parent/'train_features.parquet').read_bytes()
    assert (args.output/'val_features.parquet').read_bytes()==(old.reference.parent/'val_features.parquet').read_bytes()
    assert result['source_manifest_sha256']==report['source_manifest_sha256']
    assert json.loads((args.output/'comparison.json').read_text())['all_val']['current']['feeds']==2


def test_current_recipe_refuses_changed_reference_predictions(tmp_path,monkeypatch):
    old=fixture_project(tmp_path,monkeypatch)
    (old.reference/'val_scores.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        load_inputs(old.source,old.reference)
