"""Protect complete-feed sampling and exercise both actual CatBoost losses."""

import numpy as np
import polars as pl
import pytest
from catboost.utils import eval_metric

from avito_loss_experiment import YETI_LOSS, fit_variant, validate_whole_feeds
from avito_light_experiment import NAMES, compare
from avito_rank import CUTOFF, make_pool
from avito_train_selected import PARAMETERS


def test_partial_and_duplicate_candidates_are_rejected():
    selected=pl.DataFrame({'feed_id':[1,2],'candidate_count':[2,1]})
    frame=pl.DataFrame({'feed_id':[1,1,2],'item_id':[10,11,12]})
    validate_whole_feeds(frame,selected)
    with pytest.raises(ValueError,match='complete'):
        validate_whole_feeds(frame.head(2),selected)
    with pytest.raises(ValueError,match='complete'):
        validate_whole_feeds(frame.with_columns(pl.lit(10).alias('item_id')),selected)


def test_two_real_losses_preserve_metadata_and_compute_comparable_metrics(tmp_path):
    rng=np.random.default_rng(666)
    def frame(feeds,times):
        n=len(feeds)*4
        values={name:rng.normal(size=n).astype(np.float32) for name in NAMES}
        values['category_id']=np.tile([1,2,1,2],len(feeds)).astype(np.int16)
        values.update(feed_id=np.repeat(feeds,4).astype(np.int32),item_id=np.arange(n,dtype=np.int32),
                      user_id=np.repeat(feeds,4).astype(np.int32),timestamp=np.repeat(times,4).astype(np.int32),
                      target=np.tile([0,1,0,0],len(feeds)).astype(np.int8))
        return pl.DataFrame(values)
    training=frame([1,2,3,4],[CUTOFF-100]*4)
    val=frame([10,11],[CUTOFF-1,CUTOFF+1])
    pools=[make_pool(training.to_arrow(),NAMES,labels=True),
           make_pool(val.filter(pl.col('timestamp')<CUTOFF).to_arrow(),NAMES,labels=True),
           make_pool(val.to_arrow(),NAMES)]
    for name,loss in [('query','QuerySoftMax'),('yeti',YETI_LOSS)]:
        params={**PARAMETERS,'loss_function':loss,'iterations':3,'thread_count':1}
        report=fit_variant(tmp_path/name,params,*pools,val)
        assert report['iterations_trained']==3 and report['metrics']['all_val']['all']['feeds']==2
    a=pl.read_parquet(tmp_path/'query/val_scores.parquet')
    b=pl.read_parquet(tmp_path/'yeti/val_scores.parquet')
    result=compare(a,b)
    expected=eval_metric(a['target'].to_numpy(),a['score'].to_numpy(),'NDCG:type=Base',
                         group_id=a['feed_id'].to_numpy())[0]
    assert result['all_val']['baseline']['ndcg']==pytest.approx(expected)
    assert b['score'].is_finite().all() and a.drop('score').equals(b.drop('score'))
