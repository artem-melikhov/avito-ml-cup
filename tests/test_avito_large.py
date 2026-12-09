"""Exact cointeraction counts, nested selection and CatBoost disk/quantization parity."""

import itertools
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from catboost import CatBoostRanker, Pool

from avito_large_data import (count_stage, pack_user_items, requested_pairs,
                              role_pairs, role_pair_count, select_nested)
from avito_large_train import bind_protocol, verify_stage, merge_stage, quantize_stage, reuse_reference_features
from avito_item_knn import ItemKNNIndex, _lookup_pair, sha256
from avito_light_experiment import NAMES
from avito_rank import make_pool
from avito_train_selected import PARAMETERS
from avito_train_selected import FEATURES as ORIGINAL_FEATURES
from avito_light_features import add_light_features


def test_nested_selection_retains_all_baseline_and_is_order_independent():
    meta=pl.DataFrame({'feed_id':[1,2,3,4,5,6],'timestamp':[9,10,11,12,13,14]})
    baseline=meta.filter(pl.col('feed_id').is_in([2,5]))
    a=select_nested(meta,baseline,4,10)
    b=select_nested(meta.reverse(),baseline.reverse(),4,10)
    assert a.equals(b) and set([2,5]).issubset(a['feed_id'].to_list())
    assert a['timestamp'].min()>=10 and len(a)==4


def test_role_pairs_and_weights_equal_independent_user_set_intersections(tmp_path):
    profiles={1:[1,2,3],2:[2,3,4],3:[1,3,4],4:[2,4]}
    keys=np.unique(np.concatenate([pack_user_items(np.full(len(items),user),np.array(items))
                                  for user,items in profiles.items()]))
    support=np.zeros(5,np.uint32)
    for items in profiles.values():support[items]+=1
    roles=np.array([0,1,3,2,1],np.uint8)
    requested=np.array([(1<<32)|3,(2<<32)|3,(3<<32)|4],np.uint64)
    np.save(tmp_path/'profiles.npy',keys);np.save(tmp_path/'roles.npy',roles)
    np.save(tmp_path/'support.npy',support);np.save(tmp_path/'requested_pairs.npy',requested)
    count_stage(tmp_path);index=ItemKNNIndex.load(tmp_path/'index.npz')
    for a,b in [(1,3),(2,3),(3,4)]:
        expected=sum(a in items and b in items for items in profiles.values())
        score,count=_lookup_pair(a,b,index.keys,index.cosine,index.common_users)
        assert count==expected
        np.testing.assert_allclose(score,expected/np.sqrt(float(support[a])*support[b]),rtol=1e-6)
    offsets=np.array([0,3,6]);items=np.array([1,2,3,2,3,4],np.int32)
    independent=[]
    for seq in [items[:3],items[3:]]:
        independent += [(int(a)<<32)|int(b) for a,b in itertools.combinations(seq,2)
                        if ((roles[a]&1) and (roles[b]&2)) or ((roles[a]&2) and (roles[b]&1))]
    assert sorted(role_pairs(offsets,items,roles).tolist())==sorted(independent)
    assert role_pair_count(offsets,items,roles)==len(independent)


def test_requested_pair_filter_uses_first32_and_supported_endpoints():
    offsets=np.array([0,3]);items=np.array([1,2,9],np.int32)
    history=np.array([2]*32+[3],np.int32);hoff=np.array([0,33])
    pairs=np.unique(requested_pairs(offsets,items,hoff,history,np.array([0,2,3,4],np.uint32)))
    np.testing.assert_array_equal(pairs,np.array([(1<<32)|2],np.uint64))
    assert pack_user_items(np.array([0,1,2]),np.array([1,0,3])).tolist()==[(2<<32)|3]


def test_sorted_tsv_quantized_pool_matches_native_training(tmp_path):
    rng=np.random.default_rng(666);n=48
    columns={name:rng.normal(size=n).astype(np.float32) for name in NAMES}
    columns['category_id']=np.tile([1,2,3,2],12).astype(np.int16)
    columns.update(feed_id=np.repeat(np.arange(12,dtype=np.int32),4),item_id=np.arange(n,dtype=np.int32),
                   target=np.tile([1,0,0,0],12).astype(np.int8))
    frame=pl.DataFrame(columns)
    folder=tmp_path/'feature_chunks';folder.mkdir()
    chunks=[]
    for i,part in enumerate([frame[24:],frame[:24]]):
        path=folder/f'{i}.parquet';part.write_parquet(path)
        chunks.append({'file':str(path.relative_to(tmp_path)),'sha256':sha256(path),'rows':len(part)})
    (tmp_path/'features.json').write_text(json.dumps({'files':chunks,'rows':n}))
    args=SimpleNamespace(run=tmp_path);merge_stage(args);quantize_stage(args)
    quantized=Pool('quantized://'+str(tmp_path/'train.quantized'))
    native=make_pool(frame.to_arrow(),NAMES,labels=True)
    params={**PARAMETERS,'iterations':3,'thread_count':1}
    a=CatBoostRanker(**params);a.fit(native,verbose=False)
    b=CatBoostRanker(**params);b.fit(quantized,verbose=False)
    predict=make_pool(frame.to_arrow(),NAMES)
    np.testing.assert_array_equal(a.predict(predict),b.predict(predict))


def test_resume_rejects_recipe_drift_and_corrupted_completed_arrays(tmp_path):
    bind_protocol(tmp_path,{'feeds':262144,'source':'frozen'})
    bind_protocol(tmp_path,{'feeds':262144,'source':'frozen'})
    with pytest.raises(ValueError,match='identity'):
        bind_protocol(tmp_path,{'feeds':131072,'source':'frozen'})
    np.save(tmp_path/'profiles.npy',np.array([1],np.uint64))
    np.save(tmp_path/'support.npy',np.array([1],np.uint32))
    (tmp_path/'profiles.json').write_text(json.dumps({'profile_sha256':sha256(tmp_path/'profiles.npy'),
                                                    'support_sha256':sha256(tmp_path/'support.npy')}))
    verify_stage(tmp_path,'profiles')
    (tmp_path/'support.npy').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        verify_stage(tmp_path,'profiles')


def test_one_ulp_tie_drift_reuses_cache_but_material_or_unexplained_changes_fail():
    values={name:np.zeros(4,np.float32) for name in ORIGINAL_FEATURES}
    values.update(feed_id=np.ones(4,np.int32),item_id=np.arange(4,dtype=np.int32),
                  user_id=np.ones(4,np.int32),timestamp=np.ones(4,np.int32),target=np.array([1,0,0,0],np.int8),
                  category_id=np.ones(4,np.int16),hist_cosine_max_32=np.array([.5,.5,.2,.1],np.float32))
    base=pl.DataFrame(values);reference=add_light_features(base)
    perturbed=base.with_columns(pl.Series('hist_cosine_max_32',np.array([np.nextafter(np.float32(.5),np.float32(1)),.5,.2,.1],np.float32)))
    frame=add_light_features(perturbed)
    restored,delta,counts=reuse_reference_features(frame,reference)
    assert restored.equals(reference)
    assert delta['hist_cosine_max_32']<1e-6 and counts['hist_cosine_max_32_category_percentile']>0
    with pytest.raises(ValueError,match='scalar audit'):
        reuse_reference_features(frame.with_columns(pl.lit(.9).alias('hist_centroid_cosine_8')),reference)
    with pytest.raises(ValueError,match='midrank'):
        reuse_reference_features(reference.with_columns(pl.lit(.123).alias('hist_cosine_max_32_feed_percentile')),reference)
    with pytest.raises(ValueError,match='midrank'):
        reuse_reference_features(frame.with_columns(pl.lit(.123).alias('hist_cosine_max_32_feed_percentile')),reference)
