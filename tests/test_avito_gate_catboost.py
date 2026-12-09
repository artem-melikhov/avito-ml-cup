import numpy as np
import polars as pl

from avito_gate_catboost import choose, design
from avito_v6_stack import Batch
from avito_v7_gate import EXPERTS


def test_choose_requires_both_checks_and_maximizes_smaller_gain():
    def trial(name, a, b):
        return {'recipe': name, 'oof': {'paired': {'mean_delta': a}},
                'forward': {'paired': {'mean_delta': b}}}
    assert choose([trial('bad', .01, -.001)]) is None
    assert choose([trial('a', .01, .001), trial('b', .002, .003)])['recipe'] == 'b'


def test_gate_signal_is_label_free_and_stays_inside_each_feed():
    meta = pl.DataFrame({'feed_id': [1] * 3 + [2] * 3, 'item_id': list(range(6)),
                         'target': [1, 0, 0, 0, 1, 0]})
    names = [*EXPERTS, 'zero_prior']
    rng = np.random.default_rng(666)
    batch = Batch(meta, rng.normal(size=(6, len(names))).astype(np.float32),
                  np.zeros(6, np.float32), names)
    old = np.arange(6, dtype=np.float32)
    sources = [meta.select('feed_id', 'item_id').with_columns(pl.Series('score', rng.normal(size=6)))
               for _ in range(2)]
    rows = meta.with_columns(pl.Series('score', [1., 0., 2., 2., 0., 1.]))
    first, cols = design(batch, old, sources, rows, 'gate_cb')
    changed, _ = design(batch, old, sources, rows.with_columns(
        (1 - pl.col('target')).alias('target'),
        pl.when(pl.col('feed_id') == 2).then(-pl.col('score')).otherwise(pl.col('score')).alias('score')), 'gate_cb')
    np.testing.assert_array_equal(first[:3], changed[:3])
    assert np.isfinite(first).all() and len(cols) == first.shape[1]
