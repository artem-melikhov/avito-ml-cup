"""Synthetic frozen caches for the current CatBoost recipe tests."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from avito_item_knn import sha256
from avito_light_experiment import NAMES
from avito_light_features import NEW_FEATURES
from avito_rank import CUTOFF, META
from avito_train_selected import FEATURES, PARAMETERS


def fixture_project(root, monkeypatch):
    """Build two complete training feeds and one feed per validation period."""
    monkeypatch.chdir(root)
    monkeypatch.setitem(PARAMETERS, "iterations", 3)
    monkeypatch.setitem(PARAMETERS, "thread_count", 1)
    source = Path("runs/catboost_32256_54")
    previous = Path("runs/catboost_32256_light3")
    reference = previous / "light_66"
    source.mkdir(parents=True)
    reference.mkdir(parents=True)
    cutoff = CUTOFF - 7 * 86400

    def cache(feeds, times):
        values = {
            "feed_id": np.repeat(feeds, 2),
            "user_id": np.repeat([1, 2], 2),
            "timestamp": np.repeat(times, 2),
            "item_id": np.tile([101, 102], 2),
            "target": np.tile([1, 0], 2),
        }
        values.update({name: np.tile([0.2, 0.8], 2).astype(np.float32) for name in FEATURES})
        values["category_id"] = np.ones(4, dtype=np.int16)
        return pl.DataFrame(values).sort("feed_id", "item_id")

    selected = pl.DataFrame({
        "feed_id": [10, 11], "timestamp": [cutoff + 100] * 2,
        "candidate_count": [2, 2],
    })
    selected.write_parquet(source / "catboost_feeds.parquet")
    validation = cache([20, 21], [CUTOFF - 100, CUTOFF + 100])
    for part, frame in [("train", cache([10, 11], [cutoff + 100] * 2)), ("val", validation)]:
        frame.write_parquet(source / f"{part}.parquet")
        frame.select("feed_id", "item_id").with_columns(
            *[pl.lit(0, dtype=pl.Float32).alias(name) for name in NEW_FEATURES]
        ).write_parquet(previous / f"{part}_features.parquet")

    manifest = {
        "status": "complete", "train_feeds": 2, "train_rows": 4,
        "auxiliary_cutoff": cutoff,
        "selection_sha256": sha256(source / "catboost_feeds.parquet"),
        "datasets": {
            part: {"file": f"{part}.parquet", "sha256": sha256(source / f"{part}.parquet")}
            for part in ["train", "val"]
        },
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    (previous / "manifest.json").write_text(json.dumps({
        "status": "complete", "source_manifest_sha256": sha256(source / "manifest.json"),
        **{f"{part}_features_sha256": sha256(previous / f"{part}_features.parquet")
           for part in ["train", "val"]},
    }))
    (reference / "model.cbm").write_bytes(b"fixture reference model; checksum only")
    validation.select(META + ["target"]).with_columns(
        pl.Series("score", [1.0, 0.0, 1.0, 0.0], dtype=pl.Float32)
    ).write_parquet(reference / "val_scores.parquet")
    (reference / "metrics.json").write_text(json.dumps({
        "features": NAMES, "parameters": PARAMETERS,
        "selection_sha256": manifest["selection_sha256"],
        "model_sha256": sha256(reference / "model.cbm"),
        "scores_sha256": sha256(reference / "val_scores.parquet"),
    }))
    return SimpleNamespace(source=source, reference=reference)
