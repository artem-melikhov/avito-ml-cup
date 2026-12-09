"""Controlled 51-vs-52 feature CatBoost experiment on the exact frozen 32,256 feeds."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
from catboost import CatBoostRanker
from threadpoolctl import threadpool_limits

from avito_eval import paired_bootstrap, per_feed_ndcg
from avito_item_knn import publish, sha256, write_json
from avito_rank import CUTOFF, META, labeled_predictions, make_pool, summarize
from avito_train_selected import FEATURES, PARAMETERS


KEYS = ["feed_id", "item_id"]


def attach_als(base: pl.DataFrame, auxiliary: pl.DataFrame) -> pl.DataFrame:
    """Missing feature rows are errors; legitimate NaN ALS scores are retained."""
    auxiliary = auxiliary.select(*KEYS, "als_score").with_columns(pl.lit(True).alias("_present"))
    result = base.join(auxiliary, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(result) != len(base) or result["_present"].null_count():
        raise ValueError("Missing ALS feature rows or changed candidate count")
    if result["als_score"].null_count() or result["als_score"].is_infinite().any():
        raise ValueError("Unexpected ALS null/inf; unavailable scores must use NaN")
    return result.drop("_present").sort(KEYS)


def fit_one(output: Path, names: list[str], training: pl.DataFrame, validation: pl.DataFrame,
            common: dict) -> dict:
    output.mkdir()
    started = time.monotonic()
    dev = validation.filter(pl.col("timestamp") < CUTOFF)
    train_pool = make_pool(training.to_arrow(), names, labels=True)
    dev_pool = make_pool(dev.to_arrow(), names, labels=True)
    model = CatBoostRanker(**PARAMETERS)
    print(json.dumps({"stage": "fit", "variant": output.name, "features": len(names),
                      "train_feeds": common["train_feeds"], "train_rows": len(training)}), flush=True)
    model.fit(train_pool, eval_set=dev_pool, early_stopping_rounds=32, use_best_model=True, verbose=25)
    del train_pool, dev_pool
    gc.collect()
    with publish(output / "model.cbm") as temporary:
        model.save_model(str(temporary))
    predictions = labeled_predictions(validation.to_arrow(),
                                      model.predict(make_pool(validation.to_arrow(), names), thread_count=6))
    with publish(output / "val_scores.parquet") as temporary:
        predictions.write_parquet(temporary)
    metrics = {"dev": summarize(predictions.filter(pl.col("timestamp") < CUTOFF)),
               "holdout": summarize(predictions.filter(pl.col("timestamp") >= CUTOFF)),
               "all_val": summarize(predictions)}
    importance = model.get_feature_importance(type="PredictionValuesChange", thread_count=6)
    write_json(output / "feature_importance.json", dict(zip(names, importance.tolist())))
    report = {"features": names, "parameters": PARAMETERS, "trees": model.tree_count_,
              "best_iteration": model.get_best_iteration(), "metrics": metrics,
              "train_feeds": common["train_feeds"], "train_rows": len(training),
              "selection_sha256": common["selection_sha256"],
              "seconds": round(time.monotonic() - started, 2),
              "model_sha256": sha256(output / "model.cbm"),
              "scores_sha256": sha256(output / "val_scores.parquet")}
    write_json(output / "metrics.json", report)
    print(json.dumps({"stage": "model_complete", "variant": output.name,
                      "trees": model.tree_count_, "metrics": {k: v["all"] for k, v in metrics.items()},
                      "seconds": report["seconds"]}), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/catboost_32256_54"))
    parser.add_argument("--als", type=Path, default=Path("runs/als_features_65536"))
    parser.add_argument("--output", type=Path, default=Path("runs/catboost_32256_als_compare"))
    args = parser.parse_args()
    source = json.loads((args.source / "manifest.json").read_text())
    auxiliary = json.loads((args.als / "manifest.json").read_text())
    if source["status"] != "complete" or auxiliary["status"] != "complete":
        raise ValueError("Source datasets or ALS features are incomplete")
    if source["parent_selection_sha256"] != auxiliary["selection_sha256"]:
        raise ValueError("ALS features use a different parent feed selection")
    if source["selection_sha256"] != sha256(args.source / "catboost_feeds.parquet"):
        raise ValueError("32k feed selection checksum mismatch")
    for info in source["datasets"].values():
        if sha256(args.source / info["file"]) != info["sha256"]:
            raise ValueError("Cached source dataset checksum mismatch")
    for part in ("catboost", "val"):
        info = auxiliary["outputs"][part]
        if sha256(args.als / info["file"]) != info["sha256"]:
            raise ValueError("ALS feature checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    selected = pl.read_parquet(args.source / "catboost_feeds.parquet")
    if len(selected) != 32256 or len(selected) != source["train_feeds"]:
        raise ValueError("Unexpected training feed selection")
    shutil.copyfile(args.source / "catboost_feeds.parquet", args.output / "catboost_feeds.parquet")
    run = {"status": "preparing", "train_feeds": len(selected), "train_rows": source["train_rows"],
           "selection_sha256": source["selection_sha256"], "source_manifest_sha256": sha256(args.source / "manifest.json"),
           "als_manifest_sha256": sha256(args.als / "manifest.json"), "baseline_features": FEATURES,
           "with_als_features": FEATURES + ["als_score"], "parameters": PARAMETERS,
           "validation_policy": "Same early-dev early stopping for both models; late labels only final metrics."}
    write_json(args.output / "manifest.json", run)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=1):
        columns = META + ["target"] + FEATURES
        training = pl.read_parquet(args.source / "train.parquet", columns=columns)
        validation = pl.read_parquet(args.source / "val.parquet", columns=columns)
        budget = training.group_by("feed_id").len().sort("feed_id")
        expected = selected.select("feed_id", pl.col("candidate_count").alias("len")).sort("feed_id")
        if len(training) != source["train_rows"] or not budget.equals(expected, null_equal=True):
            raise ValueError("Cached training rows do not match exact frozen feeds")
        if training["timestamp"].min() < source["auxiliary_cutoff"]:
            raise ValueError("CatBoost training overlaps the ALS source window")
        if (validation.filter(pl.col("timestamp") < CUTOFF)["feed_id"].n_unique() != 7543 or
                validation.filter(pl.col("timestamp") >= CUTOFF)["feed_id"].n_unique() != 6880):
            raise ValueError("Validation periods changed")
        als_train = pl.read_parquet(args.als / "catboost_features.parquet").filter(
            pl.col("feed_id").is_in(selected["feed_id"].implode()))
        training = attach_als(training, als_train)
        validation = attach_als(validation, pl.read_parquet(args.als / "val_features.parquet"))
        for part, frame in [("train", training), ("val", validation)]:
            with publish(args.output / f"{part}_52.parquet") as temporary:
                frame.write_parquet(temporary, compression="zstd")
        run.update(status="training", datasets={part: {"sha256": sha256(args.output / f"{part}_52.parquet")}
                                                for part in ("train", "val")})
        write_json(args.output / "manifest.json", run, overwrite=True)
        reports = {}
        for name, names in [("baseline_51", FEATURES), ("with_als_52", FEATURES + ["als_score"])]:
            reports[name] = fit_one(args.output / name, names, training, validation, run)
            run["completed_models"] = list(reports)
            write_json(args.output / "manifest.json", run, overwrite=True)
        reference = pl.read_parquet(args.output / "baseline_51/val_scores.parquet")
        candidate = pl.read_parquet(args.output / "with_als_52/val_scores.parquet")
        checks = reference.select(*KEYS, "target").join(candidate.select(*KEYS, pl.col("target").alias("other")),
                                                        on=KEYS, how="inner", validate="1:1")
        if len(checks) != len(reference) or len(checks) != len(candidate) or not checks["target"].equals(checks["other"]):
            raise ValueError("Prediction keys or labels changed between models")
        comparison = {}
        for part, condition in [("dev", pl.col("timestamp") < CUTOFF),
                                ("holdout", pl.col("timestamp") >= CUTOFF), ("all_val", pl.lit(True))]:
            ref, cand = reference.filter(condition), candidate.filter(condition)
            before = per_feed_ndcg(ref["feed_id"], ref["target"], ref["score"])
            after = per_feed_ndcg(cand["feed_id"], cand["target"], cand["score"])
            comparison[part] = {"baseline": reports["baseline_51"]["metrics"][part]["all"],
                                "with_als": reports["with_als_52"]["metrics"][part]["all"],
                                "paired_bootstrap": paired_bootstrap(before, after,
                                    ref.select("feed_id", "user_id").unique("feed_id"), n_boot=1000, seed=666)}
        write_json(args.output / "comparison.json", comparison)
        run.update(status="complete", comparison=comparison, seconds=round(time.monotonic() - started, 2))
        write_json(args.output / "manifest.json", run, overwrite=True)
        lines = ["# CatBoost: проверка ALS на тех же 32 256 лентах", "",
                 f"Обучающих строк: {len(training):,}. Отбор лент, все 51 исходный признак и параметры совпадают; отличие — только als_score.", "",
                 "Ранняя val используется для выбора числа деревьев, поздняя — для итогового сравнения.", "",
                 "| Проверка | Без ALS (51) | С ALS (52) | Разница NDCG | 95% интервал разницы |",
                 "|---|---:|---:|---:|---:|"]
        for part, result in comparison.items():
            ci = result["paired_bootstrap"]
            lines.append(f"| {part} | {result['baseline']['ndcg']:.6f} | {result['with_als']['ndcg']:.6f} | {ci['mean_delta']:+.6f} | [{ci['ci_low']:+.6f}; {ci['ci_high']:+.6f}] |")
        lines += ["", f"Деревьев: без ALS — {reports['baseline_51']['trees']}, с ALS — {reports['with_als_52']['trees']}.",
                  f"Обучение и сравнение заняли {run['seconds']:.1f} с. Отсутствующие оценки ALS передаются CatBoost как NaN.", ""]
        with publish(args.output / "REPORT.md") as temporary:
            temporary.write_text("\n".join(lines))
        print(json.dumps({"stage": "complete", "comparison": comparison, "seconds": run["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
