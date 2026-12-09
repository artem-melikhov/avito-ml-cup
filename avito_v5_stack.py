"""Cross-fit a choice model on early randomized feeds with train-only candidate signals."""
import argparse
import gc
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from avito_eval import validate_submission
from avito_final import file_id
from avito_v5_domain import Inputs, compare, DIR as STATE_DIR, KEYS
from avito_v5_domain_logit import batches, cross_fit, fit, predict

OUT = Path("runs/v5stack")
RANKERS = {"scaled_cb": "runs/v5scale", "scaled_xendcg": "runs/v5scale_xendcg",
           "embedding": "runs/v5embed", "exposure": "runs/v5exposure"}
RAW = {"affinity": "runs/v5affinity/{split}_choice.parquet",
       "audience": "runs/v5audience/{split}.parquet"}
REGISTRATION = {
    "rankers": RANKERS, "features": RAW, "baseline": "v2 feed-normal-score offset",
    "objective": "regularized conditional choice estimated within complete feeds",
    "ridge": .013, "folds": 3, "fold_hash_seed": 129,
    "validation": "known users grouped, anonymous feeds separate, OOF scores for all early feeds; separate forward-time check on the later half of the early block",
    "holdout": "Only keys and features are read to score the reserved block.",
}


def register():
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "manifest.json"
    if path.is_file():
        if json.loads(path.read_text()) != REGISTRATION:
            raise ValueError("Existing registration differs from this recipe")
    else:
        path.write_text(json.dumps(REGISTRATION, indent=2)+"\n")


def rank_signals(path):
    frame = pl.read_parquet(path, columns=[*KEYS,"score"])
    if frame.null_count().row(0) != (0,0,0) or not frame["score"].is_finite().all():
        raise ValueError(f"Invalid scores in {path}")
    group = pl.len().over("feed_id")
    frame = frame.with_columns(
        ((pl.col("score").rank("average").over("feed_id") - .5) / group).cast(pl.Float32).alias("q"),
        group.alias("n"),
    )
    return frame.with_columns(pl.Series("q", ndtri(frame["q"].to_numpy()).astype(np.float32)))


def align(batch, meta, name):
    if len(meta) != len(batch) or not all(meta[k].equals(batch[k]) for k in KEYS):
        raise ValueError(f"Candidate order or count mismatch for {name}")
    return batch


def enriched(split, state):
    ranks = {key: rank_signals(Path(path) / f"{split}.parquet") for key,path in RANKERS.items()}
    raw_paths = {k: Path(p.format(split=split)) for k,p in RAW.items()}
    raw_batches = {k: pq.ParquetFile(p).iter_batches(batch_size=65536,use_threads=False) for k,p in raw_paths.items()}
    pos = 0
    for meta,x,base,names in batches(split,state):
        cold = x[:,names.index("zero_prior")]
        extra = {}
        for key, frame in ranks.items():
            rows = align(frame.slice(pos,len(meta)), meta, key)
            raw = rows["score"].to_numpy()
            normal = rows["q"].to_numpy()
            extra[f"{key}_raw"] = raw
            extra[f"{key}_normal"] = normal
            extra[f"{key}_cold"] = cold*normal
            extra[f"{key}_size"] = normal*np.log((rows["n"].to_numpy()+10)/90)
        for key, generator in raw_batches.items():
            batch = align(pl.from_arrow(next(generator)),meta,key)
            for name in batch.columns:
                if name not in KEYS:
                    col = batch[name]
                    if col.dtype != pl.Float32 or col.null_count() or not col.is_finite().all():
                        raise ValueError(f"Invalid raw feature {key}/{name}")
                    extra[f"{key}_{name}"] = col.to_numpy()
        pos += len(meta)
        yield meta, np.column_stack([x,*extra.values()]).astype(np.float32,copy=False), base, [*names,*extra.keys()]
    for key, frame in ranks.items():
        if len(frame) != pos:
            raise ValueError(f"Trailing unmatched rows for {key}")
    if any(next(gen,None) is not None for gen in raw_batches.values()):
        raise ValueError("Trailing raw feature rows")


def write_scores(frame,path):
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        frame.write_parquet(tmp, compression="zstd")
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def train(state):
    data=list(enriched("dev",state))
    meta=pl.concat([p[0] for p in data])
    design=np.concatenate([p[1] for p in data])
    base=np.concatenate([p[2] for p in data])
    names=data[0][3]
    del data
    oof, model, grouped, temporal = cross_fit(design, base, meta, names)
    np.savez(OUT/"model.npz",**model)
    inputs={name:file_id(Path(path)/"dev.parquet") for name,path in RANKERS.items()}
    inputs.update({name:file_id(path.format(split="dev")) for name,path in RAW.items()})
    (OUT/"fit.json").write_text(json.dumps({"oof":grouped,"chronological":temporal,"columns":names,"inputs":inputs},indent=2)+"\n")
    write_scores(meta.select(KEYS).with_columns(pl.Series("score",oof)), OUT/"dev.parquet")


def ablate(state):
    """Remove one source at a time under identical grouping, objective and folds."""
    data = list(enriched("dev", state))
    meta = pl.concat([part[0] for part in data])
    design = np.concatenate([part[1] for part in data])
    baseline = np.concatenate([part[2] for part in data])
    names = data[0][3]
    del data
    reference = pl.read_parquet(OUT / "dev.parquet")
    align(reference, meta, "full OOF")
    users = meta["user_id"].to_numpy().astype(np.int64)
    feeds = meta["feed_id"].to_numpy().astype(np.int64)
    fold = pl.Series(np.where(users > 0, users, -(feeds + 1))).hash(seed=129).to_numpy() % 3
    results = {}
    for source in ("audience", "affinity"):
        kept = [i for i, name in enumerate(names) if not name.startswith(source + "_")]
        columns = [names[i] for i in kept]
        reduced = np.ascontiguousarray(design[:, kept])
        oof = np.empty(len(meta), dtype=np.float32)
        for index in range(3):
            validation = fold == index
            model = fit(reduced, baseline, meta, ~validation, columns)
            oof[validation] = predict(reduced[validation], baseline[validation], model)
        del reduced
        results[source] = {"excluded_columns": len(names) - len(columns),
                           "removed_minus_full": compare(meta, reference["score"].to_numpy(), oof),
                           "removed_minus_v2": compare(meta, baseline, oof)}
        print("Ablation", source, results[source], flush=True)
    (OUT / "ablation.json").write_text(json.dumps(results, indent=2) + "\n")


def apply(state,split):
    with np.load(OUT/"model.npz") as archive:
        model={k:archive[k] for k in archive}
    columns=json.loads((OUT/"fit.json").read_text())["columns"]
    result=[]
    for meta,x,base,names in enriched(split,state):
        if names!=columns:
            raise ValueError("Inference schema differs from fitted model")
        score=predict(x,base,model).astype(np.float32)
        if not np.isfinite(score).all():
            raise ValueError("Non-finite score")
        result.append(meta.select(KEYS).with_columns(pl.Series("score",score)))
    frame=pl.concat(result)
    if split=="test":
        print(validate_submission(frame,"sample_submission.parquet"),flush=True)
    write_scores(frame,OUT/f"{split}.parquet")
    print("Wrote",split,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("command", choices=["register","train","holdout","test","all","ablate"])
    cli.add_argument("--omit-scaled-cb", action="store_true",
                     help="Fit the predeclared fallback before the larger CatBoost is available")
    args = cli.parse_args()
    cmd = args.command
    if args.omit_scaled_cb:
        OUT = Path("runs/v5stack_fast")
        RANKERS = {key: value for key, value in RANKERS.items() if key != "scaled_cb"}
        REGISTRATION = {**REGISTRATION, "rankers": RANKERS,
                        "purpose": "Fallback if the larger CatBoost training cannot finish."}
    if cmd == "ablate" and not args.omit_scaled_cb:
        cli.error("Ablation applies only to the preliminary fast stack")
    register()
    if cmd!="register":
        with np.load(STATE_DIR/"counts.npz") as history:
            state=Inputs(history)
        with threadpool_limits(limits=1):
            if cmd == "ablate":
                ablate(state)
            if cmd in ("train","all"):
                train(state)
            for part in ("holdout","test"):
                if cmd in ("all",part):
                    gc.collect()
                    apply(state,part)
