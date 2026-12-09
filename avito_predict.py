"""Reproduce the locked submission from the official archive and fitted models."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from avito_eval import validate_submission


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("competition.zip"))
    parser.add_argument("--template", type=Path, default=Path("sample_submission.parquet"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cache", type=Path, default=Path(".avito_cache"))
    parser.add_argument("--output", type=Path, default=Path("submission.parquet"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output already exists; choose a new --output path.")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    models = args.models.resolve()
    recipe = json.loads((models / "deploy.json").read_text())
    for filename, checksum in recipe["sha256"].items():
        if digest(models / filename) != checksum:
            raise ValueError(f"Model file checksum mismatch: {filename}")
    args.cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               POLARS_MAX_THREADS=str(args.threads))
    root = Path(__file__).resolve().parent

    def run(script, *arguments):
        subprocess.run([sys.executable, str(root / script), *map(str, arguments)],
                       check=True, env=env)

    with tempfile.TemporaryDirectory(dir=args.cache) as directory:
        work = Path(directory)
        raw_features = work / "features.parquet"
        run("avito_rank.py", "prepare", "test", "--archive", args.archive, "--cache", args.cache,
            "--features", "context", "--output", raw_features)
        tables = {"none": raw_features}

        def table_for(prior):
            if prior not in tables:
                table = work / f"features_{prior}.parquet"
                script = {"full": "avito_full_prior.py", "sampled": "avito_prior.py"}[prior]
                run(script, "augment", "--prior", models / f"{prior}_prior.npz",
                    "--input", raw_features, "--output", table)
                tables[prior] = table
            return tables[prior]

        base = work / "tree.parquet"
        run("avito_rank.py", "predict", "--model", models / "tree.cbm", "--template", args.template,
            "--input", table_for(recipe["tree_prior"]), "--output", base, "--threads", args.threads)
        extra = []
        if recipe["neural"]:
            neural = work / "neural.parquet"
            run("avito_neural.py", "--archive", args.archive, "--cache", args.cache,
                "--threads", recipe.get("neural_threads", 2), "predict", "--model", models / "neural.pt",
                "--output", neural)
            extra.extend(["--neural", neural])
        if recipe["adapt"]:
            adapted = work / "adapted.parquet"
            run("avito_adapt.py", "predict", "--mode", "adapted", "--model", models / "adapted.cbm",
                "--input", table_for("full"), "--template", args.template,
                "--threads", args.threads, "--output", adapted)
            extra.extend(["--adapt", adapted])
        run("avito_final.py", "apply", "--manifest", models / "manifest.json",
            "--base", base, *extra, "--template", args.template, "--output", args.output)
    print(json.dumps(validate_submission(args.output, args.template)))


if __name__ == "__main__":
    main()
