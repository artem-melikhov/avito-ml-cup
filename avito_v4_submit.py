"""Combine the tested transitions ranker with the frozen v2 neural network."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from avito_eval import validate_submission
from avito_final import combine, file_id, scores, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/semantic_transitions"))
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--output", type=Path, default=Path("submission_v4.parquet"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads((args.run / "comparison.json").read_text())
    model_hash = file_id(args.run / "model.cbm")["sha256"]
    tree = args.tree or args.run / "test_tree.parquet"
    metadata = pq.read_schema(tree).metadata or {}
    if model_hash != report["model_sha256"] or metadata.get(b"v4_model_sha256") != model_hash.encode():
        raise ValueError("The test predictions and local evaluation must use the same fitted model")
    if (metadata.get(b"v4_part") != b"test"
            or metadata.get(b"v4_features_sha256") != file_id(args.run / "test_features.parquet")["sha256"].encode()
            or metadata.get(b"v4_base_sha256") != file_id(".avito_cache/test_fullprior.parquet")["sha256"].encode()):
        raise ValueError("The test prediction inputs do not match the recorded feature files")
    if report["neural_weight"] != 0.25 or report["method"] != "percentile":
        raise ValueError("Unexpected blend recipe")
    v2_path = Path("submission_v2.parquet")
    if file_id(v2_path)["sha256"] != report["reference_submission_sha256"]:
        raise ValueError("The previous submission differs from the evaluated reference")
    neural = scores("runs/second/neural/test.parquet")
    rebuilt = combine(scores("runs/fullprior/submission.parquet"), neural, 0.25, "percentile")
    original = scores(v2_path)
    keyed = original.join(rebuilt, on=["feed_id", "item_id"], validate="1:1", suffix="_rebuilt")
    if len(keyed) != len(original) or len(keyed) != len(rebuilt) or not (keyed["score"] == keyed["score_rebuilt"]).all():
        raise ValueError("The frozen test components do not reproduce the previous submission")
    del keyed, original, rebuilt
    submission = combine(scores(tree), neural, 0.25, "percentile")
    template = Path("sample_submission.parquet")
    counts = validate_submission(submission, template)

    def save(temp):
        submission.write_parquet(temp, compression="zstd")
        if validate_submission(temp, template) != counts:
            raise ValueError("Submitted row or feed counts changed after writing")

    write_new(args.output, save)
    print(json.dumps({**counts, "output": file_id(args.output), "recommended": report["recommended"]}))


if __name__ == "__main__":
    main()
