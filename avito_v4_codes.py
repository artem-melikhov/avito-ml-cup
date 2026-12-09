"""Freeze a train PCA codebook and index the split-local competition embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_final import write_new, write_json


UNKNOWN_CODE = 256
BIT_WEIGHTS = np.left_shift(np.uint16(1), np.arange(8, dtype=np.uint16))
BATCH = 32768
SEED = 434
SAMPLE = 65536
RUN = Path("runs/semantic_transitions")


def norms(rows):
    return np.sqrt(np.einsum("ij,ij->i", rows, rows))


def fit(train):
    idx = np.sort(np.random.default_rng(SEED).choice(len(train), min(SAMPLE, len(train)), replace=False))
    sample = train[idx]
    sample = sample[np.any(sample, axis=1)]
    if not len(sample):
        raise ValueError("No nonzero training embeddings in sample")
    x = sample.astype(np.float64)
    x /= norms(x)[:, None]
    mean = x.mean(axis=0)
    cov = (x.T @ x) / len(x) - np.outer(mean, mean)
    cov.flat[::cov.shape[0] + 1] += 1e-13 * np.arange(cov.shape[0]) / cov.shape[0]
    _, vec = np.linalg.eigh(cov)
    axes = np.ascontiguousarray(vec[:, -8:][:, ::-1], dtype=np.float32)
    pivot = np.abs(axes).argmax(axis=0)
    axes *= np.sign(axes[pivot, np.arange(8)])
    raw = sample.astype(np.float32)
    thresholds = np.median((raw @ axes) / norms(raw)[:, None], axis=0).astype(np.float32)
    return axes, thresholds


def encode(rows, axes, thresholds):
    raw = np.asarray(rows, dtype=np.float32)
    lengths = norms(raw)
    projection = (raw @ axes) / np.maximum(lengths, 1)[:, None]
    codes = np.sum((projection >= thresholds) * BIT_WEIGHTS, axis=1, dtype=np.uint16)
    codes[lengths == 0] = UNKNOWN_CODE
    return codes


def lookup_codes(codes, indices):
    indices = np.asarray(indices)
    result = np.full(indices.shape, UNKNOWN_CODE, dtype=np.uint16)
    if not indices.size:
        return result
    if indices.dtype.kind not in "iu" or int(indices.min()) < -1 or int(indices.max()) >= len(codes):
        raise ValueError("Embedding index outside the selected split")
    keep = indices >= 0
    result[keep] = codes[indices[keep]]
    return result


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def member_id(data, split):
    with ZipFile(data.path) as archive:
        member = archive.getinfo(f"competition/{split}/item_embeddings/data.memmap")
        return f"{member.CRC:08x}:{member.file_size}"


def get_book(data, run):
    path = run / "codebook.npz"
    source = member_id(data, "train")
    if not path.exists():
        axes, thresholds = fit(data.embeddings("train"))
        def save(tmp):
            with tmp.open("wb") as stream:
                np.savez(stream, axes=axes, thresholds=thresholds, source=source, seed=SEED, sample=SAMPLE)
        write_new(path, save)
    with np.load(path, allow_pickle=False) as z:
        if str(z["source"]) != source or int(z["seed"]) != SEED or int(z["sample"]) != SAMPLE:
            raise ValueError("Stale codebook for training table")
        return z["axes"], z["thresholds"]


def prepare_split(data, run, split, axes, thresholds):
    embeddings = data.embeddings(split)
    path = run / f"{split}_codes.npy"
    marker = run / f"{split}_codes.json"
    expected = dict(source=member_id(data, split), codebook_sha256=digest(run / "codebook.npz"),
                    rows=len(embeddings))
    if marker.exists():
        meta = json.loads(marker.read_text())
        if not all(meta.get(k) == v for k, v in expected.items()) or meta["codes_sha256"] != digest(path):
            raise ValueError(f"Different saved encoding for {split}")
        return
    def save(tmp):
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(len(embeddings),))
        for i in range(0, len(out), BATCH):
            out[i:i+BATCH] = encode(embeddings[i:i+BATCH], axes, thresholds)
        out.flush()
        del out
    if not path.exists():
        write_new(path, save)
    codes = np.load(path, mmap_mode="r", allow_pickle=False)
    if codes.shape != (len(embeddings),) or codes.dtype != np.uint16:
        raise ValueError(f"Bad code shape or dtype for {split}")
    rng = np.random.default_rng(458)
    idx = np.sort(rng.choice(len(codes), min(len(codes), 2048), replace=False))
    np.testing.assert_array_equal(lookup_codes(codes, idx), encode(embeddings[idx], axes, thresholds))
    np.testing.assert_array_equal(lookup_codes(codes, [-1, 0]), [UNKNOWN_CODE, int(codes[0])])
    counts = np.zeros(UNKNOWN_CODE+1, np.int64)
    for start in range(0,len(codes),1_000_000):
        counts += np.bincount(codes[start:start+1_000_000], minlength=UNKNOWN_CODE+1)
    write_json(marker, {**expected,"codes_sha256":digest(path),"codes_histogram":counts.tolist()})
    print(f"{split}: {len(codes):,} vectors, {np.count_nonzero(counts[:-1])} buckets, "
          f"{counts[-1]:,} zero vectors", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--splits", nargs="+", choices=["train","val","test"], default=["train","val","test"])
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    data = CompetitionData()
    with threadpool_limits(limits=3):
        axes, thresholds = get_book(data,args.run)
        for split in args.splits:
            prepare_split(data,args.run,split,axes,thresholds)


if __name__ == "__main__":
    main()
