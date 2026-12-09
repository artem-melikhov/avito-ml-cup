"""Estimate relevance from position-matched candidates in similar train feeds."""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import per_feed_ndcg, validate_submission
from avito_features import _ragged
from avito_final import DEV_END, DEV_START, HOLDOUT_END, file_id, write_json, write_new
from avito_rank import atomic_output
from avito_v5_domain_logit import fit, predict
from avito_v6_semantic import EVENT, HISTORY, ITEM, context_indices, contexts, gather, unit
from avito_v7_compare import DIR, Inputs, evaluate, inputs, merge, ref_scores, with_signal
from avito_v6_stack import report


RUN = Path("runs/neighbor_rank")
REFERENCE = Path("runs/v7slate/v6_dev.parquet")
V6_HOLDOUT = Path("runs/v6/holdout.parquet")
V6_SUBMISSION = Path("submission_v6.parquet")
MIN_DELTA = .003
SEED = 1119
TOP = 96
KEYS = ["feed_id", "item_id"]
WIDTHS = (24, 24, 12)
PROFILE = ["user_embedding", HISTORY, EVENT]
FEATURES = (
    "score", "neighbor_contrast24", "neighbor_contrast_sharp", "neighbor_positive",
    "neighbor_negative", "neighbor_excess", "neighbor_category_excess",
    "neighbor_match_max", "neighbor_match_mean",
)


@njit
def match(off, item, pos, cat, label):
    """Keep up to two positives, each with two negatives from nearby positions."""
    picked = np.full((len(off) - 1, 6), -1, np.int32)
    for row in range(len(picked)):
        start, end = off[row], off[row + 1]
        count = 0
        for positive in range(start, end):
            if not label[positive] or item[positive] < 0:
                continue
            first, second = -1, -1
            best, next_best = 1000, 1000
            for negative in range(start, end):
                if label[negative] or item[negative] < 0:
                    continue
                gap = abs(int(pos[positive]) - int(pos[negative]))
                if gap > 24:
                    continue
                cost = gap + (0 if cat[positive] == cat[negative] else 6)
                if cost < best:
                    second, next_best = first, best
                    first, best = negative, cost
                elif cost < next_best:
                    second, next_best = negative, cost
            if second >= 0:
                picked[row, count] = positive
                picked[row, count + 1] = first
                picked[row, count + 2] = second
                count += 3
                if count == picked.shape[1]:
                    break
    return picked


def training_rows(data, shards):
    rng = np.random.default_rng(SEED)
    all_shards = data.shards("train")
    selected = [all_shards[i] for i in np.sort(rng.choice(len(all_shards), shards, replace=False))]
    source = data.embeddings("train")
    columns = ["feed_id", "user_id", ITEM, "pos", "category_id", "target", *PROFILE]
    for start in range(0, len(selected), 24):
        subsample = []
        for _, table in data.iter_shards("train", columns, selected[start:start + 24]):
            if len(table) > 4096:
                table = table.take(np.sort(rng.choice(len(table), 4096, replace=False)))
            offsets, indexes = _ragged(table[ITEM])
            pos, cat, target = [_ragged(table[name])[1] for name in ("pos", "category_id", "target")]
            matched = match(offsets, indexes, pos, cat, target)
            keep = matched[:, 0] >= 0
            if not np.any(keep):
                continue
            rows = matched[keep]
            table = table.filter(pa.array(keep))
            history = context_indices(table)
            users = _ragged(table["user_embedding"])[1].reshape(-1, 128)
            subsample.append((np.where(rows >= 0, indexes[np.maximum(rows, 0)], -1),
                              np.where(rows >= 0, cat[np.maximum(rows, 0)], -1),
                              history, users, table["user_id"].to_numpy()))
        refs = [pa.table({
            ITEM: pa.FixedSizeListArray.from_arrays(matched.ravel(), 6),
            HISTORY: pa.FixedSizeListArray.from_arrays(history.ravel(), 24),
        }) for matched, _, history, _, _ in subsample]
        bank = compact_embeddings(source, refs)
        for matched, category, history, users, user_ids in subsample:
            compact = np.empty((len(users), 3, 128), dtype=np.float16)
            for lo in range(0, len(users), 768):
                hi = lo + 768
                compact[lo:hi] = contexts(users[lo:hi], history[lo:hi], bank)
            examples = np.zeros((*matched.shape, 128), dtype=np.int8)
            valid = matched >= 0
            examples[valid] = bank[matched[valid]]
            yield compact, examples, category, user_ids, valid
        print(f"Indexed candidates from {min(len(selected), start + 24)}/{len(selected)} train shards", flush=True)


def learn_projection(profiles):
    sample = profiles[np.random.default_rng(SEED).choice(len(profiles), min(50000, len(profiles)), replace=False)]
    means, axes = [], []
    for index, width in enumerate(WIDTHS):
        block = sample[:, index].astype(np.float32)
        block = block[np.any(block != 0, axis=1)]
        means.append(block.mean(axis=0))
        shifted = block - means[-1]
        variance, basis = np.linalg.eigh(shifted.T @ shifted / len(shifted))
        # Partial whitening prevents common directions from taking over cosine.
        axes.append((basis[:, -width:] / np.maximum(variance[-width:], .003)**.2).astype(np.float32))
    return np.stack(means), axes


def encode(profiles, means, axes):
    parts = []
    for i, weight in enumerate((.50, .35, .15)):
        values = profiles[:, i].astype(np.float32)
        encoded = unit((values - means[i]) @ axes[i])
        encoded[~np.any(values, axis=1)] = 0
        parts.append(encoded * np.float32(np.sqrt(weight)))
    return unit(np.column_stack(parts))


def build(run, shards):
    pieces = list(training_rows(CompetitionData(), shards))
    profiles, examples, categories, users, valid = [
        np.concatenate([values[i] for values in pieces]) for i in range(5)
    ]
    del pieces
    means, axes = learn_projection(profiles)
    vectors = encode(profiles, means, axes)
    del profiles
    # This coarse index selects clusters, then exact cosine reranks their members.
    count = min(256, max(8, len(vectors) // 100))
    rng = np.random.default_rng(SEED)
    sample = vectors[rng.choice(len(vectors), min(len(vectors), 40000), replace=False)]
    model = MiniBatchKMeans(n_clusters=count, n_init=1, batch_size=4096, max_iter=14,
                            random_state=SEED).fit(sample)
    labels = model.predict(vectors)
    with atomic_output(run / "index.npz") as path, path.open("wb") as sink:
        np.savez(sink, means=means, **{f"projection_{i}": value for i, value in enumerate(axes)},
                 vectors=vectors, examples=examples, categories=categories, users=users, valid=valid,
                 centers=model.cluster_centers_, labels=labels)
    write_json(run / "index.json", {"shards": shards, "matched_feeds": len(vectors),
                                   "matched_positives": int(valid[:, ::3].sum()),
                                   "clusters": count, "profile_dimensions": sum(WIDTHS)})


class Neighbors:
    def __init__(self, path):
        with np.load(path) as model:
            self.means = model["means"]
            self.axes = [model[f"projection_{i}"] for i in range(3)]
            self.vectors, self.examples = model["vectors"], model["examples"]
            self.categories, self.valid, self.users = model["categories"], model["valid"], model["users"]
            self.centers, labels = model["centers"], model["labels"]
        order = np.argsort(labels, kind="stable")
        stops = np.r_[0, np.bincount(labels, minlength=len(self.centers)).cumsum()]
        self.members = [order[a:b] for a, b in zip(stops[:-1], stops[1:])]
        self.center_norm = (self.centers ** 2).sum(axis=1)

    def search(self, query, user):
        if not np.any(query):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        distance = self.center_norm - 2 * (self.centers @ query)
        probes = np.argpartition(distance, 7)[:8]
        candidates = np.concatenate([self.members[i] for i in probes])
        # Use other users, so near-duplicate history snapshots cannot dominate pooled votes.
        candidates = candidates[self.users[candidates] != user] if user > 0 else candidates
        if not len(candidates):
            return candidates, np.empty(0, dtype=np.float32)
        closeness = self.vectors[candidates] @ query
        size = min(TOP, len(candidates))
        best = np.argpartition(closeness, -size)[-size:]
        best = best[np.argsort(-closeness[best], kind="stable")]
        return candidates[best], closeness[best]

    def score(self, slate, category, valid, query, user):
        out = np.zeros((len(slate), len(FEATURES)), dtype=np.float32)
        if not valid.any():
            return out
        rows, close = self.search(query, user)
        if not len(rows):
            return out
        pairs = self.examples[rows].reshape(-1, 3, 128)
        pair_cat = self.categories[rows].reshape(-1, 3)
        pair_valid = self.valid[rows, ::3].ravel()
        pairs, pair_cat = pairs[pair_valid], pair_cat[pair_valid]
        affinity = (slate @ unit(pairs.reshape(-1, 128)).T).reshape(len(slate), -1, 3)
        similarity = np.repeat(close, 2)[pair_valid]
        weight = np.exp(12 * (similarity - similarity.max()))

        def estimate(strength, width, by_category=False):
            eligible = np.flatnonzero(pair_valid) // 2 < width
            kernel = np.exp(strength * (affinity[:, eligible] - 1))
            if by_category:
                kernel *= np.where(category[:, None, None] == pair_cat[None, eligible], 1., .20)
            w = weight[eligible]
            positive = (kernel[:, :, 0] @ w) / w.sum()
            negative = (kernel[:, :, 1:].mean(axis=-1) @ w) / w.sum()
            return (np.log((positive + .001) / (negative + .001)), positive, negative)

        contrast, positive, negative = estimate(8, TOP)
        out[:, 0] = contrast
        out[:, 1] = estimate(8, 24)[0]
        out[:, 2] = estimate(16, TOP)[0]
        out[:, 3:7] = np.column_stack([positive, negative, positive - negative, estimate(8, TOP, True)[0]])
        out[:, 7] = affinity[:, :, 0].max(axis=1) - affinity[:, :, 1:].max(axis=(1, 2))
        out[:, 8] = (affinity[:, :, 0] - affinity[:, :, 1:].mean(axis=-1)) @ (weight / weight.sum())
        out[~valid] = 0
        return out


def features(run, period):
    index = Neighbors(run / "index.npz")
    data = CompetitionData()
    split = "test" if period == "test" else "val"
    start, stop = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    bank = np.asarray(data.embeddings(split)).copy()
    columns = [*KEYS, "timestamp", "user_id", ITEM, "category_id", *PROFILE]
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()),
                        *[(name, pa.float32()) for name in FEATURES]])
    count = covered = rows = active_feeds = 0
    with atomic_output(run / f"{period}_features.parquet") as path:
        with pq.ParquetWriter(path, schema, compression="zstd") as output:
            for _, table in data.iter_shards(split, columns):
                if split == "val":
                    stamp = table["timestamp"].to_numpy()
                    table = table.filter(pa.array((stamp >= start) & (stamp < stop)))
                if not len(table):
                    continue
                offsets, items = _ragged(table[ITEM])
                candidates = gather(bank, items)
                cats = _ragged(table["category_id"])[1]
                user = table["user_id"].to_numpy()
                profile = contexts(_ragged(table["user_embedding"])[1], context_indices(table), bank)
                queries = encode(profile, index.means, index.axes)
                values = np.empty((len(items), len(FEATURES)), dtype=np.float32)
                for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
                    values[lo:hi] = index.score(candidates[lo:hi], cats[lo:hi], items[lo:hi] >= 0,
                                                queries[i], int(user[i]))
                    active_feeds += bool(np.any(values[lo:hi]))
                output.write_table(pa.Table.from_arrays([
                    np.repeat(table["feed_id"].to_numpy(), np.diff(offsets)),
                    _ragged(table["item_id"])[1], *values.T,
                ], schema=schema))
                count += len(table)
                rows += len(items)
                covered += int((values[:, 3] > 0).sum())
    write_json(run / f"{period}_coverage.json", {"feeds": count, "rows": rows,
                                                "feeds_with_signal": active_feeds, "candidate_rows_with_signal": covered})


def top20(truth, v6, candidate):
    values = truth.join(v6.rename({"score": "v6"}), on=KEYS, validate="1:1").join(
        candidate.select(*KEYS, "score").rename({"score": "neighbor"}), on=KEYS, validate="1:1"
    )
    scores = values.with_columns(
        pl.len().over("feed_id").alias("size"),
        *[(pl.col(name).rank("max", descending=True).over("feed_id") <= 20).alias(name)
          for name in ("v6", "neighbor")],
    ).filter(pl.col("target") == 1)
    result = {}
    for name, part in (("all", scores), ("long", scores.filter(pl.col("size") > 150))):
        result[name] = part.select(
            pl.len().alias("positives"), pl.col("v6").mean(), pl.col("neighbor").mean(),
            (pl.col("v6") | pl.col("neighbor")).mean().alias("union"),
            (pl.col("neighbor") & ~pl.col("v6")).mean().alias("new_positive_fraction"),
        ).row(0, named=True)
    return result


def calibrate(run):
    if (run / "lock.json").exists():
        raise FileExistsError("The development recipe is already locked")
    path = run / "dev_features.parquet"
    predictions = run / "dev_oof.parquet"
    raw = pl.read_parquet(path)
    with np.load(DIR / "counts.npz") as source, threadpool_limits(limits=2):
        prior = merge(list(inputs("dev", Inputs(source))))
        result = evaluate(path, REFERENCE, prior, predictions_path=predictions)
        truth = prior.meta.select(*KEYS, "target")
        reference = pl.read_parquet(REFERENCE)
        result["top20"] = top20(truth, reference, raw)
        result["top20_oof"] = top20(truth, reference, pl.read_parquet(predictions))
        batch = with_signal(prior, raw)
        weights = fit(batch.design, batch.base, batch.meta, np.ones(len(batch.meta), dtype=bool), batch.names)
        with atomic_output(run / "calibration.npz") as temp, temp.open("wb") as output:
            np.savez(output, **weights)
    lock = {"index": file_id(run / "index.npz"), "weights": file_id(run / "calibration.npz"),
            "v6_holdout": file_id(V6_HOLDOUT), "v6_submission": file_id(V6_SUBMISSION),
            "features": batch.names, "dev": result, "minimum_delta": MIN_DELTA}
    write_json(run / "lock.json", lock)
    print(json.dumps(result, indent=2), flush=True)


def calibrated_scores(run, period, lock):
    for field in ("index", "weights", "v6_holdout", "v6_submission"):
        if lock[field] != file_id(lock[field]["path"]):
            raise ValueError(f"Locked input changed: {field}")
    raw = pl.read_parquet(run / f"{period}_features.parquet")
    frames = []
    with np.load(DIR / "counts.npz") as source, np.load(run / "calibration.npz") as model:
        state, weights = Inputs(source), dict(model)
        for prior in inputs(period, state):
            batch = with_signal(prior, raw)
            if batch.names != lock["features"]:
                raise ValueError("Mismatched feature schema")
            values = predict(batch.design, batch.base, weights)
            frames.append(batch.meta.select(KEYS).with_columns(pl.Series("score", values.astype(np.float32))))
    return pl.concat(frames)


def audit(run):
    lock_path = run / "lock.json"
    lock = json.loads(lock_path.read_text())
    candidate = calibrated_scores(run, "holdout", lock)
    path = run / "holdout.parquet"
    write_new(path, lambda target: candidate.write_parquet(target, compression="zstd"))
    truth = pl.read_parquet(".avito_cache/holdout_fullprior.parquet", columns=KEYS + ["user_id", "target"])
    baseline = ref_scores(truth, V6_HOLDOUT)
    picked = truth.select(KEYS).join(candidate, on=KEYS, how="left", validate="1:1", maintain_order="left")
    result = report(truth, baseline, picked["score"], n_boot=5000)
    result["reference"] = result.pop("v5")
    result["challenger"] = result.pop("v6")
    winner = per_feed_ndcg(truth["feed_id"], truth["target"], baseline)["ndcg"].mean()
    if abs(winner - 0.3780727756427108) > 1.e-9:
        raise ValueError("Could not reproduce accepted v6 on holdout")
    result.update(release=result["mean_delta"] >= MIN_DELTA, minimum_delta=MIN_DELTA,
                  lock=file_id(lock_path), scores=file_id(path))
    write_json(run / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


def export(run):
    audit_report = json.loads((run / "audit.json").read_text())
    lock = run / "lock.json"
    if (audit_report["mean_delta"] < MIN_DELTA or not audit_report["release"]
            or audit_report["lock"] != file_id(lock)
            or audit_report["scores"] != file_id(run / "holdout.parquet")):
        raise ValueError("Locked holdout gain is below +0.003 NDCG or inputs changed")
    result = calibrated_scores(run, "test", json.loads(lock.read_text()))
    counts = validate_submission(result, "sample_submission.parquet")
    output = Path("submission_v7.parquet")
    write_new(output, lambda p: result.write_parquet(p, compression="zstd"))
    write_json(run / "submission.json", {"file": file_id(output), **counts})
    print(json.dumps(counts), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["build", "dev", "holdout", "test", "calibrate", "audit", "export"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--shards", type=int, default=128)
    args = cli.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(2)
    with threadpool_limits(limits=4 if args.command == "build" else 1):
        if args.command == "build":
            build(args.run, args.shards)
        elif args.command == "calibrate":
            calibrate(args.run)
        elif args.command == "audit":
            audit(args.run)
        elif args.command == "export":
            export(args.run)
        else:
            features(args.run, args.command)


if __name__ == "__main__":
    main()
