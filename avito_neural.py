"""CPU pilot of candidate-conditioned history ranking. Run train then predict.

python3 avito_neural.py train --output runs/neural --train-feeds 4096
python3 avito_neural.py predict --model runs/neural/model.pt --output runs/neural/submission.parquet

For a larger training set, use --stages to load disjoint sets of shards
successively. --resume starts a fresh optimizer from saved weights and excludes
every training shard used by that checkpoint. --epochs is the number of passes
per stage. Development feeds are shared by all stages.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
import resource
import sys
import os
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from avito_data import CompetitionData

MOSCOW = ZoneInfo("Europe/Moscow")
DEV_START = int(datetime(2026, 9, 22, tzinfo=MOSCOW).timestamp())
HOLDOUT_START = int(datetime(2026, 9, 24, tzinfo=MOSCOW).timestamp())
NUMERIC = [f"f{i}" for i in range(1, 6)]
COLUMNS = ["feed_id", "item_id", "user_id", "timestamp", "user_embedding",
           "category_id", "item_id__embedding_idx", *NUMERIC]
HISTORY = ["history__item_id__embedding_idx", "history__category_id", "history__event_type"]


@dataclass
class Feed:
    feed_id: int
    user_id: int
    timestamp: int
    item_id: np.ndarray
    category: np.ndarray
    numeric: np.ndarray
    user: np.ndarray
    items: np.ndarray
    missing: np.ndarray
    hist_items: np.ndarray
    hist_category: np.ndarray
    hist_type: np.ndarray
    target: np.ndarray | None


def flat(table, name):
    return table[name].combine_chunks().flatten().to_numpy(zero_copy_only=False)


def vectors(indices, matrix):
    values = matrix[np.maximum(indices, 0)]
    values[indices < 0] = 0
    return values


def feeds_from_table(table, matrix, history_length):
    if not len(table):
        return []
    offsets = table["item_id"].combine_chunks().offsets.to_numpy()
    lengths = np.diff(offsets)
    starts = np.r_[0, lengths.cumsum()]
    ids = flat(table, "item_id")
    cats = flat(table, "category_id")
    numeric = np.column_stack([flat(table, c) for c in NUMERIC])
    targets = flat(table, "target") if "target" in table.column_names else None
    users = flat(table, "user_embedding").reshape(-1, 128)
    feed_ids, user_ids, times = [table[c].to_numpy() for c in ("feed_id", "user_id", "timestamp")]
    indices = flat(table, "item_id__embedding_idx")
    item_vecs = vectors(indices, matrix)
    if history_length:
        history_offsets = table[HISTORY[0]].combine_chunks().offsets.to_numpy()
        hist_sizes = np.diff(history_offsets)
        retained = np.minimum(hist_sizes, history_length)
        h_starts = np.r_[0, retained.cumsum()]
        # Flatten only the first H entries of each (newest-first) history.
        h_index = (np.repeat(np.r_[0, hist_sizes.cumsum()][:-1] - h_starts[:-1], retained)
                   + np.arange(h_starts[-1]))
        h_vecs = vectors(flat(table, HISTORY[0])[h_index], matrix)
        h_cats = flat(table, HISTORY[1])[h_index]
        h_types = flat(table, HISTORY[2])[h_index]
    else:
        h_starts = np.zeros(len(table) + 1, np.int64)
        h_vecs = np.empty((0, 128), np.int8)
        h_cats = h_types = np.empty(0, np.int8)
    result = []
    for i in range(len(table)):
        c = slice(starts[i], starts[i+1])
        h = slice(h_starts[i], h_starts[i+1])
        result.append(Feed(int(feed_ids[i]), int(user_ids[i]), int(times[i]), ids[c], cats[c], numeric[c],
                           users[i], item_vecs[c], indices[c] < 0, h_vecs[h], h_cats[h], h_types[h],
                           targets[c] if targets is not None else None))
    return result


def sample_shards(names, shard_count, rng):
    if not shard_count or shard_count >= len(names):
        return list(names)
    return [names[i] for i in sorted(rng.choice(len(names), size=shard_count, replace=False))]


def iter_feeds(data, split, history_length, seed, count=0, shard_count=0, val_period="dev",
               *, labels=True, names=None):
    rng = np.random.default_rng(seed)
    if names is None:
        names = sample_shards(data.shards(split), shard_count, rng)
    cols = COLUMNS + (HISTORY if history_length else []) + (["target"] if labels and split != "test" else [])
    def tables():
        for j, name in enumerate(names):
            table = data.read_shard(name, cols)
            if split == "val":
                ts = table["timestamp"].to_numpy()
                selected = (ts >= DEV_START) & (ts < HOLDOUT_START) if val_period == "dev" else ts >= HOLDOUT_START
                table = table.take(np.flatnonzero(selected))
            if count:
                quota = count // len(names) + int(j < count % len(names))
                take = min(quota, len(table))
                if take < len(table):
                    table = table.take(np.sort(rng.choice(len(table), take, replace=False)))
            yield table

    matrix = data.embeddings(split)
    source = tables()
    if split == "train" and count:
        from avito_compact import compact_embeddings
        # Sorting the needed indices once avoids random page faults over the
        # 10 GB train mmap. Collect only the history rows actually consumed.
        source = list(source)
        indices = []
        for table in source:
            columns = {"item_id__embedding_idx": table["item_id__embedding_idx"]}
            if history_length:
                columns[HISTORY[0]] = pc.list_slice(table[HISTORY[0]], 0, history_length)
            indices.append(pa.table(columns))
        matrix = compact_embeddings(matrix, indices)
        del indices
    for table in source:
        yield feeds_from_table(table, matrix, history_length)


def batches(feeds, batch_size, rng=None):
    lengths = np.array([len(f.item_id) for f in feeds])
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        for start in range(0, len(order), batch_size):
            yield order[start:start + batch_size]
        return
    order = rng.permutation(len(feeds))
    # Shuffled buckets keep batches short while mixing feeds between epochs.
    groups = []
    for start in range(0, len(order), batch_size * 12):
        bucket = order[start:start + batch_size * 12]
        bucket = bucket[np.argsort(lengths[bucket], kind="stable")]
        groups.extend(bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size))
    for i in rng.permutation(len(groups)):
        yield groups[i]


def pack(feeds):
    b = len(feeds)
    m = max(len(f.item_id) for f in feeds)
    h = max(1, max(len(f.hist_type) for f in feeds))
    values = {
        "numeric": np.zeros((b, m, 5), np.float32),
        "user": np.stack([f.user for f in feeds]),
        "items": np.zeros((b, m, 128), np.int8), "missing": np.zeros((b, m), bool),
        "cat": np.zeros((b, m), np.int64), "valid": np.zeros((b, m), bool),
        "hist_items": np.zeros((b, h, 128), np.int8), "hist_cat": np.zeros((b, h), np.int64),
        "hist_type": np.zeros((b, h), np.int64), "hist_valid": np.zeros((b, h), bool),
        "target": np.zeros((b, m), np.float32),
    }
    for i, f in enumerate(feeds):
        c, hist = slice(0, len(f.item_id)), slice(0, len(f.hist_type))
        values["numeric"][i,c], values["items"][i,c], values["cat"][i,c] = f.numeric, f.items, f.category
        values["missing"][i,c], values["valid"][i,c] = f.missing, True
        values["hist_items"][i,hist] = f.hist_items
        values["hist_cat"][i,hist], values["hist_type"][i,hist] = f.hist_category, f.hist_type
        values["hist_valid"][i,hist] = True
        if f.target is not None:
            values["target"][i,c] = f.target
    return {k: torch.from_numpy(v) for k, v in values.items()}


class HistoryRanker(nn.Module):
    """Score each candidate using a shared user vector and optional event attention."""
    def __init__(self, history=True):
        super().__init__()
        self.history = history
        self.category = nn.Embedding(54, 8, padding_idx=0)
        self.item_projection = nn.Linear(128, 16, bias=False)
        self.user_projection = nn.Linear(128, 16, bias=False)
        if history:
            self.event_weight = nn.Embedding(11, 1, padding_idx=0)
            nn.init.zeros_(self.event_weight.weight)
            self.sim_weight = nn.Parameter(torch.tensor(5.))
            self.category_weight = nn.Parameter(torch.tensor(1.))
            self.recency_weight = nn.Parameter(torch.tensor(0.15))
        width = 5 + 5 + 1 + 1 + 8 + 16 + 16 + 16
        self.head = nn.Sequential(nn.Linear(width + (20 if history else 0), 64),
                                  nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        items = F.normalize(x["items"].float(), dim=-1)
        user = F.normalize(x["user"].float(), dim=-1)
        item_proj = self.item_projection(items * 8)
        user_proj = self.user_projection(user * 8).unsqueeze(1).expand_as(item_proj)
        numeric = x["numeric"]
        count = x["valid"].sum(1, keepdim=True).clamp_min(1)
        mean = (numeric * x["valid"].unsqueeze(2)).sum(1) / count
        cosine = (items * user[:, None, :]).sum(-1, keepdim=True)
        features = [numeric, numeric - mean[:, None, :], cosine, x["missing"].unsqueeze(2),
                    self.category(x["cat"]), item_proj, user_proj, item_proj * user_proj]
        if self.history:
            hist = F.normalize(x["hist_items"].float(), dim=-1)
            sim = torch.bmm(items, hist.transpose(1, 2))
            match = ((x["cat"].unsqueeze(2) == x["hist_cat"].unsqueeze(1)) &
                     (x["cat"].unsqueeze(2) != 0)).float()
            mask = x["hist_valid"][:, None, :]
            age = torch.arange(hist.shape[1], device=hist.device, dtype=torch.float32).log1p()
            weights = (self.sim_weight * sim + self.category_weight * match
                       + self.event_weight(x["hist_type"]).transpose(1, 2) - self.recency_weight * age)
            weights = weights.masked_fill(~mask, -1e4).softmax(-1) * mask
            h_context = torch.bmm(weights, self.item_projection(hist * 8))
            sim_max = sim.masked_fill(~mask, -1.0).amax(2) * mask.any(2)
            cat_count = (match * mask).sum(2) / mask.sum(2).clamp_min(1)
            summary = torch.stack([(weights * sim).sum(2), sim_max, (weights * match).sum(2), cat_count], 2)
            features.extend([h_context, summary])
        return self.head(torch.cat(features, 2)).squeeze(2)


def loss_value(logits, x, objective):
    if objective == "bce":
        return F.binary_cross_entropy_with_logits(logits[x["valid"]], x["target"][x["valid"]])
    masked = logits.masked_fill(~x["valid"], -1e4)
    count = x["target"].sum(1)
    valid = count > 0
    # Each feed contributes equally, even when more than one target is positive.
    return (-(masked.log_softmax(1) * x["target"]).sum(1)[valid] / count[valid]).mean()


@torch.inference_mode()
def predict(model, feeds, batch_size):
    model.eval()
    result = [None] * len(feeds)
    for group in batches(feeds, batch_size):
        selected = [feeds[i] for i in group]
        score = model(pack(selected)).numpy()
        for j, i in enumerate(group):
            result[i] = score[j, :len(feeds[i].item_id)].copy()
    lengths = [len(f.item_id) for f in feeds]
    return pl.DataFrame({
        "feed_id": np.repeat(np.asarray([f.feed_id for f in feeds], np.int32), lengths),
        "item_id": np.concatenate([f.item_id for f in feeds]),
        "score": np.concatenate(result),
    })


def quality(frame, feeds):
    from avito_eval import per_feed_ndcg
    score = frame["score"].to_numpy()
    target = np.concatenate([f.target for f in feeds])
    values = per_feed_ndcg(frame["feed_id"].to_numpy(), target, score)
    time_meta = pl.DataFrame({"feed_id": np.array([f.feed_id for f in feeds], np.int32),
                              "half_day": [datetime.fromtimestamp(f.timestamp, MOSCOW).strftime("%Y-%m-%d")
                                           + (" AM" if datetime.fromtimestamp(f.timestamp, MOSCOW).hour < 12 else " PM")
                                           for f in feeds]})
    values = values.join(time_meta, on="feed_id", validate="1:1")
    metrics = ["ndcg", "ndcg_at_10", "ndcg_at_30"]
    by_period = values.group_by("half_day").agg(pl.len().alias("feeds"), pl.col(metrics).mean()).sort("half_day")
    return {**values.select(pl.col(metrics).mean()).to_dicts()[0], "half_days": by_period.to_dicts()}


def fit_epoch(model, optimizer, feeds, batch_size, rng, objective):
    model.train()
    losses = []
    for group in batches(feeds, batch_size, rng):
        x = pack([feeds[i] for i in group])
        loss = loss_value(model(x), x, objective)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        losses.append(loss.detach().item())
    return float(np.mean(losses))


def staging(data, args):
    names = data.shards("train")
    previous = []
    model_state = None
    if args.resume is not None:
        model_state = torch.load(args.resume, weights_only=True, map_location="cpu")
        report = json.loads(args.resume.with_name("metrics.json").read_text())
        if model_state["history_length"] != args.history_length:
            raise ValueError("The resumed architecture must use the same history length")
        # Initial pilot checkpoints use the shipped, sorted random-shard sampler.
        previous = model_state.get("training_shards")
        if previous is None:
            previous = sample_shards(names, report["train_shards"], np.random.default_rng(report["seed"]))
    previous_set = set(previous)
    available = [n for n in names if n not in previous_set]
    if args.train_shards > len(available):
        raise ValueError("Not enough previously unused training shards")
    selected = sample_shards(available, args.train_shards, np.random.default_rng(args.seed))
    if args.stages > len(selected) or (args.stages > 1 and args.train_feeds < args.stages):
        raise ValueError("Each stage requires at least one shard and one feed")
    if args.stages > 1:
        ordering = np.random.default_rng(args.seed + 1).permutation(len(selected))
        selected = [selected[i] for i in ordering]
    groups = [chunk.tolist() for chunk in np.array_split(np.array(selected), args.stages)]
    return previous, groups, model_state


def train(args, data):
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    previous, shard_groups, warm_start = staging(data, args)
    history_len = args.history_length
    val_feeds = [f for part in iter_feeds(data, "val", history_len, args.seed, args.val_feeds) for f in part]
    if not val_feeds:
        raise ValueError("No eligible development feeds")
    model = HistoryRanker(history_len > 0)
    if warm_start is not None:
        model.load_state_dict(warm_start["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True)
    best = -np.inf
    used = list(previous)
    result = {"seed": args.seed, "torch": str(torch.__version__), "threads": args.threads,
              "train_feeds": 0, "train_candidates": 0, "dev_feeds": len(val_feeds),
              "dev_candidates": sum(len(f.item_id) for f in val_feeds),
              "objective": args.objective, "train_shards": args.train_shards,
              "learning_rate": args.learning_rate, "batch_size": args.batch_size,
              "history_length": history_len, "resume": str(args.resume) if args.resume else None,
              "stages": [], "epochs": []}

    def save_best(frame, epoch):
        result["best_epoch"] = epoch
        result["best_additional_train_feeds"] = result["train_feeds"]
        torch.save({"history_length": history_len, "model": model.state_dict(),
                    "training_shards": list(used)}, args.output / "model.pt")
        frame.write_parquet(args.output / "dev.parquet", compression="zstd")

    if warm_start is not None:
        frame = predict(model, val_feeds, args.batch_size)
        result["initial_metrics"] = quality(frame, val_feeds)
        best = result["initial_metrics"]["ndcg"]
        save_best(frame, 0)

    for index, names in enumerate(shard_groups):
        count = args.train_feeds // args.stages + int(index < args.train_feeds % args.stages)
        load_start = time.perf_counter()
        # Preserve the original pilot sampling exactly for a single fresh stage.
        if args.resume is None and args.stages == 1:
            parts = iter_feeds(data, "train", history_len, args.seed, count, args.train_shards)
        else:
            parts = iter_feeds(data, "train", history_len, args.seed + index + 1, count, names=names)
        feeds = [f for part in parts for f in part]
        if not feeds:
            raise ValueError("No eligible training feeds")
        used.extend(names)
        candidates = sum(len(f.item_id) for f in feeds)
        stage = {"number": index + 1, "train_feeds": len(feeds), "train_candidates": candidates,
                 "shards": names, "load_seconds": round(time.perf_counter()-load_start, 2)}
        result["stages"].append(stage)
        result["train_candidates"] += candidates
        result["train_feeds"] += len(feeds)
        print(f"stage {index+1}/{args.stages}: {len(feeds):,} feeds, {candidates:,} candidates, "
              f"load {stage['load_seconds']:.1f}s, dev {len(val_feeds):,} feeds", flush=True)
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            loss = fit_epoch(model, optimizer, feeds, args.batch_size, rng, args.objective)
            frame = predict(model, val_feeds, args.batch_size)
            metrics = quality(frame, val_feeds)
            step = len(result["epochs"]) + 1
            summary = {"epoch": step, "stage": index + 1, "epoch_in_stage": epoch, "loss": loss,
                       **metrics, "seconds": round(time.perf_counter()-epoch_start, 2)}
            result["epochs"].append(summary)
            if metrics["ndcg"] > best:
                best = metrics["ndcg"]
                save_best(frame, step)
            result["seconds"] = round(time.perf_counter() - start, 2)
            # RSS includes file-backed mmap pages as well as private memory.
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["peak_rss_gib"] = round(maxrss / (2**30 if sys.platform == "darwin" else 2**20), 3)
            (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            print(f"stage {index+1} epoch {epoch}: NDCG {metrics['ndcg']:.7f}, "
                  f"{summary['seconds']:.1f}s, peak RSS {result['peak_rss_gib']} GiB", flush=True)
        del feeds
        gc.collect()
        pa.default_memory_pool().release_unused()


def predict_file(args, data):
    if args.output.exists():
        raise FileExistsError(args.output)
    state = torch.load(args.model, weights_only=True, map_location="cpu")
    history_len = state["history_length"]
    model = HistoryRanker(history_len > 0)
    model.load_state_dict(state["model"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False, suffix=".partial") as tmp:
        temporary = Path(tmp.name)
    try:
        schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())])
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for feeds in iter_feeds(data, args.split, history_len, 0, val_period=args.val_period, labels=False):
                if feeds:
                    writer.write_table(predict(model, feeds, args.batch_size).to_arrow().cast(schema))
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="competition.zip")
    parser.add_argument("--cache", default=".avito_cache")
    parser.add_argument("--threads", type=int, default=2)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--train-feeds", type=int, default=4096)
    fit.add_argument("--train-shards", type=int, default=8)
    fit.add_argument("--stages", type=int, default=1, help="Disjoint training chunks kept in memory one at a time")
    fit.add_argument("--resume", type=Path, help="Warm-start weights and exclude previously used training shards")
    fit.add_argument("--val-feeds", type=int, default=0)
    fit.add_argument("--history-length", type=int, default=32)
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--learning-rate", type=float, default=0.001)
    fit.add_argument("--objective", choices=["listwise", "bce"], default="listwise")
    fit.add_argument("--seed", type=int, default=42)
    pred = sub.add_parser("predict")
    pred.add_argument("--model", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    pred.add_argument("--split", choices=["test", "val"], default="test")
    pred.add_argument("--val-period", choices=["dev", "holdout"], default="dev",
                      help="Only applies when predicting val; holdout starts 24 Sep at midnight Moscow time")
    pred.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch size must be positive")
    if args.command == "train" and (args.epochs < 1 or args.history_length < 0 or
                                    args.history_length > 256 or args.train_feeds < 0 or
                                    args.val_feeds < 0 or args.train_shards < 0 or args.stages < 1):
        parser.error("invalid data, epoch, or history limit")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data = CompetitionData(args.archive, args.cache)
    if args.command == "train":
        destination = args.output
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(exist_ok=True, parents=True)
        # Publish the model, scores and metadata together after successful fitting.
        with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
            args.output = Path(temp) / "run"
            train(args, data)
            args.output.rename(destination)
    else:
        predict_file(args, data)


if __name__ == "__main__":
    main()
