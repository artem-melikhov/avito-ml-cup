"""Train a slate-aware ranker with a separate model of logged display position."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import nn
from torch.nn import functional as F

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import per_feed_ndcg, validate_submission
from avito_final import file_id
from avito_neural import (COLUMNS, HISTORY, Feed, HistoryRanker, batches, feeds_from_table, flat,
                          iter_feeds, loss_value, pack)
from avito_rank import atomic_output


RUN = Path("runs/v7slate")
START = Path("runs/second/neural/model.pt")
POSITION = Path("runs/v5offset/fit.json")
KEYS = ["feed_id", "item_id"]


class SlateRanker(nn.Module):
    """Score each item against soft groups of competing candidates."""

    def __init__(self, initial_weights):
        super().__init__()
        self.base = HistoryRanker()
        self.base.load_state_dict(initial_weights)
        # Existing item tower, user-item interaction, numeric and category.
        self.candidate = nn.Sequential(nn.Linear(48, 32), nn.LayerNorm(32), nn.GELU())
        self.membership = nn.Linear(32, 6)
        self.residual = nn.Sequential(nn.Linear(68, 32), nn.GELU(), nn.Dropout(.08), nn.Linear(32, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, batch):
        base = self.base(batch)
        valid = batch["valid"]
        v = F.normalize(batch["items"].float(), dim=-1)
        u = F.normalize(batch["user"].float(), dim=-1)
        item = self.base.item_projection(v * 8)
        user = self.base.user_projection(u * 8).unsqueeze(1)
        n = valid.sum(dim=1, keepdim=True).clamp_min(1)
        centered = base - (base * valid).sum(dim=1, keepdim=True) / n
        cosine = (v * u[:, None, :]).sum(dim=-1, keepdim=True)
        numeric = batch["numeric"]
        categories = self.base.category(batch["cat"])
        h = self.candidate(torch.cat([
            item, item * user, numeric, categories, cosine, centered.unsqueeze(-1),
            batch["missing"].float().unsqueeze(-1),
        ], dim=-1))
        membership = self.membership(h).softmax(dim=-1) * valid.unsqueeze(-1)
        group_weight = membership.sum(dim=1).unsqueeze(-1).clamp_min(1.e-5)
        centers = membership.transpose(1, 2) @ h / group_weight
        context = membership @ centers
        score_in_group = (membership @ (membership.transpose(1, 2) @ centered.unsqueeze(-1) / group_weight))
        size = (n.float().log1p() / 5).unsqueeze(-1).expand(-1, h.shape[1], -1)
        extra = torch.cat([h, context, centered.unsqueeze(-1), score_in_group, cosine, size], dim=-1)
        return base + self.residual(extra).squeeze(-1)


class PositionCurve(nn.Module):
    """A monotone exposure term used only when fitting on logged positions."""

    def __init__(self, prior):
        super().__init__()
        initial = np.minimum.accumulate(np.asarray(prior["log_exposure"], dtype=np.float32))
        drop = np.maximum(.012, initial[:-1] - initial[1:])
        self.steps = nn.Parameter(torch.tensor(np.log(np.expm1(drop))).repeat(4, 1))
        self.register_buffer("initial", torch.tensor(np.r_[0., -np.cumsum(drop)], dtype=torch.float32))
        self.register_buffer("edges", torch.tensor(prior["bins"], dtype=torch.long))
        self.register_buffer("length_edges", torch.tensor([26, 76, 151], dtype=torch.long))

    def curve(self):
        decline = -F.softplus(self.steps).cumsum(dim=1)
        return F.pad(decline, (1, 0))

    def forward(self, positions, valid):
        band = torch.bucketize(positions.contiguous(), self.edges, right=True)
        size = torch.bucketize(valid.sum(dim=1), self.length_edges, right=True)
        curves = self.curve()
        correction = curves[size[:, None], band]
        penalty = .05 * (curves - self.initial).square().mean()
        return correction, penalty


@dataclass
class LoggedStage:
    feeds: list[Feed]
    positions: list[np.ndarray]


def prepare(data, names, limit, history, seed):
    rng = np.random.default_rng(seed)
    tables = []
    cols = COLUMNS + HISTORY + ["target", "pos"]
    for i, name in enumerate(names):
        table = data.read_shard(name, cols)
        quota = limit // len(names) + int(i < limit % len(names))
        if quota < len(table):
            table = table.take(np.sort(rng.choice(len(table), quota, replace=False)))
        tables.append(table)
    candidates = "item_id__embedding_idx"
    refs = [pa.table({candidates: table[candidates], HISTORY[0]: pc.list_slice(table[HISTORY[0]], 0, history)})
            for table in tables]
    bank = compact_embeddings(data.embeddings("train"), refs)
    feeds, positions = [], []
    for table in tables:
        feeds.extend(feeds_from_table(table, bank, history))
        offsets = table["pos"].combine_chunks().offsets.to_numpy()
        values = flat(table, "pos")
        positions.extend(values[lo:hi] for lo, hi in zip(offsets[:-1], offsets[1:]))
    if len(feeds) != len(positions) or any(len(f.item_id) != len(p) for f, p in zip(feeds, positions)):
        raise ValueError("Positions do not match the complete training feeds")
    return LoggedStage(feeds, positions)


def batch_positions(stage, ids, max_items, device):
    positions = np.zeros((len(ids), max_items), dtype=np.int64)
    for i, idx in enumerate(ids):
        values = stage.positions[idx]
        positions[i, :len(values)] = values
    return torch.from_numpy(positions).to(device)


def step(model, optimizer, batch, offset=None, penalty=0.):
    relevance = model(batch)
    if offset is not None:
        relevance = relevance + offset
    loss = loss_value(relevance, batch, "listwise") + penalty
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    nn.utils.clip_grad_norm_(params, 3.)
    optimizer.step()
    return loss.detach().item()


def move_batch(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


@torch.inference_mode()
def predictions(model, feeds, size, device):
    model.eval()
    rows, items, values = [], [], []
    for group in batches(feeds, size):
        subset = [feeds[i] for i in group]
        batch = move_batch(pack(subset), device)
        score = model(batch)
        if not torch.isfinite(score[batch["valid"]]).all().item():
            raise ValueError("Non-finite ranking score")
        values.append(score[batch["valid"]].cpu().numpy().astype(np.float32))
        rows.extend(np.full(len(f.item_id), f.feed_id, dtype=np.int32) for f in subset)
        items.extend(f.item_id for f in subset)
    return pl.DataFrame({"feed_id": np.concatenate(rows), "item_id": np.concatenate(items),
                         "score": np.concatenate(values)})


def joined_metrics(meta, control, challenger):
    signals = meta.join(control.rename({"score": "control"}), on=KEYS, validate="1:1").join(
        challenger.rename({"score": "slate"}), on=KEYS, validate="1:1"
    )
    if len(signals) != len(meta):
        raise ValueError("Prediction keys do not cover validation")
    rank = lambda column: pl.col(column).rank("average").over("feed_id")
    signals = signals.with_columns(
        (.75 * rank("v6") + .25 * rank("slate")).alias("v6_slate"),
        (.75 * rank("v6") + .25 * rank("control")).alias("v6_control"),
    )
    result = {}
    for name in ("v6", "control", "slate", "v6_control", "v6_slate"):
        score = per_feed_ndcg(signals["feed_id"], signals["target"], signals[name])
        result[name] = float(score["ndcg"].mean())
        result[name + "_long"] = float(score.filter(pl.col("candidates") > 150)["ndcg"].mean())
    return result


def checkpoint(path, **values):
    with atomic_output(path) as temp:
        torch.save(values, temp)


def train(args, device):
    torch.manual_seed(args.seed)
    data = CompetitionData()
    state = torch.load(START, weights_only=True, map_location="cpu")
    history = state["history_length"]
    unused = [name for name in data.shards("train") if name not in set(state["training_shards"])]
    need = args.stages * args.shards
    if need > len(unused) or args.feeds < args.shards:
        raise ValueError("Need enough unused training data per stage")
    selected = np.random.default_rng(args.seed).permutation(unused)[:need].tolist()
    control = HistoryRanker()
    control.load_state_dict(state["model"])
    control.to(device)
    slate = SlateRanker(state["model"]).to(device)
    exposure = PositionCurve(json.loads(POSITION.read_text())).to(device)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=3.e-4)
    slate_optimizer = torch.optim.AdamW([
        {"params": slate.base.parameters(), "lr": 3.e-4},
        {"params": [*slate.candidate.parameters(), *slate.membership.parameters(),
                    *slate.residual.parameters()], "lr": 8.e-4},
        {"params": exposure.parameters(), "lr": 6.e-4},
    ])
    val = [f for table in iter_feeds(data, "val", history, args.seed) for f in table]
    meta = pl.read_parquet(".avito_cache/dev_fullprior.parquet", columns=[*KEYS, "target"])
    reference = pl.read_parquet(args.reference).rename({"score": "v6"})
    meta = meta.join(reference, on=KEYS, validate="1:1")
    if len(meta) != sum(len(f.item_id) for f in val):
        raise ValueError("Unexpected development keys")

    start = time.monotonic()
    trained = 0
    metrics = []
    for index in range(args.stages):
        names = selected[index * args.shards:(index + 1) * args.shards]
        stage = prepare(data, names, args.feeds, history, args.seed + index)
        trained += len(stage.feeds)
        print(f"Stage {index + 1}: {len(stage.feeds):,} complete feeds, {time.monotonic() - start:.1f}s", flush=True)
        for epoch in range(args.epochs):
            control.train()
            slate.train()
            rng = np.random.default_rng(args.seed + 1000 * index + epoch)
            for ids in batches(stage.feeds, args.batch, rng):
                batch = move_batch(pack([stage.feeds[i] for i in ids]), device)
                positions = batch_positions(stage, ids, batch["valid"].shape[1], device)
                offset, prior = exposure(positions, batch["valid"])
                step(control, control_optimizer, batch)
                step(slate, slate_optimizer, batch, offset, prior)
        a = predictions(control, val, args.batch, device)
        b = predictions(slate, val, args.batch, device)
        score = joined_metrics(meta, a, b)
        record = {"stage": index + 1, "train_feeds": trained, "seconds": round(time.monotonic() - start, 2),
                  **score, "display_offsets": exposure.curve().detach().cpu().numpy().tolist()}
        print(json.dumps(record), flush=True)
        metrics.append(record)
        for name, frame in (("control", a), ("slate", b)):
            with atomic_output(args.run / f"{name}_{index + 1}_dev.parquet") as path:
                frame.write_parquet(path, compression="zstd")
        checkpoint(args.run / f"stage_{index + 1}.pt", history=history, stage=index + 1, feeds=trained,
                   control=control.state_dict(), slate=slate.state_dict(), exposure=exposure.state_dict(),
                   control_optimizer=control_optimizer.state_dict(), slate_optimizer=slate_optimizer.state_dict(),
                   training_shards=selected[:(index + 1) * args.shards])
        with atomic_output(args.run / "metrics.json") as path:
            path.write_text(json.dumps({"reference": file_id(args.reference), "stages": metrics}, indent=2) + "\n")


def score_file(args, device):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if args.arm == "control":
        model = HistoryRanker()
    else:
        anchor = torch.load(START, weights_only=True, map_location="cpu")
        model = SlateRanker(anchor["model"])
    model.load_state_dict(state[args.arm])
    model.to(device)
    data = CompetitionData()
    split = "test" if args.command == "test" else "val"
    parts = []
    for feeds in iter_feeds(data, split, state["history"], args.seed, val_period="holdout", labels=False):
        if feeds:
            parts.append(predictions(model, feeds, args.batch, device))
    frame = pl.concat(parts)
    if split == "test":
        validate_submission(frame, "sample_submission.parquet")
    with atomic_output(args.run / f"{args.arm}_{args.command}.parquet") as path:
        frame.write_parquet(path, compression="zstd")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "holdout", "test"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--reference", type=Path, default=Path("runs/v7slate/v6_dev.parquet"))
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--arm", choices=["control", "slate"], default="slate")
    cli.add_argument("--stages", type=int, default=4)
    cli.add_argument("--feeds", type=int, default=32768)
    cli.add_argument("--shards", type=int, default=8)
    cli.add_argument("--epochs", type=int, default=1)
    cli.add_argument("--batch", type=int, default=64)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--seed", type=int, default=7351)
    args = cli.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    pa.set_cpu_count(2)
    if args.command == "train":
        if min(args.stages, args.shards, args.feeds, args.batch, args.epochs) < 1:
            cli.error("Training budgets must be positive")
        train(args, torch.device(args.device))
    elif args.checkpoint is None:
        cli.error("--checkpoint is required to score")
    else:
        score_file(args, torch.device(args.device))


if __name__ == "__main__":
    main()
