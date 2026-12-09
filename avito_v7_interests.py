"""Pretrain a multi-interest retrieval model using the order of train history events."""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import polars as pl
import pyarrow as pa
import torch
from torch import nn
from torch.nn import functional as F

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import per_feed_ndcg, validate_submission
from avito_final import DEV_END, DEV_START, HOLDOUT_END
from avito_neural import flat, vectors
from avito_rank import atomic_output
from avito_v7_slate import checkpoint


RUN = Path("runs/v7interests")
HISTORY = "history__item_id__embedding_idx"
CANDIDATE = "item_id__embedding_idx"
EVENT = "history__event_type"
CATEGORY = "history__category_id"
SOURCE = "history__event_source"
STEPS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 19, 23, 28, 34, 41, 49, 58, 70, 85, 105, 130, 170])
KEYS = ["feed_id", "item_id"]


@njit
def sample_offsets(offsets, item, item_id, events, random, training, unseen_only=False):
    rows = len(offsets) - 1
    targets = np.full(rows, -1, np.int64)
    selected = np.full((rows, len(STEPS)), -1, np.int64)
    for i in range(rows):
        start, end = offsets[i], offsets[i + 1]
        if training:
            best = -1.
            for j in range(start, min(end - 3, start + 6)):
                if unseen_only and (item_id[j] <= 0 or np.any(item_id[j + 1:end] == item_id[j])):
                    continue
                priority = random[j] * (1.6 if events[j] >= 2 else 1.)
                if item[j] >= 0 and priority > best:
                    best = priority
                    targets[i] = j
            if targets[i] < 0:
                continue
            origin = targets[i]
        else:
            origin = start - 1
        for k, delta in enumerate(STEPS):
            j = origin + delta
            if j < end and item[j] >= 0:
                if not training or item_id[j] != item_id[origin]:
                    selected[i, k] = j
    return targets, selected


def gather(values, index, fill):
    return np.where(index >= 0, values[np.maximum(index, 0)], fill) if len(values) else np.full(index.shape, fill, values.dtype)


def extract_history(table, rng=None, *, unseen_only=False):
    items = flat(table, HISTORY)
    ids = flat(table, "history__item_id")
    events = flat(table, EVENT)
    categories = flat(table, CATEGORY)
    offsets = table[HISTORY].combine_chunks().offsets.to_numpy()
    random = rng.random(len(items), dtype=np.float32) if rng is not None else np.empty(0, np.float32)
    target, selected = sample_offsets(offsets, items, ids, events, random, rng is not None, unseen_only)
    history = {"index": gather(items, selected, -1), "category": gather(categories, selected, 0),
               "event": gather(events, selected, 0), "source": gather(flat(table, SOURCE), selected, 0)}
    if rng is not None:
        keep = (target >= 0) & ((selected >= 0).sum(axis=1) >= 2)
        history = {key: values[keep] for key, values in history.items()}
        history["positive"] = items[target[keep]]
        history["item"] = ids[target[keep]]
        history["positive_category"] = categories[target[keep]]
        history["user"] = table["user_id"].to_numpy()[keep]
    return history


class InterestRanker(nn.Module):
    """Build four history interests, then score candidates by their best matches."""

    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(128, 64, bias=False), nn.GELU(), nn.Linear(64, 32, bias=False))
        self.category = nn.Embedding(64, 8, padding_idx=0)
        self.event = nn.Embedding(32, 8, padding_idx=0)
        self.source = nn.Embedding(64, 8, padding_idx=0)
        self.keys = nn.Sequential(nn.Linear(57, 32), nn.Tanh(), nn.Linear(32, 4))
        self.category_project = nn.Linear(8, 32, bias=False)
        self.register_buffer("age", torch.as_tensor(np.log1p(STEPS), dtype=torch.float32))

    def candidates(self, item, category):
        raw = F.normalize(item.float(), dim=-1)
        return F.normalize(self.item(raw * 8) + .25 * self.category_project(self.category(category.long())), dim=-1)

    def history(self, batch, *, include_events=False):
        current = self.candidates(batch["past"], batch["category"])
        age = self.age[None, :, None].expand(len(current), -1, -1)
        valid = batch["index"] >= 0
        info = torch.cat([
            current, self.category(batch["category"].long()), self.event(batch["event"].long()),
            self.source(batch["source"].long()), age,
        ], dim=-1)
        weights = (self.keys(info) - .35 * age).masked_fill(~valid.unsqueeze(-1), -1.e4).softmax(dim=1)
        intent = F.normalize((weights * valid.unsqueeze(-1)).transpose(1, 2) @ current, dim=-1)
        return (intent, current) if include_events else intent

    def score(self, history, candidates):
        return torch.logsumexp(10 * (history @ candidates.transpose(-1, -2)), dim=-2)


@torch.inference_mode()
def event_matches(items, events, history, owner, has_item, ages):
    names = ("event_max", "event_top3", "event_recent", "event_strong", "event_profile")
    groups = []
    for start in range(0, len(items), 8192):
        stop = start + 8192
        feed = owner[start:stop]
        usable = (history["index"][feed] >= 0) & has_item[start:stop, None]
        similarities = torch.einsum("bd,bhd->bh", items[start:stop], events[feed])
        similarities = similarities.masked_fill(~usable, -1.)
        top = similarities.clamp_min(0.).topk(3, dim=1).values.mean(dim=1)
        recent = similarities[:, :8].amax(dim=1).clamp_min(0.)
        strong = similarities.masked_fill(history["event"][feed] < 2, -1.).amax(dim=1).clamp_min(0.)
        weight = ages[None, :] * usable
        profile = (similarities * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.e-6)
        groups.append(torch.stack([similarities.amax(dim=1).clamp_min(0.), top, recent, strong, profile],
                                  dim=1).cpu().numpy())
    return dict(zip(names, np.concatenate(groups).T))


def gather_stage(data, names, limit, seed, *, unseen_only=False):
    rng = np.random.default_rng(seed)
    sources = []
    columns = [HISTORY, "history__item_id", CATEGORY, EVENT, SOURCE, "user_id"]
    for _, table in data.iter_shards("train", columns, names):
        sources.append(extract_history(table, rng, unseen_only=unseen_only))
    fields = {key: np.concatenate([x[key] for x in sources]) for key in sources[0]}
    order = rng.permutation(len(fields["item"]))
    users = fields["user"][order]
    known = np.flatnonzero(users > 0)
    _, first = np.unique(users[known], return_index=True)
    eligible = np.sort(np.r_[np.flatnonzero(users <= 0), known[first]])
    order = order[eligible[:limit]]
    fields = {key: value[order] for key, value in fields.items()}
    indices = fields["index"]
    requested = pa.table({CANDIDATE: pa.FixedSizeListArray.from_arrays(fields["positive"], 1),
                          HISTORY: pa.FixedSizeListArray.from_arrays(indices.ravel(), indices.shape[1])})
    bank = compact_embeddings(data.embeddings("train"), [requested])
    fields["past"] = vectors(indices, bank)
    fields["item_vector"] = vectors(fields["positive"], bank)
    return fields


def tensors(arrays, selection, device):
    return {key: torch.from_numpy(value[selection]).to(device) for key, value in arrays.items()}


def fit_epoch(model, optimizer, rows, batch, device, seed, *, hard_negatives=False):
    model.train()
    order = np.random.default_rng(seed).permutation(len(rows["item"]))
    total = 0.
    for start in range(0, len(order), batch):
        x = tensors(rows, order[start:start + batch], device)
        interests = model.history(x)
        positive = model.candidates(x["item_vector"], x["positive_category"])
        values = model.score(interests, positive)
        known = x["user"] > 0
        duplicates = ((x["user"][:, None] == x["user"]) & known[:, None]) | (x["item"][:, None] == x["item"])
        diagonal = torch.eye(len(values), dtype=torch.bool, device=device)
        mask = duplicates & ~diagonal
        if hard_negatives:
            category = x["positive_category"]
            same_category = (category[:, None] == category) & (category[:, None] > 0)
            raw = F.normalize(x["item_vector"].float(), dim=-1)
            cosine = (raw @ raw.T).clamp_min(0.)
            # Precomputed item similarity increases the weight of plausible alternatives.
            values = values + (.35 * same_category + 1.5 * cosine).masked_fill(diagonal, 0.)
        loss = F.cross_entropy(values.masked_fill(mask, -1.e4), torch.arange(len(values), device=device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        total += loss.detach().item() * len(values)
    return total / len(order)


@torch.inference_mode()
def predictions(data, model, period, device, *, detailed=False):
    model.eval()
    split = "test" if period == "test" else "val"
    bank = data.embeddings(split)
    start, stop = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    columns = [*KEYS, "timestamp", CANDIDATE, "category_id", HISTORY, "history__item_id", CATEGORY, EVENT, SOURCE]
    output = []
    for _, table in data.iter_shards(split, columns):
        if split == "val":
            stamp = table["timestamp"].to_numpy()
            table = table.filter(pa.array((stamp >= start) & (stamp < stop)))
        if not len(table):
            continue
        history = extract_history(table)
        history["past"] = vectors(history["index"], bank)
        history_batch = tensors(history, slice(None), device)
        encoded = model.history(history_batch, include_events=detailed)
        if detailed:
            h, events = encoded
        else:
            h = encoded
        item_ids = flat(table, CANDIDATE)
        category = flat(table, "category_id")
        offsets = table[CANDIDATE].combine_chunks().offsets.to_numpy()
        model_items = model.candidates(torch.from_numpy(vectors(item_ids, bank)).to(device),
                                       torch.tensor(category, device=device))
        lengths = torch.tensor(np.diff(offsets), device=device)
        owner = torch.repeat_interleave(torch.arange(len(h), device=device), lengths, output_size=len(item_ids))
        similarity = (h[owner] * model_items[:, None, :]).sum(dim=-1)
        values = torch.logsumexp(10 * similarity, dim=-1)
        frame = {
            "feed_id": np.repeat(table["feed_id"].to_numpy(), np.diff(offsets)),
            "item_id": flat(table, "item_id"), "score": values.cpu().numpy().astype(np.float32),
        }
        if detailed:
            frame.update({
                "intent_peak": similarity.amax(dim=1).cpu().numpy(),
                "intent_spread": similarity.std(dim=1, correction=0).cpu().numpy(),
                **event_matches(model_items, events, history_batch, owner,
                                torch.tensor(item_ids >= 0, device=device), (-model.age / 2).exp()),
            })
        output.append(pl.DataFrame(frame))
    return pl.concat(output)


def train(args, data, model, device):
    shards = np.random.default_rng(args.seed).permutation(data.shards("train")).tolist()
    if args.shards * args.stages > len(shards):
        raise ValueError("Requested more training shards than available")
    labels = pl.read_parquet(".avito_cache/dev_fullprior.parquet", columns=[*KEYS, "target"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=8.e-4, weight_decay=.003)
    start = time.monotonic()
    seen = 0
    stages = []
    first_stage = 0
    objective = {"unseen_only": args.unseen_only, "hard_negatives": args.hard_negatives}
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        first_stage = state["stage"]
        stages = json.loads((args.run / "metrics.json").read_text())
        if (len(stages) != first_stage or first_stage >= args.stages
                or state["training_shards"] != shards[:first_stage * args.shards]):
            raise ValueError("Resume checkpoint does not match the run or next training stage")
        if "objective" in state and state["objective"] != objective:
            raise ValueError("Resume with the same history objective as the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        seen = state["train_histories"]
        start -= stages[-1]["seconds"]
    elif (args.run / "metrics.json").exists():
        raise FileExistsError("Use --resume or choose a new run directory")
    for stage in range(first_stage, args.stages):
        names = shards[stage * args.shards:(stage + 1) * args.shards]
        rows = gather_stage(data, names, args.feeds, args.seed + stage, unseen_only=args.unseen_only)
        seen += len(rows["item"])
        loss = fit_epoch(model, optimizer, rows, args.batch, device, args.seed + stage,
                         hard_negatives=args.hard_negatives)
        prediction = predictions(data, model, "dev", device)
        joined = labels.join(prediction, on=KEYS, validate="1:1")
        if len(joined) != len(labels):
            raise ValueError("History ranker is missing development candidates")
        value = per_feed_ndcg(joined["feed_id"], joined["target"], joined["score"])["ndcg"].mean()
        summary = {"stage": stage + 1, "train_histories": seen, "loss": loss, "ndcg": value,
                   "seconds": round(time.monotonic() - start, 2)}
        summary.update(objective)
        print(json.dumps(summary), flush=True)
        stages.append(summary)
        with atomic_output(args.run / f"interest_{stage + 1}_dev.parquet") as path:
            prediction.write_parquet(path, compression="zstd")
        checkpoint(args.run / f"stage_{stage + 1}.pt", model=model.state_dict(), optimizer=optimizer.state_dict(),
                   stage=stage + 1, train_histories=seen, training_shards=shards[:(stage + 1) * args.shards],
                   objective=objective)
        with atomic_output(args.run / "metrics.json") as path:
            path.write_text(json.dumps(stages, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "dev", "holdout", "test"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--detailed", action="store_true")
    cli.add_argument("--unseen-only", action="store_true", help="Train on first occurrences in a history prefix")
    cli.add_argument("--hard-negatives", action="store_true", help="Emphasize similar items in batch negatives")
    cli.add_argument("--stages", type=int, default=6)
    cli.add_argument("--shards", type=int, default=12)
    cli.add_argument("--feeds", type=int, default=49152)
    cli.add_argument("--batch", type=int, default=192)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--seed", type=int, default=7183)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    pa.set_cpu_count(2)
    device = torch.device(args.device)
    data = CompetitionData()
    model = InterestRanker().to(device)
    if args.command == "train":
        train(args, data, model, device)
    elif args.checkpoint is None:
        cli.error("--checkpoint is required to score")
    else:
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"])
        output = predictions(data, model, args.command, device, detailed=args.detailed)
        if args.command == "test" and not args.detailed:
            validate_submission(output, "sample_submission.parquet")
        suffix = "_features" if args.detailed else ""
        with atomic_output(args.run / f"interest_{args.command}{suffix}.parquet") as path:
            output.write_parquet(path, compression="zstd")


if __name__ == "__main__":
    main()
