"""Train an item-disjoint content ranker for previously unseen listings."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
from numba import njit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import per_feed_ndcg
from avito_features import _ragged
from avito_final import DEV_END, DEV_START, HOLDOUT_END, file_id, write_json, write_new
from avito_neural import COLUMNS, HISTORY, NUMERIC, Feed, batches, pack, vectors
from avito_v6_stack import DIR, Inputs, merge
from avito_v7_compare import evaluate, inputs, ref_scores
from avito_v7_joint import KEYS, REFERENCE, lock_candidate, save_prediction
from avito_v7_slate import checkpoint


RUN = Path("runs/v7cold")
CACHE = Path(".avito_cache")
MISSING_DAY = np.iinfo(np.int32).max
FRESH_SECONDS = 2 * 86400
SEED = 62184
ITEM_INDEX = "item_id__embedding_idx"
HEADS = ("general", "fresh")
EMPTY_ITEMS = np.empty((0, 128), dtype=np.int8)
EMPTY_CODES = np.empty(0, dtype=np.int8)
HISTORY_COLUMNS = [*HISTORY, "history__item_id"]


@njit
def record_first(first, offsets, items, timestamps):
    for row in range(len(timestamps)):
        for i in range(offsets[row], offsets[row + 1]):
            item = items[i]
            if item > 0 and timestamps[row] < first[item]:
                first[item] = timestamps[row]


def inventory(run, data):
    out = run / "inventory.npz"
    if out.exists() or (run / "inventory.json").exists():
        raise FileExistsError(out)
    excluded = np.unique(np.concatenate([
        pl.scan_parquet(CACHE / f"{part}_fullprior.parquet").select("item_id").unique().collect()["item_id"].to_numpy()
        for part in ("dev", "holdout", "test")
    ]))
    excluded = excluded[excluded > 0].astype(np.int32)
    first = np.full(int(excluded[-1]) + 1, MISSING_DAY, np.int32)
    latest = earliest = None
    n = 0
    for number, (_, table) in enumerate(data.iter_shards("train", ["item_id", "timestamp"]), 1):
        offsets, items = _ragged(table["item_id"])
        ts = table["timestamp"].to_numpy()
        upper = int(items.max(initial=0))
        if upper >= len(first):
            expanded = np.full(max(upper + 1, int(len(first) * 1.15)), MISSING_DAY, np.int32)
            expanded[:len(first)] = first
            first = expanded
        if len(ts):
            first_day, last_day = int(ts.min()), int(ts.max())
            earliest = first_day if earliest is None else min(earliest, first_day)
            latest = last_day if latest is None else max(latest, last_day)
        record_first(first, offsets, items, ts)
        n += len(items)
        if number % 64 == 0:
            print(f"Inventory {number} shards, {n:,} appearances", flush=True)
    saved = {"excluded_ids": excluded, "first": first, "earliest": np.array(earliest, np.int32)}
    def dump(path):
        with path.open("wb") as handle:
            np.savez(handle, **saved)
    write_new(out, dump)
    write_json(run / "inventory.json", {"file": file_id(out), "shards": number, "candidates": n,
                                        "excluded": len(excluded), "earliest": earliest, "latest": latest})


class ColdRanker(nn.Module):
    """Score a listing from its content and the current user's embedding."""

    def __init__(self):
        super().__init__()
        self.item_tower = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 48))
        self.user_tower = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 48))
        self.category = nn.Embedding(54, 8, padding_idx=0)
        self.head = nn.Sequential(nn.Linear(119, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(.08),
                                  nn.Linear(80, 40), nn.GELU(), nn.Linear(40, len(HEADS)))

    def forward(self, batch, center, scale, sizes):
        items, users = batch["items"].float(), batch["user"].float()
        item_norm = torch.linalg.vector_norm(items, dim=-1, keepdim=True)
        user_norm = torch.linalg.vector_norm(users, dim=-1, keepdim=True)
        v = items / item_norm.clamp_min(1)
        u = users / user_norm.clamp_min(1)
        item = self.item_tower(8 * v)
        user = self.user_tower(8 * u).unsqueeze(1)
        centered = ((batch["numeric"] - center[:, None]) / scale[:, None]).clamp(-6, 6)
        raw = batch["numeric"].clamp(-12, 12)
        cosine = (v * u[:, None]).sum(dim=-1, keepdim=True)
        extras = torch.cat([
            cosine, item_norm.log1p() / 6, user_norm.log1p()[:, None].expand_as(item_norm) / 6,
            batch["missing"].float().unsqueeze(-1),
            sizes[:, None, None].expand_as(item_norm).log1p() / 5,
        ], dim=-1)
        return self.head(torch.cat([item, item * user, self.category(batch["cat"]), raw, centered, extras], dim=-1))


class HistoryColdRanker(ColdRanker):
    def __init__(self):
        super().__init__()
        self.event = nn.Embedding(32, 1, padding_idx=0)
        nn.init.zeros_(self.event.weight)
        self.history_head = nn.Sequential(nn.Linear(105, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.08),
                                          nn.Linear(64, len(HEADS)))
        nn.init.zeros_(self.history_head[-1].weight)
        nn.init.zeros_(self.history_head[-1].bias)

    def forward(self, batch, center, scale, sizes):
        base = super().forward(batch, center, scale, sizes)
        items = F.normalize(batch["items"].float(), dim=-1)
        history = F.normalize(batch["hist_items"].float(), dim=-1)
        match = ((batch["cat"].unsqueeze(-1) == batch["hist_cat"].unsqueeze(1)) &
                 (batch["cat"].unsqueeze(-1) > 0))
        available = batch["hist_valid"] & batch["hist_items"].any(dim=-1)
        age = torch.arange(history.shape[1], device=history.device).log1p()
        similarity = items @ history.transpose(1, 2)
        weights = 7.5 * similarity + .7 * match + self.event(batch["hist_type"]).transpose(1, 2) - .3 * age
        weights = weights.masked_fill(~available[:, None], -1.e4).softmax(dim=-1) * available[:, None]
        context = weights @ self.item_tower(8 * history)
        interactions = self.item_tower(8 * items) * context
        valid_similarity = similarity.masked_fill(~available[:, None], -1.)
        summary = torch.stack([(similarity * weights).sum(-1), valid_similarity.amax(-1),
                               valid_similarity[..., :8].amax(-1), (match * weights).sum(-1)], dim=-1)
        inputs = torch.cat([context, interactions, batch["numeric"].clamp(-12, 12), summary], dim=-1)
        return base + self.history_head(inputs) * available.any(dim=1)[:, None, None]


@dataclass
class ListingFeed:
    feed: Feed
    index: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    size: int
    recent: np.ndarray | None
    offset: np.ndarray | None
    past_index: np.ndarray


def unpack(table, first=None, excluded=None, earliest=None, random=None, *, history=False):
    train = first is not None
    offsets, ids = _ragged(table["item_id"])
    _, index = _ragged(table[ITEM_INDEX])
    numeric = np.column_stack([_ragged(table[name])[1] for name in NUMERIC])
    cats = _ragged(table["category_id"])[1]
    users = _ragged(table["user_embedding"])[1].reshape(-1, 128)
    feed_ids, user_ids, times = [table[name].to_numpy() for name in ("feed_id", "user_id", "timestamp")]
    target = _ragged(table["target"])[1] if train else None
    positions = _ragged(table["pos"])[1] if train else None
    if history:
        hist_off, hist_ids = _ragged(table["history__item_id"])
        hist_index, hist_cat, hist_event = [_ragged(table[name])[1] for name in HISTORY]
    excluded_rows = 0
    if train:
        approved = (ids > 0) & ~excluded[np.maximum(ids, 0)]
        excluded_rows = int((~approved).sum())
        old = first[np.maximum(ids, 0)]
        times_by_item = np.repeat(times, np.diff(offsets))
        age = times_by_item.astype(np.int64) - old
        fresh = (age >= 0) & (age < FRESH_SECONDS) & (old >= earliest + 86400)
    records = []
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        rows = np.arange(lo, hi)
        if train:
            rows = rows[approved[rows]]
            positives = rows[target[rows] > 0]
            if len(rows) < 2 or not len(positives) or len(positives) == len(rows):
                continue
        values = numeric[rows]
        center = values.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(.075, values.std(axis=0, dtype=np.float64)).astype(np.float32)
        size = len(rows)
        if train:
            neutral = rows[target[rows] == 0]
            picked = [positives]
            sample_offset = [np.zeros(len(positives), np.float32)]
            # Both recency groups keep a uniform sample of their negatives.
            # The inverse retention fraction approximates the full softmax denominator.
            for scope in (False, True):
                available = neutral[fresh[neutral] == scope]
                if len(available):
                    chosen = random.choice(available, min(len(available), 30 if scope else 24), replace=False)
                    picked.append(chosen)
                    sample_offset.append(np.full(len(chosen), np.log(len(available) / len(chosen)), np.float32))
            rows = np.concatenate(picked)
            correction = np.concatenate(sample_offset) - .55 * np.log1p(positions[rows].astype(np.float32))
            recent = fresh[rows]
            if excluded[ids[rows]].any():
                raise ValueError("An evaluation item reached a training batch")
        else:
            correction = recent = None
        past_index = np.empty(0, np.int32)
        past_cat = past_event = EMPTY_CODES
        if history:
            choices = np.arange(hist_off[i], hist_off[i + 1])
            raw_history = hist_ids[choices]
            good = (raw_history > 0) & (hist_index[choices] >= 0)
            if train:
                blocked = (raw_history < len(excluded)) & excluded[np.clip(raw_history, 0, len(excluded) - 1)]
                good &= ~blocked
            choices = choices[good][:32]
            past_index, past_cat, past_event = hist_index[choices], hist_cat[choices], hist_event[choices]
        selected_index = index[rows]
        feed = Feed(int(feed_ids[i]), int(user_ids[i]), int(times[i]), ids[rows], cats[rows], numeric[rows],
                    users[i], EMPTY_ITEMS, selected_index < 0, EMPTY_ITEMS, past_cat, past_event,
                    target[rows] if train else None)
        records.append(ListingFeed(feed, selected_index, center, scale, size, recent, correction, past_index))
    return records, excluded_rows


def prepare_vectors(records, bank, *, compact=False):
    sizes = np.array([len(record.index) for record in records])
    offsets = np.r_[0, sizes.cumsum()]
    selected = np.concatenate([record.index for record in records])
    past_sizes = np.array([len(record.past_index) for record in records])
    past_offsets = np.r_[0, past_sizes.cumsum()]
    past = np.concatenate([record.past_index for record in records])
    if compact:
        requested = np.concatenate([selected, past])
        references = pa.ListArray.from_arrays(np.array([0, len(requested)], np.int32), pa.array(requested))
        bank = compact_embeddings(bank, [pa.table({ITEM_INDEX: references})])
    items = vectors(selected, bank)
    history = vectors(past, bank)
    for record, lo, hi in zip(records, offsets[:-1], offsets[1:], strict=True):
        record.feed.items = items[lo:hi]
    for record, lo, hi in zip(records, past_offsets[:-1], past_offsets[1:], strict=True):
        record.feed.hist_items = history[lo:hi]
    return records


def training_records(data, names, budget, first, excluded, earliest, seed, *, history=False):
    random = np.random.default_rng(seed)
    records, removed = [], 0
    for i, name in enumerate(names):
        fields = COLUMNS + ["pos", "target"] + (HISTORY_COLUMNS if history else [])
        table = data.read_shard(name, fields)
        quota = budget // len(names) + int(i < budget % len(names))
        if quota < len(table):
            table = table.take(np.sort(random.choice(len(table), quota, replace=False)))
        selected, removed_now = unpack(table, first, excluded, earliest, random, history=history)
        records.extend(selected)
        removed += removed_now
    if not records:
        raise ValueError("No training feeds remain after removing evaluation items")
    return prepare_vectors(records, data.embeddings("train"), compact=True), removed


def evaluation_records(data, period, *, history=False):
    split = "test" if period == "test" else "val"
    start, end = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    bank = data.embeddings(split)
    for _, table in data.iter_shards(split, COLUMNS + (HISTORY_COLUMNS if history else [])):
        if split == "val":
            timestamp = table["timestamp"].to_numpy()
            table = table.filter(pa.array((timestamp >= start) & (timestamp < end)))
        if len(table):
            yield prepare_vectors(unpack(table, history=history)[0], bank)


def tensors(records, device, *, train):
    batch = {name: value.to(device) for name, value in pack([x.feed for x in records]).items()}
    center = torch.from_numpy(np.stack([record.center for record in records])).to(device)
    scale = torch.from_numpy(np.stack([record.scale for record in records])).to(device)
    sizes = torch.as_tensor([record.size for record in records], device=device, dtype=torch.float32)
    if train:
        recent = np.zeros(batch["valid"].shape, dtype=bool)
        offset = np.zeros(batch["valid"].shape, dtype=np.float32)
        for i, record in enumerate(records):
            recent[i, :len(record.recent)] = record.recent
            offset[i, :len(record.offset)] = record.offset
        batch["recent"] = torch.from_numpy(recent).to(device)
        batch["offset"] = torch.from_numpy(offset).to(device)
    return batch, center, scale, sizes


def choice_loss(scores, target, valid):
    labels = target * valid
    count = labels.sum(dim=1)
    logits = scores.masked_fill(~valid, -1.e4)
    losses = -(logits.log_softmax(dim=1) * labels).sum(dim=1) / count.clamp_min(1)
    return losses.sum() / (count > 0).sum().clamp_min(1)


def train_stage(model, optimizer, records, batch_size, device, rng):
    model.train()
    feeds = [record.feed for record in records]
    stats = np.zeros(4, dtype=np.float64)
    for group in batches(feeds, batch_size, rng):
        batch, center, scale, sizes = tensors([records[i] for i in group], device, train=True)
        logits = model(batch, center, scale, sizes) + batch["offset"].unsqueeze(-1)
        general = choice_loss(logits[..., 0], batch["target"], batch["valid"])
        fresh = choice_loss(logits[..., 1], batch["target"], batch["recent"] & batch["valid"])
        loss = .45 * general + .55 * fresh
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        stats += [float(general.detach()), float(fresh.detach()), 1.,
                  int((batch["recent"] & (batch["target"] > 0)).any(dim=1).sum())]
    return {"general_loss": stats[0] / stats[2], "fresh_loss": stats[1] / stats[2],
            "feeds_with_recent_positive": int(stats[3])}


@torch.inference_mode()
def scores_for(model, stages, batch_size, device, heads):
    model.eval()
    result = []
    for records in stages:
        feeds = [r.feed for r in records]
        for indices in batches(feeds, batch_size):
            selected = [records[i] for i in indices]
            batch, center, scale, sizes = tensors(selected, device, train=False)
            pred = model(batch, center, scale, sizes)[batch["valid"]].cpu().numpy()
            frame = {"feed_id": np.repeat(np.array([record.feed.feed_id for record in selected], np.int32),
                                         [len(record.feed.item_id) for record in selected]),
                     "item_id": np.concatenate([record.feed.item_id for record in selected])}
            frame.update({name: pred[:, HEADS.index(name)] for name in heads})
            result.append(pl.DataFrame(frame))
    if not result:
        raise ValueError("No candidates found in the requested split")
    frame = pl.concat(result)
    if any(not frame[name].is_finite().all() for name in heads):
        raise ValueError("Invalid content scores")
    return frame


def predict_checkpoint(data, state, period, size, device):
    history = state.get("cold_history", False)
    model = (HistoryColdRanker() if history else ColdRanker()).to(device)
    model.load_state_dict(state["model"])
    name = state["cold_ranker"]
    return scores_for(model, evaluation_records(data, period, history=history), size, device, [name]).rename({name: "score"})


def benchmark(meta, reference, score):
    joined = meta.with_columns(pl.Series("reference", reference), pl.Series("candidate", score))
    subsets = {
        "all_feeds": joined,
        "new_items_only": joined.filter(pl.col("prior_item_log_shows") == 0).filter(
            (pl.len().over("feed_id") >= 2) & (pl.col("target").sum().over("feed_id") > 0)
        ),
        "majority_new_feeds": joined.filter((pl.col("prior_item_log_shows") == 0).mean().over("feed_id") > .5),
    }
    result = {}
    for key, subset in subsets.items():
        if not len(subset):
            continue
        a = per_feed_ndcg(subset["feed_id"], subset["target"], subset["reference"])["ndcg"]
        b = per_feed_ndcg(subset["feed_id"], subset["target"], subset["candidate"])["ndcg"]
        result[key] = {"feeds": len(a), "candidates": len(subset), "reference": float(a.mean()),
                       "challenger": float(b.mean()), "mean_delta": float(b.mean() - a.mean())}
    return result


def truth_for(period):
    return pl.read_parquet(
        CACHE / f"{period}_fullprior.parquet",
        columns=KEYS + ["target", "timestamp", "prior_item_log_shows"],
    )


def train(args, data, device):
    root = args.run
    if (root / "training.json").exists() or (root / "progress.log").exists():
        raise FileExistsError("Choose a fresh run directory for training")
    inv = json.loads((args.inventory / "inventory.json").read_text())
    if file_id(inv["file"]["path"]) != inv["file"]:
        raise ValueError("Changed item-disjoint split")
    with np.load(inv["file"]["path"]) as source:
        first, ids, earliest = source["first"], source["excluded_ids"], int(source["earliest"])
    excluded = np.zeros(len(first), bool)
    excluded[ids] = True
    truth = truth_for("dev")
    raw_items = truth["item_id"].to_numpy()
    in_source = raw_items > 0
    if not excluded[raw_items[in_source]].all():
        raise ValueError("Development IDs were not explicitly excluded")
    official = truth["prior_item_log_shows"].to_numpy() == 0
    if not np.array_equal(official[in_source], first[raw_items[in_source]] == MISSING_DAY):
        raise ValueError("The train-inventory cold definition disagrees with the official prior cache")
    reference = ref_scores(truth, REFERENCE).to_numpy()
    history = args.history_anchor is not None
    used = set()
    provenance = {}
    if history:
        anchor = json.loads((args.history_anchor / "lock.json").read_text())["network"]
        if file_id(anchor["path"]) != anchor:
            raise ValueError("The original content checkpoint changed")
        state = torch.load(anchor["path"], weights_only=True, map_location=device)
        if state["unseen_item_inventory"] != inv["file"] or state.get("cold_history", False):
            raise ValueError("History training requires the original item-disjoint content ranker")
        model = HistoryColdRanker().to(device)
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if unexpected or any(not name.startswith(("history_head.", "event.")) for name in missing):
            raise ValueError("Incompatible content anchor")
        model.requires_grad_(False)
        model.history_head.requires_grad_(True)
        model.event.requires_grad_(True)
        history_manifest = json.loads((args.history_anchor / "training.json").read_text())
        used.update(shard for stage in history_manifest["stages"] for shard in stage["shards"])
        provenance["content_anchor"] = anchor
    else:
        model = ColdRanker().to(device)
    names = np.random.default_rng(SEED).permutation([name for name in data.shards("train") if name not in used])
    if args.stages * args.shards > len(names):
        raise ValueError("Too many training shards requested")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=.0006 if history else .001, weight_decay=.007)
    validation = list(evaluation_records(data, "dev", history=history))
    stages = []
    started = time.monotonic()
    total_feeds = 0
    for i in range(args.stages):
        stage = i + 1
        chosen = names[i * args.shards:(i + 1) * args.shards].tolist()
        records, removed = training_records(data, chosen, args.feeds, first, excluded, earliest,
                                            SEED + stage, history=history)
        total_feeds += len(records)
        summary = train_stage(model, optimizer, records, args.batch, device, np.random.default_rng(SEED + 100 + stage))
        del records
        summary.update(stage=stage, train_feeds=total_feeds, removed_evaluation_candidates=removed,
                       expected_eval_id_overlap=0, shards=chosen, seconds=round(time.monotonic() - started, 2))
        if stage % args.check_every == 0 or stage == args.stages:
            raw = scores_for(model, validation, args.batch, device, HEADS)
            joined = truth.select(KEYS).join(raw, on=KEYS, how="left", validate="1:1", maintain_order="left")
            if any(joined[name].null_count() for name in HEADS):
                raise ValueError("The content model is missing evaluation keys")
            summary["heads"] = {}
            for name in HEADS:
                name_score = joined[name].to_numpy()
                summary["heads"][name] = benchmark(truth, reference, name_score)
                save_prediction(root / f"{name}_{stage}_dev.parquet", raw.select(*KEYS, pl.col(name).alias("score")))
                checkpoint(root / f"{name}_{stage}.pt", cold_ranker=name, cold_history=history, model=model.state_dict(),
                           unseen_item_inventory=inv["file"], stage=stage, train_feeds=total_feeds)
        stages.append(summary)
        print(json.dumps(summary), flush=True)
        with (root / "progress.log").open("a") as stream:
            stream.write(json.dumps(summary) + "\n")
    write_json(root / "training.json", {"inventory": inv["file"], **provenance, "stages": stages})


def choose(run):
    if (run / "lock.json").exists():
        raise FileExistsError("An item-disjoint model is already locked")
    training = json.loads((run / "training.json").read_text())
    truth = truth_for("dev")
    reference = ref_scores(truth, REFERENCE).to_numpy()
    feed_times = truth.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    forward = truth["timestamp"].to_numpy() >= np.median(feed_times)
    choices = []
    for summary in training["stages"]:
        stage = summary["stage"]
        for name, result in summary.get("heads", {}).items():
            path = run / f"{name}_{stage}_dev.parquet"
            raw = ref_scores(truth, path).to_numpy()
            chronological = benchmark(truth.filter(forward), reference[forward], raw[forward])
            score = min(result["new_items_only"]["challenger"], chronological["new_items_only"]["challenger"])
            choices.append((score, stage, name, path, result, chronological))
    _, stage, name, path, all_items, last = max(choices, key=lambda row: row[0])
    with np.load(DIR / "counts.npz") as storage, threadpool_limits(limits=2):
        base = merge(list(inputs("dev", Inputs(storage))))
        chosen = evaluate(path, REFERENCE, base)
        chosen.update(mode=name, stage=stage, cold_benchmark=all_items, forward_cold_benchmark=last)
        diagnostics = [{"stage": trial[1], "mode": trial[2], "benchmark": trial[4], "forward_benchmark": trial[5]}
                       for trial in choices]
        lock_candidate(run, base, diagnostics, chosen, run / f"{name}_{stage}.pt",
                       selection_rule="Maximize the smaller of full and later development NDCG on unseen listings.")
    print(json.dumps(chosen, indent=2), flush=True)


def cold_audit(run):
    truth = truth_for("holdout")
    control = ref_scores(truth, Path("runs/v6/holdout.parquet")).to_numpy()
    raw = ref_scores(truth, run / "raw_holdout.parquet").to_numpy()
    manifest = json.loads((run / "lock.json").read_text())
    state = torch.load(manifest["network"]["path"], weights_only=True, map_location="cpu")
    inventory = state["unseen_item_inventory"]
    if file_id(inventory["path"]) != inventory:
        raise ValueError("Changed item-disjoint inventory")
    with np.load(inventory["path"]) as record:
        ids = record["excluded_ids"]
        items = truth["item_id"].to_numpy()
        present = items > 0
        if not np.isin(items[present], ids).all():
            raise ValueError("Some holdout IDs were not excluded")
        documented = truth["prior_item_log_shows"].to_numpy() == 0
        if not np.array_equal(documented[present], record["first"][items[present]] == MISSING_DAY):
            raise ValueError("The holdout prior cache and the item inventory disagree")
    value = benchmark(truth, control, raw)
    write_json(run / "cold_audit.json", value)
    print(json.dumps(value, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["inventory", "train", "choose", "cold-audit"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--inventory", type=Path, default=RUN)
    cli.add_argument("--stages", type=int, default=6)
    cli.add_argument("--shards", type=int, default=8)
    cli.add_argument("--feeds", type=int, default=32768)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--check-every", type=int, default=2)
    cli.add_argument("--history-anchor", type=Path, help="Continue an item-disjoint content model using history embeddings")
    args = cli.parse_args()
    if min(args.stages, args.shards, args.feeds, args.batch, args.threads, args.check_every) <= 0 or args.feeds < args.shards:
        cli.error("Invalid training budget")
    if args.history_anchor is not None and args.command != "train":
        cli.error("--history-anchor is only used during training")
    args.run.mkdir(exist_ok=True, parents=True)
    pa.set_cpu_count(2)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    if args.command == "inventory":
        inventory(args.run, CompetitionData())
    elif args.command == "train":
        train(args, CompetitionData(), torch.device("cpu"))
    elif args.command == "choose":
        choose(args.run)
    else:
        cold_audit(args.run)


if __name__ == "__main__":
    main()
