"""Train a candidate-conditioned history ranker and compare matched ablations."""

import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from avito_data import CompetitionData
from avito_eval import per_feed_ndcg
from avito_features import _ragged
from avito_final import file_id, write_json
from avito_neural import HistoryRanker, batches, loss_value, pack
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import DIR, Inputs, group_bounds, merge
from avito_v7_compare import evaluate, inputs, metrics, ref_scores, user_folds, with_signal
from avito_v7_interests import SOURCE, tensors
from avito_v7_joint import (
    KEYS, REFERENCE, Stage, evaluation_tables, load_start, lock_candidate, prepare_tables,
    save_prediction, training_tables,
)
from avito_v7_slate import batch_positions, checkpoint, move_batch


RUN = Path("runs/v7retrieval")
FROZEN = Path("runs/v7scale_audit/stage_32.pt")
V6_NEURAL = Path("runs/second/neural/model.pt")
WINDOWS = {"short": 32, "long": 256, "long_pairs": 256}
TEMPORAL_WINDOW = "age_bands"
TEMPORAL_WINDOWS = {"control": 256, "temporal": TEMPORAL_WINDOW}
AGE_BANDS = ((0, 8), (8, 32), (32, 256))
PAIR_WEIGHT = .3
NEIGHBORS = 8
SEED = 25643


@dataclass
class RetrievalStage:
    stage: Stage
    source: list[np.ndarray]
    distinct: list[np.ndarray]


def prepare(data, tables, split, *, train):
    stage = prepare_tables(data, tables, split, 256, train=train)
    source, distinct = [], []
    for table in tables:
        offset, items = _ragged(table["history__item_id"])
        source_offset, origins = _ragged(table[SOURCE])
        if not np.array_equal(offset, source_offset):
            raise ValueError("Event source and history items have different offsets")
        for start, end in zip(offset[:-1], offset[1:], strict=True):
            ids = items[start:end]
            _, first = np.unique(ids, return_index=True)
            keep = ids <= 0
            keep[first] = True
            distinct.append(keep)
            source.append(origins[start:end])
    return RetrievalStage(stage, source, distinct)


def batch_context(stage, group, device):
    selected = [stage.stage.logged.feeds[i] for i in group]
    batch = move_batch(pack(selected), device)
    history = tensors(stage.stage.history, group, device)
    dims = batch["hist_type"].shape
    origin = np.zeros(dims, np.int64)
    keep = np.zeros(dims, bool)
    for row, index in enumerate(group):
        length = len(stage.source[index])
        origin[row, :length] = stage.source[index]
        keep[row, :length] = stage.distinct[index]
    return selected, batch, history, torch.from_numpy(origin).to(device), torch.from_numpy(keep).to(device)


def prefix(batch, length):
    return {key: value[:, :length] if key.startswith("hist_") else value
            for key, value in batch.items()}


def feed_center(scores, valid):
    return scores - (scores * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1)


class RetrievalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_type = nn.Embedding(32, 4, padding_idx=0)
        self.source = nn.Embedding(64, 4, padding_idx=0)
        self.event_encoder = nn.Sequential(nn.Linear(13, 16), nn.GELU(), nn.Linear(16, 12))
        self.attention = nn.Linear(12, 1)
        self.correction = nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def summarize(self, event):
        values, types, sources, usable = event
        encoded = self.event_encoder(torch.cat([values, self.event_type(types), self.source(sources)], dim=-1))
        logits = self.attention(encoded).squeeze(-1).masked_fill(~usable, -1.e4)
        weight = logits.softmax(dim=-1) * usable
        mean = (encoded * weight.unsqueeze(-1)).sum(dim=-2)
        peak = encoded.masked_fill(~usable.unsqueeze(-1), -1.e4).amax(dim=-2)
        available = usable.any(dim=-1, keepdim=True)
        peak = torch.where(available, peak, 0.)
        return mean, peak, available

    def forward(self, candidate, event):
        mean, peak, available = self.summarize(event)
        value = self.correction(torch.cat([candidate, mean, peak], dim=-1)).squeeze(-1)
        return value * available.squeeze(-1)


class TemporalRetrievalHead(nn.Module):
    """Add a correction based on matching separately within each history age band."""

    def __init__(self, anchor=None):
        super().__init__()
        self.anchor = RetrievalHead() if anchor is None else copy.deepcopy(anchor)
        self.anchor.requires_grad_(False)
        self.band = nn.Sequential(nn.Linear(28, 16), nn.GELU())
        self.correction = nn.Sequential(nn.Linear(40 + 16 * len(AGE_BANDS), 40), nn.LayerNorm(40),
                                        nn.GELU(), nn.Linear(40, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, candidate, event):
        global_matches, groups = event
        base = self.anchor(candidate, global_matches)
        summaries, available_groups = [], []
        for matches in groups:
            mean, peak, available = self.anchor.summarize(matches)
            values, _, _, usable = matches
            best = values[..., :2].masked_fill(~usable.unsqueeze(-1), -1.).amax(dim=-2)
            best = best * available
            cosine = best[..., 0]
            contrast = feed_center(cosine, available.squeeze(-1)) * available.squeeze(-1)
            stats = torch.cat([mean, peak, best, contrast.unsqueeze(-1), available], dim=-1)
            summaries.append(self.band(stats) * available)
            available_groups.append(available)
        residual = self.correction(torch.cat([candidate, *summaries], dim=-1)).squeeze(-1)
        return base + residual * torch.cat(available_groups, dim=-1).any(dim=-1)


def select_events(index, similar, learned, same, age, origin, typ, usable):
    owner = torch.arange(len(typ), device=typ.device)[:, None, None]
    sem = similar.gather(2, index)
    projected = learned.gather(2, index)
    matching_category = same.gather(2, index).float()
    values = torch.stack([sem, projected, matching_category, age[index] / 5.55, sem - projected], dim=-1)
    return values, typ[owner, index], origin[owner, index], usable.gather(2, index)


def windows(batch, raw, learned, origin, keep, lengths):
    item = F.normalize(batch["items"].float(), dim=-1)
    history = F.normalize(batch["hist_items"].float(), dim=-1)
    similar = item @ history.transpose(1, 2)
    same = (batch["cat"].unsqueeze(-1) == batch["hist_cat"].unsqueeze(1)) & (batch["cat"].unsqueeze(-1) > 0)
    age = torch.arange(history.shape[1], device=history.device).float().log1p()
    valid = keep & batch["hist_valid"] & (history.square().sum(dim=-1) > 0)
    usable = valid.unsqueeze(1) & batch["valid"].unsqueeze(-1) & ~batch["missing"].unsqueeze(-1)
    search = (similar + .075 * same - .035 * age).masked_fill(~usable, -torch.inf)
    widths = {length for length in lengths if isinstance(length, int)}
    if TEMPORAL_WINDOW in lengths:
        widths.add(256)
    typ = batch["hist_type"]
    output = {}
    for length in widths:
        width = min(length, history.shape[1])
        _, index = search[..., :width].topk(min(NEIGHBORS, width), dim=-1)
        output[length] = select_events(index, similar, learned, same, age, origin, typ, usable)
    if TEMPORAL_WINDOW in lengths:
        priority = (.65 * similar + .35 * learned + .075 * same - .016 * age).masked_fill(~usable, -torch.inf)
        groups = []
        for start, end in AGE_BANDS:
            width = min(end, history.shape[1]) - start
            if width > 0:
                _, local = priority[..., start:start + width].topk(min(6, width), dim=-1)
                index = local + start
                matches = select_events(index, similar, learned, same, age, origin, typ, usable)
            else:
                values, types, origins, valid_events = output[256]
                matches = values[..., :1, :], types[..., :1], origins[..., :1], torch.zeros_like(valid_events[..., :1])
            groups.append(matches)
        output[TEMPORAL_WINDOW] = output[256], groups
    gap = feed_center(raw, batch["valid"])
    numeric = batch["numeric"].clamp(-8, 8)
    return output, numeric, gap


@torch.no_grad()
def model_inputs(frozen, batch, history, source, distinct, base_length, lengths, rival=None):
    short = prefix(batch, base_length)
    raw = frozen(short, history)
    projection = frozen.interests
    query = projection.candidates(batch["items"], batch["cat"])
    events = projection.candidates(batch["hist_items"], batch["hist_cat"])
    learned = query @ events.transpose(1, 2)
    retrieved, numeric, gap = windows(batch, raw, learned, source, distinct, lengths)
    recent = batch["hist_valid"].sum(dim=1, keepdim=True).float().log1p()
    similarities = (F.normalize(batch["items"].float(), dim=-1) *
                    F.normalize(batch["user"].float(), dim=-1).unsqueeze(1)).sum(dim=-1)
    context = torch.stack([gap, similarities, recent.expand_as(raw) / 5], dim=-1)
    return raw, torch.cat([query, numeric, context], dim=-1), retrieved, None if rival is None else rival(short)


def disagreement_loss(scores, first, second, batch, positions):
    positive = (batch["target"] > 0) & batch["valid"]
    row, selected = torch.where(positive)
    display = positions[row, selected, None]
    radius = (display // 10).clamp_min(4)
    near = (positions[row] - display).abs() <= radius
    preference_a = first[row] - first[row, selected, None]
    preference_b = second[row] - second[row, selected, None]
    disagree = ((preference_a > 0) & (preference_b < 0)) | ((preference_a < 0) & (preference_b > 0))
    viable = near & disagree & batch["valid"][row] & ~positive[row]
    hardness = torch.maximum(preference_a, preference_b).masked_fill(~viable, -torch.inf)
    _, alternatives = hardness.topk(min(8, scores.shape[1]), dim=1)
    supported = viable.gather(1, alternatives)
    margins = scores[row].gather(1, alternatives) - scores[row, selected, None]
    loss = (F.softplus(margins) * supported).sum(dim=1) / supported.sum(dim=1).clamp_min(1)
    weight = supported.any(dim=1) / positive.sum(dim=1)[row]
    return (loss * weight).sum() / weight.sum().clamp_min(1), int(supported.any(dim=1).sum()), len(row)


def local_exposure_loss(scores, batch, positions):
    positive = (batch["target"] > 0) & batch["valid"]
    row, chosen = torch.where(positive)
    position = positions[row, chosen, None]
    radius = (position // 12).clamp_min(4)
    nearby = batch["valid"][row] & ((positions[row] - position).abs() <= radius)
    contrast = scores[row].masked_fill(~nearby, -torch.inf)
    loss = contrast.logsumexp(dim=1) - scores[row, chosen]
    weight = 1 / positive.sum(dim=1)[row]
    return (loss * weight).sum() / weight.sum().clamp_min(1)


def category_log_mass(scores, batch):
    categories = batch["cat"]
    valid = batch["valid"]
    shape = (len(scores), 54)
    maxima = scores.new_full(shape, -torch.inf).scatter_reduce(
        1, categories, scores.masked_fill(~valid, -torch.inf), reduce="amax", include_self=True
    )
    maxima = torch.where(torch.isfinite(maxima), maxima, 0.)
    centered = (scores - maxima.gather(1, categories)).masked_fill(~valid, -torch.inf)
    mass = scores.new_zeros(shape).scatter_add(1, categories, centered.exp())
    return maxima + mass.clamp_min(1.e-10).log()


def category_loss(scores, batch):
    positive = (batch["target"] > 0) & batch["valid"]
    counts = positive.sum(dim=1)
    normalizer = category_log_mass(scores, batch).gather(1, batch["cat"])
    return ((normalizer - scores).mul(positive).sum(dim=1) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def fixed_category_mass(scores, anchor, batch):
    correction = category_log_mass(anchor, batch) - category_log_mass(scores, batch)
    return scores + correction.gather(1, batch["cat"])


def load_frozen(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model, exposure, length, used = load_start(device)
    model.load_state_dict(state["model"])
    exposure.load_state_dict(state["exposure"])
    model.eval().requires_grad_(False)
    exposure.eval().requires_grad_(False)
    return model, exposure, length, used | set(state["training_shards"])


def eval_stages(data, period):
    split = "test" if period == "test" else "val"
    for table in evaluation_tables(data, period):
        yield prepare(data, [table], split, train=False)


def score_stages(frozen, base_length, heads, windows_by_head, stages, size, device, *, within_category=False):
    entries = {name: [] for name in heads}
    for head in heads.values():
        head.eval()
    lengths = set(windows_by_head.values())
    with torch.inference_mode():
        for stage in stages:
            for group in batches(stage.stage.logged.feeds, size):
                selected, batch, history, source, distinct = batch_context(stage, group, device)
                raw, candidate, retrieved, _ = model_inputs(
                    frozen, batch, history, source, distinct, base_length, lengths
                )
                mask = batch["valid"]
                keys = {"feed_id": np.repeat(np.asarray([f.feed_id for f in selected], np.int32),
                                              [len(f.item_id) for f in selected]),
                        "item_id": np.concatenate([f.item_id for f in selected])}
                for name, head in heads.items():
                    selected_history = retrieved[windows_by_head[name]]
                    scores = raw + head(candidate, selected_history)
                    if within_category:
                        anchor = raw + head.anchor(candidate, selected_history[0])
                        scores = fixed_category_mass(scores, anchor, batch)
                    entries[name].append(pl.DataFrame({**keys, "score": scores[mask].cpu().numpy()}))
    output = {name: pl.concat(parts) for name, parts in entries.items()}
    if any(not frame["score"].is_finite().all() for frame in output.values()):
        raise ValueError("The history ranker returned nonfinite scores")
    return output


def predict_checkpoint(data, state, period, size, device):
    frozen_file = state["frozen"]
    if file_id(frozen_file["path"]) != frozen_file:
        raise ValueError("The frozen joint ranker changed")
    frozen, _, length, _ = load_frozen(frozen_file["path"], device)
    head_type = TemporalRetrievalHead if state["retrieval_window"] == TEMPORAL_WINDOW else RetrievalHead
    head = head_type().to(device)
    head.load_state_dict(state["head"])
    return score_stages(frozen, length, {"selected": head}, {"selected": state["retrieval_window"]},
                        eval_stages(data, period), size, device,
                        within_category=state.get("within_category", False))["selected"]


def temporal_heads(source, frozen_ref, device):
    lock = json.loads((source / "lock.json").read_text())
    entry = lock["network"]
    if file_id(entry["path"]) != entry:
        raise ValueError("The original history checkpoint changed")
    state = torch.load(entry["path"], map_location=device, weights_only=True)
    if state["frozen"] != frozen_ref or state["retrieval_window"] != 256:
        raise ValueError("Temporal training requires a compatible locked full-history checkpoint")
    stages = json.loads((source / "training.json").read_text())["stages"]
    completed = [stage for stage in stages if stage["stage"] <= state["stage"]]
    if not completed or completed[-1]["train_feeds"] != state["train_feeds"]:
        raise ValueError("Missing training provenance for the frozen history checkpoint")
    anchor = RetrievalHead().to(device)
    anchor.load_state_dict(state["head"])
    heads = {"control": anchor, "temporal": TemporalRetrievalHead(anchor).to(device)}
    return heads, {shard for stage in completed for shard in stage["shards"]}, entry


def train(args, device):
    run = args.run
    if (run / "training.json").exists():
        raise FileExistsError("Choose a new run directory")
    data = CompetitionData()
    torch.manual_seed(SEED)
    frozen_ref = file_id(FROZEN)
    frozen, exposure, base_length, used = load_frozen(FROZEN, device)
    frozen_rival = None
    if args.command == "train-temporal":
        windows_by_head = TEMPORAL_WINDOWS
        heads, extra_shards, anchor_ref = temporal_heads(args.source_run, frozen_ref, device)
        used.update(extra_shards)
        provenance = {"temporal_anchor": anchor_ref}
        if args.matched_exposure or args.within_category:
            windows_by_head = {"temporal": TEMPORAL_WINDOW}
            heads = {"temporal": heads["temporal"]}
        if args.matched_exposure:
            provenance["local_exposure_weight"] = .35
        if args.within_category:
            provenance["within_category_objective"] = True
    else:
        windows_by_head = WINDOWS
        frozen_rival = HistoryRanker().to(device)
        state = torch.load(V6_NEURAL, weights_only=True, map_location=device)
        if state["history_length"] != base_length:
            raise ValueError("Inconsistent history length for the fixed comparison model")
        frozen_rival.load_state_dict(state["model"])
        frozen_rival.eval().requires_grad_(False)
        used.update(state["training_shards"])
        anchor = RetrievalHead().to(device)
        heads = {name: copy.deepcopy(anchor) for name in windows_by_head}
        provenance = {"pair_mining_v6_neural": file_id(V6_NEURAL)}
    names = np.random.default_rng(SEED).permutation([s for s in data.shards("train") if s not in used])
    if args.stages * args.shards > len(names):
        raise ValueError("Insufficient unseen training shards")
    optimizers = {name: torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                         lr=.0006, weight_decay=.006)
                  for name, model in heads.items()}
    dev = list(eval_stages(data, "dev"))
    labels = pl.read_parquet(".avito_cache/dev_fullprior.parquet", columns=KEYS + ["target"])
    summaries = []
    started = time.monotonic()
    seen = 0
    for index in range(args.stages):
        stage_index = index + 1
        shards = names[index * args.shards:stage_index * args.shards].tolist()
        tables = training_tables(data, shards, args.feeds, SEED + index)
        stage = prepare(data, tables, "train", train=True)
        del tables
        seen += len(stage.stage.logged.feeds)
        pair_rows, positives = 0, 0
        losses = {name: [] for name in heads}
        for head in heads.values():
            head.train()
        for group in batches(stage.stage.logged.feeds, args.batch, np.random.default_rng(SEED + 1000 + index)):
            _, batch, history, source, distinct = batch_context(stage, group, device)
            positions = batch_positions(stage.stage.logged, group, batch["valid"].shape[1], device)
            offset, _ = exposure(positions, batch["valid"])
            raw, candidate, retrieved, rival = model_inputs(
                frozen, batch, history, source, distinct, base_length, set(windows_by_head.values()), rival=frozen_rival,
            )
            for name, head in heads.items():
                logits = raw + head(candidate, retrieved[windows_by_head[name]])
                loss = (category_loss(logits + offset, batch) if args.within_category
                        else loss_value(logits + offset, batch, "listwise"))
                if args.matched_exposure:
                    loss = .65 * loss + .35 * local_exposure_loss(logits, batch, positions)
                if name == "long_pairs":
                    extra, support, total = disagreement_loss(logits, raw, rival, batch, positions)
                    loss = loss + PAIR_WEIGHT * extra
                    pair_rows += support
                    positives += total
                optimizers[name].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 3.)
                optimizers[name].step()
                losses[name].append(float(loss.detach()))
        del stage
        outputs = score_stages(frozen, base_length, heads, windows_by_head, dev, args.batch, device,
                               within_category=args.within_category)
        scores = {}
        for name, raw in outputs.items():
            joined = labels.join(raw, on=KEYS, validate="1:1")
            if len(joined) != len(labels):
                raise ValueError("Validation predictions do not cover all candidates")
            scores[name] = float(per_feed_ndcg(joined["feed_id"], joined["target"], joined["score"])["ndcg"].mean())
            save_prediction(run / f"{name}_{stage_index}_dev.parquet", raw)
            checkpoint(run / f"{name}_{stage_index}.pt", frozen=frozen_ref,
                       head=heads[name].state_dict(), retrieval_window=windows_by_head[name],
                       mode=name, stage=stage_index, train_feeds=seen, within_category=args.within_category)
        summary = {"stage": stage_index, "train_feeds": seen, "shards": shards, "standalone": scores,
                   "loss": {name: float(np.mean(values)) for name, values in losses.items()},
                   "positives_with_disagreement_pair": pair_rows, "positives": positives,
                   "seconds": round(time.monotonic() - started, 2)}
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
        with (run / "progress.log").open("a") as output:
            output.write(json.dumps(summary) + "\n")
    write_json(run / "training.json", {"frozen": frozen_ref, **provenance, "stages": summaries})


def exact_pairs(meta, current, joint, logits):
    bounds = group_bounds(meta)
    labels = meta["target"].to_numpy().astype(bool)
    discount = 1 / np.log2(np.arange(np.diff(bounds).max()) + 2)
    ideal = np.r_[0, discount.cumsum()]
    positives, negatives, weights = [], [], []
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        y = labels[start:end]
        pos = np.flatnonzero(y)
        v6 = current[start:end]
        other = joint[start:end]
        pool = np.union1d(np.argsort(-v6, kind="stable")[:20], np.argsort(-other, kind="stable")[:20])
        neg = pool[~y[pool]]
        if not len(pos) or not len(neg):
            continue
        v6_margin = v6[pos, None] - v6[neg]
        joint_margin = other[pos, None] - other[neg]
        p, n = np.nonzero((v6_margin * joint_margin) < 0)
        if not len(p):
            continue
        order = np.lexsort((y, -logits[start:end]))
        ranks = np.argsort(order)
        positives.append(start + pos[p])
        negatives.append(start + neg[n])
        weights.append(np.abs(discount[ranks[pos[p]]] - discount[ranks[neg[n]]]) / ideal[len(pos)])
    if not positives:
        return np.empty(0, int), np.empty(0, int), np.empty(0, np.float32)
    weight = np.concatenate(weights).astype(np.float32)
    return np.concatenate(positives), np.concatenate(negatives), weight / weight.sum()


def pair_calibration(batch, augmented, joint, train, *, retrieval_only=False):
    accepted = fit(batch.design, batch.base, batch.meta, train, batch.names)
    current = predict(batch.design, batch.base, accepted)
    model = fit(augmented.design, augmented.base, augmented.meta, train, augmented.names)
    smooth = predict(augmented.design, augmented.base, model)
    p, n, weight = exact_pairs(augmented.meta.filter(train), current[train], joint[train], smooth[train])
    if not len(p):
        return current, smooth, model, 0
    columns = slice(len(batch.names), None) if retrieval_only else slice(None)
    design = augmented.design[train, columns]
    standardized = np.clip((design - model["center"][columns]) / model["scale"][columns], -8, 8)
    difference = standardized[p] - standardized[n]
    margin = smooth[train][p] - smooth[train][n]
    penalty = .18

    def objective(coef):
        delta = coef.astype(np.float32)
        value = margin + difference @ delta
        cost = np.logaddexp(0., -value) @ weight + penalty * (coef @ coef) / 2
        grad = difference.T @ (-weight * expit(-value)) + penalty * coef
        return float(cost), grad

    result = minimize(objective, np.zeros(difference.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 35, "ftol": 1.e-8})
    if not np.isfinite(result.x).all():
        raise ValueError("Exact pair calibration returned nonfinite weights")
    coefficients = model["coef"].copy()
    coefficients[columns] += result.x.astype(np.float32)
    updated = {**model, "coef": coefficients}
    return current, predict(augmented.design, augmented.base, updated), updated, len(p)


def compare_pairs(batch, trial, *, retrieval_only=False):
    raw = pl.read_parquet(trial["signal"]["path"])
    augmented = with_signal(batch, raw)
    joint = ref_scores(batch.meta, FROZEN.with_name(FROZEN.stem + "_dev.parquet")).to_numpy()
    if not np.isfinite(joint).all():
        raise ValueError("Frozen joint predictions do not cover development keys")
    fold = user_folds(batch.meta)
    oof = np.empty(len(batch.meta), np.float32)
    reference = np.empty_like(oof)
    for i in range(3):
        test = fold == i
        before, after, _, _ = pair_calibration(batch, augmented, joint, ~test, retrieval_only=retrieval_only)
        reference[test], oof[test] = before[test], after[test]
    if not np.allclose(reference, ref_scores(batch.meta, REFERENCE).to_numpy(), rtol=0, atol=1.e-6):
        raise ValueError("Pair calibration failed to reproduce the held-out v6 scores")
    times = batch.meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
    late = batch.meta["timestamp"].to_numpy() >= np.median(times)
    before, after, _, pairs = pair_calibration(batch, augmented, joint, ~late, retrieval_only=retrieval_only)
    mode = "retrieval_coefficients_on_disagreements" if retrieval_only else "v6_joint_disagreements"
    return {**trial, "calibration": mode, "train_pairs_forward": pairs,
            "oof": metrics(batch.meta, reference, oof),
            "forward": metrics(batch.meta.filter(late), before[late], after[late])}, augmented, joint


def development_gain(trial):
    return min(trial["oof"]["mean_delta"], trial["forward"]["mean_delta"])


def choose(run):
    if (run / "lock.json").exists():
        raise FileExistsError("A retrieval model is already locked")
    training = json.loads((run / "training.json").read_text())
    trials = []
    last = training["stages"][-1]["stage"]
    stages = {1, last}
    if "temporal_anchor" in training:
        stages.add(max(1, last // 2))
    with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
        base = merge(list(inputs("dev", Inputs(archive))))
        for summary in training["stages"]:
            stage = summary["stage"]
            if stage not in stages:
                continue
            for name, value in summary["standalone"].items():
                path = run / f"{name}_{stage}_dev.parquet"
                row = evaluate(path, REFERENCE, base)
                row.update(mode=name, stage=stage, standalone_ndcg=value)
                trials.append(row)
                print(json.dumps(row), flush=True)
        best = max(trials, key=development_gain)
        weights = None
        if "temporal_anchor" not in training:
            pair_trial, augmented, joint = compare_pairs(base, best)
            trials.append(pair_trial)
            print(json.dumps(pair_trial), flush=True)
            if development_gain(pair_trial) > development_gain(best):
                best = pair_trial
                _, _, weights, _ = pair_calibration(base, augmented, joint, np.ones(len(base.meta), dtype=bool))
        lock_candidate(run, base, trials, best, run / f"{best['mode']}_{best['stage']}.pt", weights=weights)
    print(f"Locked {best['mode']} at stage {best['stage']}", flush=True)


def focused_calibration(run, source_run):
    if (run / "pair_comparison.json").exists() or (run / "lock.json").exists():
        raise FileExistsError("Choose a new run directory")
    source = json.loads((source_run / "lock.json").read_text())
    reference = source["winner"]
    network = Path(source["network"]["path"])
    if file_id(network) != source["network"] or file_id(reference["signal"]["path"]) != reference["signal"]:
        raise ValueError("The original retrieval checkpoint or development scores changed")
    with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
        base = merge(list(inputs("dev", Inputs(archive))))
        trial, augmented, joint = compare_pairs(base, reference, retrieval_only=True)
        chosen = development_gain(trial) > development_gain(reference)
        if chosen:
            _, _, weights, _ = pair_calibration(base, augmented, joint, np.ones(len(base.meta), dtype=bool),
                                                 retrieval_only=True)
            lock_candidate(run, base, [reference, trial], trial, network, weights=weights)
    report = {"reference": reference, "candidate": trial, "selected": chosen}
    write_json(run / "pair_comparison.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "train-temporal", "choose", "focused-calibration"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--source-run", type=Path, default=RUN)
    cli.add_argument("--matched-exposure", action="store_true", help="Add within-position comparisons in temporal training")
    cli.add_argument("--within-category", action="store_true", help="Train conditional order within each category")
    cli.add_argument("--stages", type=int, default=4)
    cli.add_argument("--shards", type=int, default=8)
    cli.add_argument("--feeds", type=int, default=16384)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    if min(args.stages, args.shards, args.feeds, args.batch, args.threads) < 1 or args.feeds < args.shards:
        cli.error("Training budgets must be positive and include a feed per shard")
    if args.matched_exposure and args.command != "train-temporal":
        cli.error("--matched-exposure requires train-temporal")
    if args.within_category and (args.command != "train-temporal" or args.matched_exposure):
        cli.error("--within-category requires its own train-temporal run")
    args.run.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    pa.set_cpu_count(2)
    if args.command in ("train", "train-temporal"):
        train(args, torch.device("cpu"))
    elif args.command == "choose":
        choose(args.run)
    else:
        focused_calibration(args.run, args.source_run)


if __name__ == "__main__":
    main()
