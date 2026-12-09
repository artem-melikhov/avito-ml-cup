"""Fine-tune the pretrained interest encoder to rank complete Avito feeds."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from avito_compact import compact_embeddings
from avito_data import CompetitionData
from avito_eval import per_feed_ndcg, validate_submission
from avito_final import DEV_END, DEV_START, HOLDOUT_END, file_id, write_json, write_new
from avito_neural import COLUMNS, HISTORY, batches, feeds_from_table, flat, loss_value, pack, vectors
from avito_rank import atomic_output
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import DIR, Inputs, merge, report
from avito_v7_compare import evaluate, inputs, ref_scores, with_signal
from avito_v7_interests import InterestRanker, SOURCE, extract_history, tensors
from avito_v7_slate import POSITION, START, LoggedStage, PositionCurve, SlateRanker, batch_positions, checkpoint, move_batch


RUN = Path("runs/v7joint")
SLATE = Path("runs/v7slate/stage_6.pt")
INTEREST = Path("runs/v7interests/stage_20.pt")
REFERENCE = Path("runs/v7slate/v6_dev.parquet")
V6_HOLDOUT = Path("runs/v6/holdout.parquet")
V6_SUBMISSION = Path("submission_v6.parquet")
MIN_GAIN = .003
KEYS = ["feed_id", "item_id"]
ITEM = "item_id__embedding_idx"
COLUMNS_WITH_HISTORY = COLUMNS + HISTORY + [SOURCE, "history__item_id"]


class JointRanker(nn.Module):
    """Combine slate scores with a supervised, trainable estimate of user interests."""

    def __init__(self, anchor, slate, interest):
        super().__init__()
        self.slate = SlateRanker(anchor)
        self.slate.load_state_dict(slate)
        self.interests = InterestRanker()
        self.interests.load_state_dict(interest)
        self.correction = nn.Sequential(nn.Linear(109, 64), nn.LayerNorm(64), nn.GELU(),
                                        nn.Dropout(.08), nn.Linear(64, 1))
        nn.init.normal_(self.correction[-1].weight, std=.005)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, batch, history):
        row_score = self.slate(batch)
        candidates = self.interests.candidates(batch["items"], batch["cat"])
        intents, events = self.interests.history(history, include_events=True)
        similarity = candidates @ intents.transpose(1, 2)
        nearest = (7 * similarity).softmax(dim=-1) @ intents
        valid_history = history["index"] >= 0
        contact = (candidates @ events.transpose(1, 2)).masked_fill(~valid_history[:, None, :], -1.)
        top = contact.clamp_min(0).topk(3, dim=-1).values.mean(dim=-1)
        recent = contact[..., :8].amax(dim=-1).clamp_min(0)
        strong = contact.masked_fill(history["event"][:, None, :] < 2, -1.).amax(dim=-1).clamp_min(0)
        valid = batch["valid"]
        size = valid.sum(dim=1, keepdim=True).clamp_min(1)
        centered = row_score - (row_score * valid).sum(dim=1, keepdim=True) / size
        reliability = valid_history.any(dim=1, keepdim=True) & ~batch["missing"]
        extra = torch.cat([
            candidates, nearest, candidates * nearest, similarity, batch["numeric"],
            torch.stack([centered, top, recent, strong], dim=-1),
        ], dim=-1)
        correction = self.correction(extra).squeeze(-1)
        return row_score + correction * reliability


@dataclass
class Stage:
    logged: LoggedStage
    history: dict


def prepare_tables(data, tables, split, length, *, train):
    bank = data.embeddings(split)
    encoded = [extract_history(table) for table in tables]
    if train:
        refs = [pa.table({
            ITEM: table[ITEM],
            HISTORY[0]: pc.list_slice(table[HISTORY[0]], 0, length),
        }) for table in tables]
        refs.extend(pa.table({
            ITEM: pa.FixedSizeListArray.from_arrays(context["index"].ravel(), context["index"].shape[1]),
        }) for context in encoded)
        bank = compact_embeddings(bank, refs)
    feeds, positions = [], []
    for table in tables:
        feeds.extend(feeds_from_table(table, bank, length))
        if train:
            offsets = table["pos"].combine_chunks().offsets.to_numpy()
            values = flat(table, "pos")
            positions.extend(values[lo:hi] for lo, hi in zip(offsets[:-1], offsets[1:]))
    if train and (len(feeds) != len(positions) or
                  any(len(feed.item_id) != len(pos) for feed, pos in zip(feeds, positions))):
        raise ValueError("Training positions do not cover the complete feeds")
    history = {key: np.concatenate([context[key] for context in encoded]) for key in encoded[0]}
    history["past"] = vectors(history["index"], bank)
    return Stage(LoggedStage(feeds, positions), history)


def training_tables(data, shards, limit, seed):
    random = np.random.default_rng(seed)
    tables = []
    for i, shard in enumerate(shards):
        table = data.read_shard(shard, COLUMNS_WITH_HISTORY + ["pos", "target"])
        maximum = limit // len(shards) + int(i < limit % len(shards))
        if maximum < len(table):
            table = table.take(np.sort(random.choice(len(table), maximum, replace=False)))
        tables.append(table)
    return tables


def prepare_train(data, shards, limit, length, seed):
    return prepare_tables(data, training_tables(data, shards, limit, seed), "train", length, train=True)


def evaluation_tables(data, period):
    split = "test" if period == "test" else "val"
    start, stop = (DEV_START, DEV_END) if period == "dev" else (DEV_END, HOLDOUT_END)
    for _, table in data.iter_shards(split, COLUMNS_WITH_HISTORY):
        if split == "val":
            timestamp = table["timestamp"].to_numpy()
            table = table.filter(pa.array((timestamp >= start) & (timestamp < stop)))
        if len(table):
            yield table


def prepare_eval(data, period, length):
    split = "test" if period == "test" else "val"
    for table in evaluation_tables(data, period):
        yield prepare_tables(data, [table], split, length, train=False)


def matched_pair_loss(relevance, batch, positions):
    positive = (batch["target"] > 0) & batch["valid"]
    row, item = torch.where(positive)
    if len(item) == 0:
        return relevance.sum() * 0.
    reference_pos = positions[row, item, None]
    gap = (positions[row] - reference_pos).abs()
    radius = torch.maximum(torch.full_like(reference_pos, 4), reference_pos // 10)
    eligible = (gap <= radius) & batch["valid"][row] & ~positive[row]
    comparisons = relevance[row]
    hardness = comparisons.detach().masked_fill(~eligible, -torch.inf)
    _, indices = hardness.topk(min(8, hardness.shape[1]), dim=1)
    selected = eligible.gather(1, indices)
    margins = comparisons.gather(1, indices) - relevance[row, item, None]
    per_positive = (F.softplus(margins) * selected).sum(dim=1) / selected.sum(dim=1).clamp_min(1)
    eligible_positive = selected.any(dim=1)
    weights = eligible_positive / positive.sum(dim=1)[row]
    return (per_positive * weights).sum() / weights.sum().clamp_min(1.)


def fit_stage(model, exposure, optimizer, stage, size, device, rng, *, matched_pairs=0.):
    model.train()
    losses = []
    feeds = stage.logged.feeds
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    for group in batches(feeds, size, rng):
        batch = move_batch(pack([feeds[i] for i in group]), device)
        history = tensors(stage.history, group, device)
        pos = batch_positions(stage.logged, group, batch["valid"].shape[1], device)
        offset, penalty = exposure(pos, batch["valid"])
        relevance = model(batch, history)
        value = loss_value(relevance + offset, batch, "listwise") + penalty
        if matched_pairs:
            value = value + matched_pairs * matched_pair_loss(relevance, batch, pos)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        nn.utils.clip_grad_norm_(parameters, 3.)
        optimizer.step()
        losses.append(value.detach().item())
    return float(np.mean(losses))


@torch.inference_mode()
def predictions(model, stages, size, device):
    model.eval()
    output = []
    for stage in stages:
        feeds = stage.logged.feeds
        for group in batches(feeds, size):
            selected = [feeds[i] for i in group]
            batch = move_batch(pack(selected), device)
            history = tensors(stage.history, group, device)
            values = model(batch, history)[batch["valid"]].cpu().numpy().astype(np.float32)
            output.append(pl.DataFrame({
                "feed_id": np.repeat(np.array([feed.feed_id for feed in selected], dtype=np.int32),
                                     [len(feed.item_id) for feed in selected]),
                "item_id": np.concatenate([feed.item_id for feed in selected]), "score": values,
            }))
    result = pl.concat(output)
    if not result["score"].is_finite().all():
        raise ValueError("Non-finite joint scores")
    return result


def load_start(device):
    anchor = torch.load(START, weights_only=True, map_location="cpu")
    slate = torch.load(SLATE, weights_only=True, map_location="cpu")
    interest = torch.load(INTEREST, weights_only=True, map_location="cpu")
    model = JointRanker(anchor["model"], slate["slate"], interest["model"]).to(device)
    exposure = PositionCurve(json.loads(POSITION.read_text())).to(device)
    exposure.load_state_dict(slate["exposure"])
    used = set(anchor["training_shards"]) | set(slate["training_shards"])
    return model, exposure, int(anchor["history_length"]), used


def save_prediction(path, frame):
    with atomic_output(path) as temporary:
        frame.write_parquet(temporary, compression="zstd")


def train(args, device):
    torch.manual_seed(args.seed)
    data = CompetitionData()
    model, exposure, length, used = load_start(device)
    shards = [shard for shard in data.shards("train") if shard not in used]
    need = args.stages * args.shards
    if need > len(shards) or args.feeds < args.shards:
        raise ValueError("Insufficient unused supervised training shards")
    selected = np.random.default_rng(args.seed).permutation(shards)[:need].tolist()
    optimizer = torch.optim.AdamW([
        {"params": model.slate.parameters(), "lr": 2.e-4},
        {"params": model.interests.parameters(), "lr": 1.5e-4},
        {"params": model.correction.parameters(), "lr": 5.e-4},
        {"params": exposure.parameters(), "lr": 2.e-4},
    ], weight_decay=.003)
    val = list(prepare_eval(data, "dev", length))
    truth = pl.read_parquet(".avito_cache/dev_fullprior.parquet", columns=KEYS + ["target"])
    fit_log = []
    seen = 0
    start = time.monotonic()
    first = 0
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location="cpu")
        first = saved["stage"]
        fit_log = json.loads((args.run / "training.json").read_text())["stages"]
        if (first > len(fit_log) or first >= args.stages or fit_log[first - 1]["stage"] != first
                or saved["training_shards"] != selected[:first * args.shards]):
            raise ValueError("Resume checkpoint does not match the study")
        if "matched_pairs" in saved and saved["matched_pairs"] != args.matched_pairs:
            raise ValueError("Resume with the same matched-pair loss weight as the checkpoint")
        fit_log = fit_log[:first]
        model.load_state_dict(saved["model"])
        exposure.load_state_dict(saved["exposure"])
        optimizer.load_state_dict(saved["optimizer"])
        if "rng_state" in saved:
            torch.set_rng_state(saved["rng_state"])
        start -= fit_log[-1]["seconds"]
        seen = saved["train_feeds"]
    elif (args.run / "training.json").exists():
        raise FileExistsError("Use --resume or a new run directory")
    for index in range(first, args.stages):
        stage_number = index + 1
        names = selected[index * args.shards:stage_number * args.shards]
        training = prepare_train(data, names, args.feeds, length, args.seed + index)
        seen += len(training.logged.feeds)
        loss = fit_stage(model, exposure, optimizer, training, args.batch, device,
                         np.random.default_rng(args.seed + 1000 + index), matched_pairs=args.matched_pairs)
        del training
        stats = {"stage": stage_number, "train_feeds": seen, "loss": loss,
                 "seconds": round(time.monotonic() - start, 2)}
        if args.matched_pairs:
            stats["matched_pairs"] = args.matched_pairs
        if stage_number % args.check_every == 0 or stage_number == args.stages:
            raw = predictions(model, val, args.batch, device)
            joined = truth.join(raw, on=KEYS, validate="1:1")
            if len(joined) != len(truth):
                raise ValueError("Development keys differ from the reference")
            stats["ndcg"] = per_feed_ndcg(joined["feed_id"], joined["target"], joined["score"])["ndcg"].mean()
            save_prediction(args.run / f"stage_{stage_number}_dev.parquet", raw)
            checkpoint(args.run / f"stage_{stage_number}.pt", stage=stage_number, history=length,
                       model=model.state_dict(), exposure=exposure.state_dict(), optimizer=optimizer.state_dict(),
                       rng_state=torch.get_rng_state(), train_feeds=seen,
                       training_shards=selected[:stage_number * args.shards], matched_pairs=args.matched_pairs)
        fit_log.append(stats)
        with atomic_output(args.run / "training.json") as path:
            path.write_text(json.dumps({"initial_weights": [file_id(p) for p in (SLATE, INTEREST)],
                                        "stages": fit_log}, indent=2) + "\n")
        print(json.dumps(stats), flush=True)


def choose(run):
    if (run / "lock.json").exists():
        raise FileExistsError("The development selection is already locked")
    stages = json.loads((run / "training.json").read_text())["stages"]
    with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
        base = merge(list(inputs("dev", Inputs(archive))))
        trials = []
        for stage in stages:
            if "ndcg" not in stage:
                continue
            raw = run / f"stage_{stage['stage']}_dev.parquet"
            trial = evaluate(raw, REFERENCE, base)
            trial.update(stage=stage["stage"], standalone_ndcg=stage["ndcg"])
            trials.append(trial)
            print(json.dumps(trial), flush=True)
        best = max(trials, key=lambda r: min(r["oof"]["mean_delta"], r["forward"]["mean_delta"]))
        lock_candidate(run, base, trials, best, run / f"stage_{best['stage']}.pt")
    print(f"Locked stage {best['stage']}", flush=True)


def lock_candidate(run, base, trials, best, network, *, weights=None,
                   selection_rule="Maximize the smaller of the two dev deltas."):
    signal = pl.read_parquet(best["signal"]["path"])
    batch = with_signal(base, signal)
    if weights is None:
        weights = fit(batch.design, batch.base, batch.meta, np.ones(len(batch.meta), dtype=bool), batch.names)
    with atomic_output(run / "calibration.npz") as path, path.open("wb") as out:
        np.savez(out, **weights)
    lock = {"winner": best, "trials": trials, "feature_names": batch.names,
            "network": file_id(network), "calibration": file_id(run / "calibration.npz"),
            "reference_holdout": file_id(V6_HOLDOUT), "reference_submission": file_id(V6_SUBMISSION),
            "selection_rule": selection_rule, "required_holdout_delta": MIN_GAIN}
    write_json(run / "lock.json", lock)


def checkpoint_predictions(path, period, size, device):
    state = torch.load(path, weights_only=True, map_location=device)
    data = CompetitionData()
    if "cold_ranker" in state:
        from avito_v7_cold import predict_checkpoint

        return predict_checkpoint(data, state, period, size, device)
    if "retrieval_window" in state:
        from avito_v7_retrieval import predict_checkpoint

        return predict_checkpoint(data, state, period, size, device)
    model, _, length, _ = load_start(device)
    model.load_state_dict(state["model"])
    return predictions(model, prepare_eval(data, period, length), size, device)


def score(run, period, size, device):
    if period == "holdout" and (run / "holdout_source.json").exists():
        raise FileExistsError("Locked holdout predictions already exist")
    lock = json.loads((run / "lock.json").read_text())
    for artifact in (lock["network"], lock["calibration"], lock["reference_holdout"], lock["reference_submission"]):
        if artifact != file_id(artifact["path"]):
            raise ValueError(f"Locked artifact changed: {artifact['path']}")
    raw = checkpoint_predictions(lock["network"]["path"], period, size, device)
    outputs = []
    with np.load(DIR / "counts.npz") as archive, np.load(run / "calibration.npz") as model_file:
        state = Inputs(archive)
        weights = dict(model_file)
        with threadpool_limits(limits=2):
            for base in inputs(period, state):
                batch = with_signal(base, raw)
                if batch.names != lock["feature_names"]:
                    raise ValueError("Feature schema differs from calibration")
                score = predict(batch.design, batch.base, weights).astype(np.float32)
                outputs.append(batch.meta.select(KEYS).with_columns(pl.Series("score", score)))
    result = pl.concat(outputs)
    if period == "test":
        validate_submission(result, "sample_submission.parquet")
        write_new(Path("submission_v7.parquet"), lambda out: result.write_parquet(out, compression="zstd"))
        counts = validate_submission("submission_v7.parquet", "sample_submission.parquet")
        write_json(run / "submission.json", {"output": file_id("submission_v7.parquet"), **counts})
    else:
        path = run / "holdout.parquet"
        raw_path = run / "raw_holdout.parquet"
        write_new(raw_path, lambda out: raw.write_parquet(out, compression="zstd"))
        write_new(path, lambda out: result.write_parquet(out, compression="zstd"))
        write_json(run / "holdout_source.json", {
            "lock": file_id(run / "lock.json"), "prediction": file_id(path), "raw_prediction": file_id(raw_path),
        })


def audit(run):
    lock_path = run / "lock.json"
    lock = json.loads(lock_path.read_text())
    source = json.loads((run / "holdout_source.json").read_text())
    if (lock["reference_holdout"] != file_id(V6_HOLDOUT) or source["lock"] != file_id(lock_path)
            or source["prediction"] != file_id(run / "holdout.parquet")
            or source["raw_prediction"] != file_id(run / "raw_holdout.parquet")):
        raise ValueError("Holdout scores differ from the locked comparison")
    truth = pl.read_parquet(".avito_cache/holdout_fullprior.parquet", columns=KEYS + ["user_id", "target"])
    current = ref_scores(truth, V6_HOLDOUT)
    candidate = ref_scores(truth, run / "holdout.parquet")
    standalone = ref_scores(truth, run / "raw_holdout.parquet")
    result = report(truth, current, candidate, n_boot=5000)
    result["reference"] = result.pop("v5")
    result["challenger"] = result.pop("v6")
    result["standalone_ndcg"] = per_feed_ndcg(truth["feed_id"], truth["target"], standalone)["ndcg"].mean()
    result.update(required_delta=MIN_GAIN, release=result["mean_delta"] >= MIN_GAIN,
                  lock=file_id(lock_path), prediction=file_id(run / "holdout.parquet"))
    write_json(run / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "choose", "holdout", "audit", "test"])
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--stages", type=int, default=16)
    cli.add_argument("--shards", type=int, default=8)
    cli.add_argument("--feeds", type=int, default=32768)
    cli.add_argument("--check-every", type=int, default=4)
    cli.add_argument("--batch", type=int, default=64)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--seed", type=int, default=7921)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--matched-pairs", type=float, default=0., help="Weight of the matched-position hard pair loss")
    args = cli.parse_args()
    if not np.isfinite(args.matched_pairs) or args.matched_pairs < 0:
        cli.error("--matched-pairs must be finite and nonnegative")
    if min(args.stages, args.shards, args.feeds, args.check_every, args.batch) < 1:
        cli.error("Training budgets must be positive")
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    pa.set_cpu_count(2)
    device = torch.device(args.device)
    if args.command == "train":
        train(args, device)
    elif args.command == "choose":
        choose(args.run)
    elif args.command == "audit":
        audit(args.run)
    else:
        if args.command == "test":
            audit_result = json.loads((args.run / "audit.json").read_text())
            if (not audit_result["release"] or audit_result["mean_delta"] < MIN_GAIN
                    or audit_result["lock"] != file_id(args.run / "lock.json")
                    or audit_result["prediction"] != file_id(args.run / "holdout.parquet")):
                raise ValueError("Cannot export: locked late-block gain is below +0.003 or audit changed")
        score(args.run, args.command, args.batch, device)


if __name__ == "__main__":
    main()
