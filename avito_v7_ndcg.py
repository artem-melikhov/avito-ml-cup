"""Test a smooth full-feed NDCG objective using the v6 features."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from avito_final import write_json
from avito_v5_domain_logit import fit, predict
from avito_v6_stack import DIR, Inputs, group_bounds, merge
from avito_v7_compare import RUN, inputs, metrics, ref_scores, user_folds


TEMPERATURE = .18
EPOCHS = 5
SIZE = 96


def prepare(batch, mask):
    frame = batch.meta.filter(mask)
    offsets = group_bounds(frame)
    start, sizes = offsets[:-1], np.diff(offsets)
    labels = frame["target"].to_numpy()
    return batch.design[mask], batch.base[mask], labels, start, sizes


def soft_ndcg(logits, positive, present, valid):
    """Approximate the rank of only the positives against all feed candidates."""
    good = logits.gather(1, positive)
    against = (logits[:, None, :] - good[:, :, None]) / TEMPERATURE
    soft_rank = .5 + (against.sigmoid() * valid[:, None, :]).sum(dim=2)
    discount = torch.reciprocal(torch.log2(1. + soft_rank))
    ideal = torch.reciprocal(torch.log2(2. + torch.arange(positive.shape[1], device=logits.device)))
    return ((discount * present).sum(dim=1) / (ideal * present).sum(dim=1)).mean()


def refine(batch, select, state, seed):
    x, offset, label, starts, sizes = prepare(batch, select)
    x = np.clip((x - state["center"]) / state["scale"], -8, 8)
    frozen = torch.from_numpy(state["coef"])
    correction = nn.Parameter(torch.zeros_like(frozen))
    optimizer = torch.optim.AdamW([correction], lr=.0015)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        shuffled = rng.permutation(len(starts))
        for block in range(0, len(shuffled), SIZE * 10):
            group = shuffled[block:block + SIZE * 10]
            group = group[np.argsort(sizes[group], kind="stable")]
            for start in range(0, len(group), SIZE):
                group_ids = group[start:start + SIZE]
                lengths = sizes[group_ids]
                positions = np.arange(lengths.max())
                valid = positions[None, :] < lengths[:, None]
                indices = starts[group_ids, None] + np.minimum(positions[None, :], lengths[:, None] - 1)
                y = label[indices].astype(bool) & valid
                # Keep padding separated from real positions when listing positives.
                positive = [np.flatnonzero(v) for v in y]
                width = max(map(len, positive))
                gathered = np.zeros((len(group_ids), width), dtype=np.int64)
                present = np.zeros(gathered.shape, dtype=bool)
                for i, indexes in enumerate(positive):
                    gathered[i, :len(indexes)] = indexes
                    present[i, :len(indexes)] = True
                design = torch.from_numpy(x[indices])
                base = torch.from_numpy(offset[indices])
                logits = base + design @ (frozen + correction)
                value = soft_ndcg(logits, torch.from_numpy(gathered),
                                  torch.from_numpy(present), torch.from_numpy(valid))
                loss = 1. - value + .30 * correction.square().sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    return {**state, "coef": frozen.numpy() + correction.detach().numpy()}


def predictions(batch, select, seed):
    # Refit the base using only the same training rows used for the correction.
    state = fit(batch.design, batch.base, batch.meta, select, batch.names)
    improved = refine(batch, select, state, seed)
    x, offset = batch.design[~select], batch.base[~select]
    return predict(x, offset, state), predict(x, offset, improved)


def evaluate(args):
    with np.load(DIR / "counts.npz") as archive, threadpool_limits(limits=2):
        batch = merge(list(inputs("dev", Inputs(archive))))
        feeds = batch.meta["feed_id"].to_numpy().astype(np.int64)
        group = user_folds(batch.meta)
        oof = np.empty(len(feeds), np.float32)
        for fold in range(3):
            test = group == fold
            _, oof[test] = predictions(batch, ~test, 474 + fold)
            print(f"Completed fold {fold + 1}", flush=True)
        times = batch.meta.select("feed_id", "timestamp").unique()["timestamp"].to_numpy()
        later = batch.meta["timestamp"].to_numpy() >= np.median(times)
        current, forecast = predictions(batch, ~later, 478)
        result = {
            "oof": metrics(batch.meta, ref_scores(batch.meta, args.run / "v6_dev.parquet"), oof),
            "forward": metrics(batch.meta.filter(later), current, forecast),
            "epochs": EPOCHS, "temperature": TEMPERATURE, "objective": "smooth NDCG with all candidates",
        }
    write_json(args.run / "ndcg_trial.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    args = cli.parse_args()
    torch.set_num_threads(4)
    evaluate(args)


if __name__ == "__main__":
    main()
