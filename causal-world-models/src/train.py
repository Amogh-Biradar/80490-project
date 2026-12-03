"""Seeded Adam training with validation-only early stopping and selection."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.nn.functional import mse_loss

from .dataset import transitions
from .models import LEARNED, WorldModel


def tensor_data(data, device):
    return tuple(torch.as_tensor(values, dtype=torch.float32, device=device)
                 for values in transitions(data))


def train_candidate(kind, seed, lr, train, val, cfg, device):
    start = perf_counter()
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = WorldModel(kind, cfg["dt"], cfg["gravity"]).to(device)
    model.fit_normalization(*train)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best = float("inf")
    patience_reference = float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        indices = torch.randperm(len(train[0]), generator=shuffle).to(device)
        total = torch.zeros((), device=device)
        for idx in indices.split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(train[0][idx]), train[1][idx]) / model.target_std.square()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        model.eval()
        with torch.inference_mode():
            val_mse = mse_loss(model(val[0]), val[1])
        val_scaled = (val_mse / model.target_std.square()).item()
        history.append({"model": kind, "seed": seed, "learning_rate": lr, "epoch": epoch,
                        "train_mse": (total * model.target_std.square() / len(indices)).item(),
                        "val_mse": val_mse.item()})
        if val_scaled < best:
            best = val_scaled
            best_epoch = epoch
            weights = deepcopy(model.state_dict())
        if val_scaled < patience_reference - cfg["min_delta"]:
            patience_reference, improved_at = val_scaled, epoch
        if epoch - improved_at >= cfg["patience"]:
            break
    metadata = {"model": kind, "seed": seed, "learning_rate": lr, "best_epoch": best_epoch,
                "epochs_run": epoch, "best_val_mse": history[best_epoch - 1]["val_mse"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "duration_seconds": perf_counter() - start}
    checkpoint = {**metadata, "dt": cfg["dt"], "gravity": cfg["gravity"],
                  "state_dict": {key: value.cpu() for key, value in weights.items()}}
    return checkpoint, metadata, history


def fit_models(train_data, val_data, cfg, root, device):
    path = Path(root)
    checkpoints = path / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    train, val = (tensor_data(data, device) for data in (train_data, val_data))
    runs, histories, selected = [], [], []
    for kind in LEARNED:
        for seed in cfg["seeds"]:
            best = None
            candidates = []
            for lr in cfg["learning_rates"]:
                checkpoint, meta, history = train_candidate(kind, seed, lr, train, val, cfg, device)
                candidates.append(meta)
                histories.extend(history)
                if best is None or checkpoint["best_val_mse"] < best["best_val_mse"]:
                    best = checkpoint
            for record in candidates:
                record["selected"] = record["learning_rate"] == best["learning_rate"]
            runs.extend(candidates)
            destination = checkpoints / f"{kind}_{seed}.pt"
            torch.save(best, destination)
            selected.append(destination)
            print(f'{kind} seed {seed}: validation MSE {best["best_val_mse"]:.3g} '
                  f'at epoch {best["best_epoch"]} (lr={best["learning_rate"]})', flush=True)
    pd.DataFrame(runs).to_csv(path / "results/logs/training_runs.csv", index=False)
    pd.DataFrame(histories).to_csv(path / "results/logs/loss_history.csv", index=False)
    return selected


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = WorldModel(checkpoint["model"], checkpoint["dt"], checkpoint["gravity"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["seed"]
