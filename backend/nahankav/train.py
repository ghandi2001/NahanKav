"""Explicit, local, single-run training. No training during imports or API requests."""

import json
import platform
import random
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .dataset import DATA, DEFAULT, ROOT, RUNS, datasets, digest, loader, save_json
from .model import VAE, losses


def epoch(model, batches, seed, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Common validation noise across epochs, independent of training.
    rng = None if training else torch.Generator().manual_seed(seed + 1)
    sums = torch.zeros(1 + model.d, dtype=torch.float64)
    count = 0
    with torch.set_grad_enabled(training):
        for x, _, _ in batches:
            out, mu, lv = model(x, rng)
            rec, kl, loss = losses(out, x, mu, lv)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
            sums[0] += rec.detach().double().sum()
            sums[1:] += kl.detach().double().sum(0)
            count += len(x)
    means = sums / count
    return {
        "reconstruction": means[0].item(),
        "kl": means[1:].sum().item(),
        "per_dim": means[1:].tolist(),
        "total": means.sum().item(),
    }


def train(config):
    cfg = json.loads(config.read_text())
    seed = cfg["seed"]
    if cfg["device"] != "cpu":
        raise ValueError("Only CPU is supported for the deterministic baseline")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = datasets()
    manifest = json.loads((DATA / "manifest.json").read_text())
    if len(ds["validation"]) != cfg["validation_size"] or manifest["seed"] != cfg.get(
        "split_seed", 42
    ):
        raise ValueError("Split/config mismatch")
    for x, _, _ in (s.tensors for s in ds.values()):
        if (
            x.dtype != torch.float32
            or x.shape[1:] != (1, 28, 28)
            or not (0 <= x.min() <= x.max() <= 1)
        ):
            raise ValueError("Invalid normalized dataset")
    shuffle = torch.Generator().manual_seed(seed)
    train_batches = loader(ds["train"], cfg["batch_size"], True, shuffle)
    val_batches = loader(ds["validation"], cfg["batch_size"])
    net = VAE(cfg["latent_dim"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    run = RUNS / datetime.now(UTC).strftime("vae-%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    for source in [
        config,
        DATA / "split.npz",
        DATA / "manifest.json",
        ROOT / "backend/requirements.txt",
    ]:
        shutil.copyfile(
            source, run / ("config.json" if source == config else source.name)
        )
    shutil.copytree(
        Path(__file__).parent,
        run / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    metrics = []
    state = {
        "id": run.name,
        "config": cfg,
        "metrics": metrics,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "parameters": sum(p.numel() for p in net.parameters()),
        "status": "running",
        "torch": str(torch.__version__),
    }
    save_json(run / "run.json", state)
    best = float("inf")
    for step in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        tr = epoch(net, train_batches, seed, opt)
        val = epoch(net, val_batches, seed)
        metrics.append(
            {
                "epoch": step,
                "train": tr,
                "validation": val,
                "seconds": time.monotonic() - start,
            }
        )
        if val["total"] < best:
            best = val["total"]
            state["best_epoch"] = step
            torch.save(net.state_dict(), run / "best.tmp")
            (run / "best.tmp").replace(run / "best.pt")
            state["checkpoint"] = digest(run / "best.pt")
        torch.save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": step,
                "best": best,
                "torch_rng": torch.get_rng_state(),
                "shuffle_rng": shuffle.get_state(),
                "config": cfg,
            },
            run / "last.tmp",
        )
        (run / "last.tmp").replace(run / "last.pt")
        if step == cfg["epochs"]:
            state["status"] = "completed"
        save_json(run / "run.json", state)
        print(run.name, step, tr["total"], val["total"], flush=True)
    return run


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--train", action="store_true", required=True)
    train(parser.parse_args().config)
