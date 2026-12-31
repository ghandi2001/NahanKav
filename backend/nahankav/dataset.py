"""Only the explicit prepare command is allowed to fetch MNIST."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "experiments"
DEFAULT = ROOT / "configs/baseline.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def split(labels, size, seed):
    return train_test_split(
        np.arange(len(labels)), test_size=size, random_state=seed, stratify=labels
    )


def validate(images, labels, n):
    if images.shape != (n, 28, 28) or images.dtype != torch.uint8:
        raise ValueError("Unexpected image tensor")
    if (
        labels.shape != (n,)
        or labels.dtype != torch.long
        or torch.unique(labels).tolist() != list(range(10))
    ):
        raise ValueError("Invalid labels")


def prepare(download=False):
    cfg = json.loads(DEFAULT.read_text())
    stats = {}
    raw = DATA / "MNIST/raw"
    for train, n in [(True, 60000), (False, 10000)]:
        ds = MNIST(DATA, train=train, download=download)
        validate(ds.data, ds.targets, n)
        if train:
            tr, va = split(ds.targets.numpy(), cfg["validation_size"], cfg["seed"])
            if not np.array_equal(np.sort(np.concatenate((tr, va))), np.arange(n)):
                raise ValueError("Invalid partition")
            for name, ids in [("train", tr), ("validation", va)]:
                counts = torch.bincount(ds.targets[ids]).tolist()
                hist = np.bincount(ds.data[ids].numpy().ravel(), minlength=256)
                mean = np.average(np.arange(256) / 255, weights=hist)
                stats[name] = {
                    "count": len(ids),
                    "counts": counts,
                    "histogram": hist.tolist(),
                    "mean": mean,
                    "std": np.sqrt(
                        np.average((np.arange(256) / 255 - mean) ** 2, weights=hist)
                    ),
                }
        else:
            stats["test"] = {"count": len(ds)}
    files = {}
    for name, md5 in MNIST.resources:
        archive = raw / name
        if archive.exists():
            if hashlib.md5(archive.read_bytes()).hexdigest() != md5:
                raise ValueError(f"Invalid archive: {name}")
            import gzip

            if (
                gzip.decompress(archive.read_bytes())
                != archive.with_suffix("").read_bytes()
            ):
                raise ValueError(f"Raw data mismatch: {name}")
        files[name[:-3]] = digest(archive.with_suffix(""))
    np.savez(DATA / "split.npz", train=tr, validation=va)
    stats.update(files=files, split_sha256=digest(DATA / "split.npz"), seed=cfg["seed"])
    save_json(DATA / "manifest.json", stats)
    print("Prepared", len(tr), len(va), stats["test"]["count"], stats["split_sha256"])


def verify_files():
    manifest = json.loads((DATA / "manifest.json").read_text())
    if digest(DATA / "split.npz") != manifest["split_sha256"] or any(
        digest(DATA / "MNIST/raw" / name) != sha
        for name, sha in manifest["files"].items()
    ):
        raise ValueError("Dataset changed since preparation")


def test_loader(batch_size=128):
    """Official evaluation split. Source IDs refer to the official test archive."""
    verify_files()
    ds = MNIST(DATA, train=False, download=False)
    validate(ds.data, ds.targets, 10000)
    return loader(
        TensorDataset(
            ds.data[:, None].float().div_(255), ds.targets, torch.arange(len(ds))
        ),
        batch_size,
    )


def datasets():
    verify_files()
    ds = MNIST(DATA, train=True, download=False)
    with np.load(DATA / "split.npz") as ids:
        return {
            name: TensorDataset(
                ds.data[idx, None].float().div_(255),
                ds.targets[idx],
                torch.from_numpy(idx),
            )
            for name, idx in ids.items()
        }


def loader(ds, batch_size, shuffle=False, generator=None):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
        generator=generator,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    prepare(parser.parse_args().download)
