"""Reproduce the two selected checkpoints and compare matched validation examples."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .analysis import load_model
from .comparison_report import render, standalone
from .dataset import RUNS, datasets, digest, loader, save_json
from .report import csv_file, grid
from .train import epoch

OUTPUT = RUNS / "comparison"
SEED = 45
BOOTSTRAPS = 2000
DRAWS = 16


def validate_match(a, b):
    if (
        a["config"]["latent_dim"] != 2
        or b["config"] != {**a["config"], "latent_dim": 3}
        or any(a[k] != b[k] for k in ("torch", "python", "platform"))
        or any(
            r["status"] != "completed" or len(r["metrics"]) != r["config"]["epochs"]
            for r in (a, b)
        )
    ):
        raise ValueError("Expected matched, completed 2D and 3D runs")


def paired_summary(a, b, seed=SEED):
    """Image-level uncertainty conditional on this pair of selected models."""
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError("Expected paired image scores")
    diff = b - a
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(diff, len(diff)).mean() for _ in range(BOOTSTRAPS)])
    return {
        "mse_delta": float(diff.mean()),
        "bootstrap95": np.quantile(means, [0.025, 0.975]).tolist(),
        "wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def verify_codes(c, ids, y, d):
    if not np.array_equal(c["ids"], ids) or not np.array_equal(c["labels"], y):
        raise ValueError("Validation identities or order changed")
    if (
        len(set(ids)) != len(ids)
        or c["mu"].shape != (len(ids), d)
        or not np.isfinite(c["mu"]).all()
    ):
        raise ValueError("Invalid posterior means")


@torch.inference_mode()
def measure(folder, meta, val):
    cfg = meta["config"]
    d = cfg["latent_dim"]
    stats = json.loads((folder / "analysis.json").read_text())
    if (
        stats["run"] != folder.name
        or stats["checkpoint"] != meta["checkpoint"]
        or digest(folder / "codes.npz") != stats["codes_sha256"]
        or stats["split"] != "validation"
        or stats["representation"] != "posterior means"
        or stats["neighbors"] != 10
    ):
        raise ValueError("Unmatched analysis")
    model = load_model(folder, meta)
    replay = epoch(model, loader(val, cfg["batch_size"]), cfg["seed"])
    selected = min(meta["metrics"], key=lambda r: r["validation"]["total"])
    if selected["epoch"] != meta["best_epoch"]:
        raise ValueError("Best checkpoint index is inconsistent")
    for k, v in replay.items():
        for expected in [stats["metrics"], selected["validation"]]:
            np.testing.assert_allclose(v, expected[k], rtol=1e-6)
    x, y, ids = val.tensors
    with np.load(folder / "codes.npz") as codes:
        verify_codes(codes, ids.numpy(), y.numpy(), d)
        mu = torch.tensor(codes["mu"], dtype=x.dtype)
        lv = torch.tensor(codes["logvar"], dtype=x.dtype)

    def mse(img):
        return (img - x).double().square().mean((1, 2, 3)).numpy()

    recon = model.decode(mu).sigmoid()
    err = mse(recon)
    np.testing.assert_allclose(err.mean(), stats["reconstruction_mse"], rtol=1e-6)
    # Shuffle one coordinate at a time, keeping other coordinates fixed.
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    ablation = []
    for j in range(d):
        changed = mu.clone()
        changed[:, j] = mu[perm, j]
        ablation.append(float(mse(model.decode(changed).sigmoid()).mean() - err.mean()))
    # Check stochastic reconstruction using fresh draws with common first two noise coordinates.
    generator = torch.Generator().manual_seed(SEED + 1)
    draws = []
    for _ in range(DRAWS):
        eps = torch.randn((len(x), 3), generator=generator)[:, :d]
        logits = model.decode(mu + (lv * 0.5).exp() * eps)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, x, reduction="none"
        )
        draws.append(bce.double().sum().item() / len(x))
    groups = []
    for k, c in enumerate(stats["classes"]):
        mask = y.numpy() == k
        groups.append(
            {
                "mse": float(err[mask].mean()),
                "count": int(mask.sum()),
                "coverage": c["coverage"],
                "mix": c["overlap"],
                "silhouette": c["silhouette"],
                "spread_per_axis": float(np.trace(c["cov"]) / d),
            }
        )
    summary = {
        "run": folder.name,
        "checkpoint": meta["checkpoint"],
        "codes": stats["codes_sha256"],
        "d": d,
        "parameters": meta["parameters"],
        "best_epoch": meta["best_epoch"],
        **replay,
        "mc_total": float(np.mean(draws) + replay["kl"]),
        "mc_sd": float(np.std(draws, ddof=1)),
        "mse": float(err.mean()),
        "axis_delta": ablation,
        "variance": mu.double().var(0).tolist(),
        "silhouette": stats["silhouette"],
        "mix": stats["overlap"],
        "coverage": sum(c["count"] * c["coverage"] for c in groups) / len(x),
        "classes": groups,
        "explained": stats.get("explained", []),
        "curve": [r["validation"] for r in meta["metrics"]],
    }
    return summary, err, recon, stats


def compare(two, three):
    folders = [two, three]
    meta = [json.loads((p / "run.json").read_text()) for p in folders]
    validate_match(*meta)
    for name in ["split.npz", "manifest.json", "requirements.txt", "source/model.py"]:
        if digest(two / name) != digest(three / name):
            raise ValueError(f"Mismatch in {name}")
    cfg = meta[0]["config"]
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    val = datasets()["validation"]
    x, labels, index = val.tensors
    ids = index.numpy()
    y = labels.numpy()
    left, a, ra, sa = measure(two, meta[0], val)
    right, b, rb, sb = measure(three, meta[1], val)
    pairs = []
    for i, j in combinations(range(10), 2):
        pairs.append(
            [
                i,
                j,
                sa["euclidean"][i][j],
                sb["euclidean"][i][j],
                sa["mahalanobis"][i][j],
                sb["mahalanobis"][i][j],
            ]
        )
    distances = np.array(pairs)
    ranks = [
        float(spearmanr(distances[:, k], distances[:, k + 1]).statistic) for k in (2, 4)
    ]
    paths = []
    for p, q in zip(
        *(json.loads((folder / "paths.json").read_text()) for folder in folders),
        strict=True,
    ):
        if any(p[k] != q[k] for k in ["pair", "source_ids", "target_ids"]):
            raise ValueError("Interpolation endpoints differ")
        paths.append(
            {
                "digits": p["pair"],
                "n": len(p["source_ids"]),
                "length": [
                    float(np.array(s["pixel_steps"]).sum(1).mean()) for s in (p, q)
                ],
            }
        )
    first = [int(np.flatnonzero(y == k)[0]) for k in range(10)]
    result = dict(
        models=[left, right],
        n=len(val),
        indices=first,
        source_ids=ids[first].tolist(),
        common={k: v for k, v in cfg.items() if k != "latent_dim"},
        split_sha256=digest(two / "split.npz"),
        bootstrap_reps=BOOTSTRAPS,
        bootstrap_seed=SEED,
        permutation_seed=SEED,
        draws=DRAWS,
        mc_seed=SEED + 1,
        ranks=ranks,
        distances=pairs,
        paths=paths,
        **paired_summary(a, b),
    )
    OUTPUT.mkdir(exist_ok=True)
    csv_file(
        OUTPUT / "paired.csv",
        ["mnist_index", "digit", "mse_2d", "mse_3d", "delta_3d_minus_2d"],
        zip(ids, y, a, b, b - a, strict=True),
    )
    csv_file(
        OUTPUT / "distances.csv",
        [
            "first",
            "second",
            "euclidean_2d",
            "euclidean_3d",
            "mahalanobis_2d",
            "mahalanobis_3d",
        ],
        pairs,
    )
    save_json(OUTPUT / "comparison.json", result)
    fragment = render(result, grid(torch.cat([x[first], ra[first], rb[first]]), 10))
    (OUTPUT / "comparison.html").write_text(standalone(fragment))
    for folder in folders:
        # Keep the run-specific scientific results and append the current paired study.
        single = folder / "research.html"
        html = (
            single.read_text().split("<!-- comparison -->")[0].removesuffix("</html>")
        )
        single.write_text(html + "<!-- comparison -->" + fragment + "</html>")
    print(
        "Matched validation images:",
        result["n"],
        "MSE interval",
        result["bootstrap95"],
        "wins",
        result["wins"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
