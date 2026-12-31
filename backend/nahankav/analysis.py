"""Fit on training codes, describe and inspect validation codes. No test-set tuning."""

import json

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

from .dataset import DATA, RUNS, datasets, digest, loader, save_json
from .model import VAE
from .train import epoch


def load_model(run, meta):
    if (
        digest(run / "best.pt") != meta["checkpoint"]
        or digest(DATA / "split.npz") != digest(run / "split.npz")
        or digest(DATA / "manifest.json") != digest(run / "manifest.json")
    ):
        raise ValueError("Checkpoint or data mismatch")
    model = VAE(meta["config"]["latent_dim"])
    model.load_state_dict(
        torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


def moments(mu, var):
    if (
        len(mu) < 2
        or var.shape != mu.shape
        or not np.isfinite(mu).all()
        or not np.isfinite(var).all()
        or not (var > 0).all()
    ):
        raise ValueError("Need at least two valid posterior distributions")
    center = mu.mean(0)
    a = mu - center
    empirical = a.T @ a / len(mu)
    covariance = empirical * len(mu) / (len(mu) - 1)
    uncertainty = np.diag(var.mean(0))
    return {
        "count": len(mu),
        "center": center.tolist(),
        "cov": covariance.tolist(),
        "variance": covariance.diagonal().tolist(),
        "uncertainty": uncertainty.tolist(),
        "aggregate": (empirical + uncertainty).tolist(),
    }


def describe(train, ytrain, mu, variance, y):
    stats = []
    sil = silhouette_samples(mu, y)
    idx = NearestNeighbors(n_neighbors=10).fit(mu).kneighbors(return_distance=False)
    mix = (y[idx] != y[:, None]).mean(1)
    for k in range(10):
        subset = mu[y == k]
        row = moments(subset, variance[y == k])
        fit = train[ytrain == k]
        delta = subset - fit.mean(0)
        cov = np.cov(fit.T)
        # Chi-square contour of a fitted Gaussian, evaluated on validation images.
        r2 = (delta * np.linalg.solve(cov, delta.T).T).sum(1)
        row.update(
            coverage=float((r2 <= chi2.ppf(0.95, mu.shape[1])).mean()),
            silhouette=float(sil[y == k].mean()),
            overlap=float(mix[y == k].mean()),
        )
        stats.append(row)
    centers = np.array([s["center"] for s in stats])
    pooled = sum(np.array(s["cov"]) * (s["count"] - 1) for s in stats) / (len(mu) - 10)
    if np.linalg.cond(pooled) > 1e10:
        raise ValueError("Ill-conditioned pooled covariance")
    whitened = np.linalg.solve(np.linalg.cholesky(pooled), centers.T).T
    return {
        "classes": stats,
        "euclidean": cdist(centers, centers).tolist(),
        "mahalanobis": cdist(whitened, whitened).tolist(),
        "silhouette": float(sil.mean()),
        "overlap": float(mix.mean()),
    }


@torch.inference_mode()
def analyze(run):
    meta = json.loads((run / "run.json").read_text())
    if meta["status"] != "completed":
        raise ValueError("Choose a completed training run")
    cfg = meta["config"]
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    net = load_model(run, meta)
    data = datasets()
    validation = data["validation"]
    measured = epoch(net, loader(validation, cfg["batch_size"]), cfg["seed"])
    expected = meta["metrics"][meta["best_epoch"] - 1]["validation"]
    for key in expected:
        np.testing.assert_allclose(measured[key], expected[key], rtol=1e-6)

    def codes(part):
        return (
            torch.cat(
                [torch.cat(net.encode(x), dim=1) for x, _, _ in loader(part, 512)]
            )
            .double()
            .chunk(2, 1)
        )

    train_mu, _ = codes(data["train"])
    mu, lv = codes(validation)
    x, y, ids = validation.tensors
    if len(ids) != len(torch.unique(ids)) or set(ids.tolist()) & set(
        data["train"].tensors[2].tolist()
    ):
        raise ValueError("Invalid source indices")
    seed = cfg["seed"] + 2
    sampled = net.sample(mu, lv, torch.Generator().manual_seed(seed))
    var = lv.exp()
    result = describe(
        train_mu.numpy(),
        data["train"].tensors[1].numpy(),
        mu.numpy(),
        var.numpy(),
        y.numpy(),
    )
    recon = torch.sigmoid(net.decode(mu.float()))
    shuffled = recon[
        torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    ]
    result.update(
        run=run.name,
        checkpoint=meta["checkpoint"],
        split="validation",
        fit_split="train",
        sampling_seed=seed,
        representation="posterior means",
        metrics=measured,
        neighbors=10,
        reconstruction_mse=float((recon - x).square().mean()),
        shuffled_mse=float((shuffled - x).square().mean()),
    )
    arrays = {
        "mu": mu.numpy(),
        "variance": var.numpy(),
        "logvar": lv.numpy(),
        "sampled": sampled.numpy(),
        "labels": y.numpy(),
        "ids": ids.numpy(),
    }
    if net.d == 3:
        pca = PCA(n_components=2).fit(train_mu.numpy())
        arrays["pca"] = pca.transform(mu.numpy())
        result["explained"] = pca.explained_variance_ratio_.tolist()
    np.savez_compressed(run / "codes.npz", **arrays)
    result["codes_sha256"] = digest(run / "codes.npz")
    save_json(run / "analysis.json", result)
    print(meta["id"], measured, result["silhouette"], result["overlap"])


if __name__ == "__main__":
    analyze(max(RUNS.glob("vae-*")))
