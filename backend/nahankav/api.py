"""Loopback-only read API. No route downloads data or trains a model."""

import io
import json
from functools import lru_cache
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision.datasets import MNIST

from .analysis import load_model
from .dataset import DATA, ROOT, RUNS, digest, verify_files

app = FastAPI(title="نهان‌کاو")
torch.set_num_threads(2)


def available():
    return sorted(
        [p.parent.name for p in RUNS.glob("vae-*/analysis.json")], reverse=True
    )


@app.get("/api/runs")
def runs():
    return available()


@app.get("/api/models")
def model_catalog():
    return {
        name: json.loads((RUNS / name / "run.json").read_text())["config"]["latent_dim"]
        for name in available()
    }


@app.get("/api/comparison/{name}")
def comparison(
    name: Literal["comparison.json", "comparison.html", "paired.csv", "distances.csv"],
):
    folder = RUNS / "comparison"
    if not (folder / name).is_file() or not (folder / "comparison.json").is_file():
        raise HTTPException(404, "هنوز مقایسه‌ای ثبت نشده است")
    info = json.loads((folder / "comparison.json").read_text())
    for m in info["models"]:
        if m["run"] not in available():
            raise HTTPException(409, "آزمایش مقایسه‌شده در دسترس نیست")
        path = RUNS / m["run"]
        if (
            digest(path / "best.pt") != m["checkpoint"]
            or digest(path / "codes.npz") != m["codes"]
            or digest(path / "split.npz") != info["split_sha256"]
        ):
            raise HTTPException(409, "نتیجهٔ مقایسه با داده‌های فعلی یکسان نیست")
    return FileResponse(folder / name)


@lru_cache(maxsize=2)
def bundle(run):
    if run not in available():
        raise HTTPException(404, "آزمایش پیدا نشد")
    path = RUNS / run
    meta = json.loads((path / "run.json").read_text())
    stats = json.loads((path / "analysis.json").read_text())
    if (
        stats["checkpoint"] != meta["checkpoint"]
        or digest(path / "codes.npz") != stats["codes_sha256"]
    ):
        raise HTTPException(409, "داده‌های تحلیل با مدل سازگار نیستند")
    verify_files()
    net = load_model(path, meta)
    with np.load(path / "codes.npz") as f:
        codes = dict(f)
    raw = MNIST(DATA, train=True, download=False)
    return (
        {
            **meta,
            "analysis": stats,
            "has_report": (path / "research.html").is_file(),
            "dataset": json.loads((path / "manifest.json").read_text()),
        },
        codes,
        net,
        raw.data,
    )


@app.get("/api/{run}/report")
def report(run: str):
    return bundle(run)[0]


@app.get("/api/{run}/artifacts/{name}")
def artifact(
    run: str,
    name: Literal["research.html", "metrics.csv", "distances.csv", "paths.json"],
):
    if run not in available() or not (RUNS / run / name).is_file():
        raise HTTPException(404)
    return FileResponse(RUNS / run / name)


@app.get("/api/{run}/points")
def points(run: str):
    c = bundle(run)[1]
    return {
        k: (v.round(6) if v.dtype.kind == "f" else v).tolist()
        for k, v in c.items()
        if k != "logvar"
    }


def png(t):
    buf = io.BytesIO()
    Image.fromarray(t.numpy()).save(buf, format="PNG")
    return Response(
        buf.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


def pixels(x):
    return (torch.sigmoid(x) * 255).round().byte()


@app.get("/api/{run}/image/{i}")
def image(run: str, i: int, kind: Literal["original", "mean", "sampled"] = "original"):
    _, c, net, raw = bundle(run)
    if i < 0 or i >= len(c["ids"]):
        raise HTTPException(404)
    if kind == "original":
        return png(raw[c["ids"][i]])
    with torch.inference_mode():
        z = c["mu" if kind == "mean" else "sampled"][i]
        return png(pixels(net.decode(torch.tensor(z[None], dtype=torch.float32)))[0, 0])


@app.get("/api/{run}/decode")
def decode(
    run: str,
    x: float = Query(ge=-10, le=10),
    y: float = Query(ge=-10, le=10),
    z: float = Query(0, ge=-10, le=10),
):
    net = bundle(run)[2]
    with torch.inference_mode():
        return png(
            pixels(net.decode(torch.tensor([[x, y, z][: net.d]], dtype=torch.float32)))[
                0, 0
            ]
        )


@app.get("/api/{run}/path")
def path(run: str, a: int, b: int, n: int = Query(11, ge=2, le=51)):
    _, c, net, _ = bundle(run)
    if not (0 <= a < len(c["ids"]) and 0 <= b < len(c["ids"])):
        raise HTTPException(404)
    with torch.inference_mode():
        endpoints = torch.tensor(c["mu"][[a, b]], dtype=torch.float32)
        codes = torch.lerp(*endpoints, torch.linspace(0, 1, n)[:, None])
        imgs = net.decode(codes).sigmoid().flatten(1)
        return {"codes": codes.tolist(), "steps": imgs.diff(dim=0).norm(dim=1).tolist()}


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="site")
