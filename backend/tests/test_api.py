from io import BytesIO

import numpy as np
import pytest
import torch
from httpx import ASGITransport, AsyncClient
from PIL import Image

from backend.nahankav import api
from backend.nahankav.model import VAE


@pytest.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_local_inference(monkeypatch, client):
    net = VAE(2).eval()
    state = {key: v.clone() for key, v in net.state_dict().items()}
    codes = {
        "mu": np.array([[0, 1], [1, 0]]),
        "ids": np.array([0, 1]),
        "sampled": np.ones((2, 2)),
    }
    monkeypatch.setattr(
        api,
        "bundle",
        lambda run: ({}, codes, net, torch.zeros((2, 28, 28), dtype=torch.uint8)),
    )
    for endpoint in [
        "image/0",
        "image/0?kind=sampled",
        "image/1?kind=mean",
        "decode?x=-1&y=0",
    ]:
        r = await client.get("/api/demo/" + endpoint)
        assert r.status_code == 200 and Image.open(BytesIO(r.content)).size == (28, 28)
    assert (await client.get("/api/demo/image/-1")).status_code == 404
    assert (await client.get("/api/demo/decode?x=inf&y=0")).status_code == 422
    assert (await client.get("/api/demo/artifacts/best.pt")).status_code == 422
    r = (await client.get("/api/demo/path?a=0&b=1&n=3")).json()
    assert r["codes"] == [[0, 1], [0.5, 0.5], [1, 0]] and len(r["steps"]) == 2
    for key, v in net.state_dict().items():
        torch.testing.assert_close(v, state[key])


@pytest.mark.anyio
async def test_no_experiments(tmp_path, monkeypatch, client):
    monkeypatch.setattr(api, "RUNS", tmp_path)
    assert (await client.get("/api/runs")).json() == []
    assert (await client.get("/api/missing/report")).status_code == 404
