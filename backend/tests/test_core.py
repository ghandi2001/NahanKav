import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

from backend.nahankav.dataset import loader, split
from backend.nahankav.model import VAE, losses


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("b", [1, 17, 128])
def test_objective(d, b):
    vae = VAE(d)
    x = torch.rand(b, 1, 28, 28)
    logits, mu, lv = vae(x)
    assert logits.shape == x.shape and mu.shape == lv.shape == (b, d)
    rec, kl, loss = losses(logits, x, mu, lv)
    assert rec.shape == (b,) and loss.ndim == 0
    ref = kl_divergence(
        Normal(mu, (lv / 2).exp()), Normal(torch.zeros_like(mu), torch.ones_like(mu))
    )
    torch.testing.assert_close(kl, ref)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in vae.parameters())
    assert sum(p.numel() for p in vae.parameters()) == 468496 + 386 * d


def test_zero():
    x = torch.zeros(2, 1, 28, 28)
    z = torch.zeros(2, 2)
    _rec, kl, total = losses(x, x, z, z)
    assert kl.sum() == 0 and total.item() == pytest.approx(784 * np.log(2))
    with pytest.raises(FloatingPointError):
        losses(x, x, z, z + 1000)


def test_split():
    y = np.repeat(np.arange(10), 30)
    a, b = split(y, 60, 42)
    assert not set(a) & set(b) and len(a) + len(b) == 300
    assert np.array_equal(b, split(y, 60, 42)[1])
    assert np.all(np.bincount(y[b]) == 6)
    assert [len(batch) for batch in loader(a, 128)] == [128, 112]


def test_moments():
    from backend.nahankav.analysis import moments

    x = np.array([[1.0, 2], [3, 4], [5, 6]])
    s = moments(x, np.ones_like(x))
    np.testing.assert_allclose(s["center"], [3, 4])
    np.testing.assert_allclose(s["cov"], np.full((2, 2), 4))
    np.testing.assert_allclose(s["aggregate"], np.full((2, 2), 8 / 3) + np.eye(2))
    with pytest.raises(ValueError):
        moments(x[:1], np.ones_like(x[:1]))


def test_seeded_sampling_and_loss_scaling():
    mu = torch.tensor([[0.5, -1.0]])
    lv = torch.zeros_like(mu)
    a = VAE.sample(mu, lv, torch.Generator().manual_seed(7))
    b = VAE.sample(mu, lv, torch.Generator().manual_seed(7))
    torch.testing.assert_close(a, b)
    x = torch.rand(1, 1, 28, 28)
    ref = losses(x, x, mu, lv)
    torch.testing.assert_close(ref[1], mu.square() / 2)
    torch.testing.assert_close(
        ref[2],
        losses(
            x.expand(5, -1, -1, -1),
            x.expand(5, -1, -1, -1),
            mu.expand(5, -1),
            lv.expand(5, -1),
        )[2],
    )


def test_describe():
    from backend.nahankav.analysis import describe

    y = np.repeat(np.arange(10), 20)
    mu = np.random.default_rng(42).standard_normal((len(y), 2)) + y[:, None]
    stats = describe(mu, y, mu, np.ones_like(mu), y)
    for name in ["euclidean", "mahalanobis"]:
        D = np.array(stats[name])
        np.testing.assert_allclose(D, D.T)
        np.testing.assert_allclose(np.diag(D), 0)
        assert np.isfinite(D).all()
