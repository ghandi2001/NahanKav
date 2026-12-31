import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):
    def __init__(self, d=2):
        super().__init__()
        if d not in (2, 3):
            raise ValueError("Expected two or three latent dimensions")
        self.d = d
        self.encoder = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.mu = nn.Linear(128, d)
        self.logvar = nn.Linear(128, d)
        self.decoder = nn.Sequential(
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Unflatten(1, (1, 28, 28)),
        )

    def encode(self, x):
        if x.shape[1:] != (1, 28, 28):
            raise ValueError("Expected [B,1,28,28]")
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.decoder(z)

    @staticmethod
    def sample(mu, logvar, generator=None):
        noise = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        return mu + torch.exp(logvar * 0.5) * noise

    def forward(self, x, generator=None):
        mu, logvar = self.encode(x)
        return self.decode(self.sample(mu, logvar, generator)), mu, logvar


def losses(logits, x, mu, logvar):
    """Per-image soft BCE, KL per coordinate, and mean total loss."""
    if mu.ndim != 2 or mu.shape != logvar.shape or len(x) != len(mu):
        raise ValueError("Mismatched posterior tensors")
    rec = (
        F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        .flatten(1)
        .sum(1)
    )
    kl = 0.5 * (mu.square() + torch.expm1(logvar) - logvar)
    total = (rec + kl.sum(1)).mean()
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite VAE loss")
    return rec, kl, total
