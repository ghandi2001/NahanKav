import numpy as np
import pytest

from backend.nahankav.compare import paired_summary, validate_match, verify_codes


def test_controls():
    base = {
        "config": {"epochs": 1, "latent_dim": 2, "seed": 42},
        "torch": "1",
        "python": "3",
        "platform": "cpu",
        "status": "completed",
        "metrics": [{}],
    }
    other = {**base, "config": {**base["config"], "latent_dim": 3}}
    validate_match(base, other)
    for k, v in [("seed", 43), ("latent_dim", 2), ("batch_size", 32)]:
        with pytest.raises(ValueError):
            validate_match(base, {**other, "config": {**other["config"], k: v}})


def test_reject_misaligned_samples():
    ids = np.array([12, 3, 7])
    y = np.array([2, 4, 0])
    c = {"labels": y, "ids": ids, "mu": np.zeros((3, 3))}
    verify_codes(c, ids, y, 3)
    with pytest.raises(ValueError):
        verify_codes(c, ids[::-1], y, 3)
    with pytest.raises(ValueError):
        verify_codes(c, ids, y[::-1], 3)


def test_paired_difference():
    a = np.array([4.0, 5.0, 8.0])
    result = paired_summary(a, a - 1)
    assert result["wins"] == 3 and result["bootstrap95"] == [-1.0, -1.0]
    result = paired_summary(a, np.array([4.0, 6.0, 7.0]))
    assert result["wins"] == result["ties"] == 1 and result["mse_delta"] == 0
