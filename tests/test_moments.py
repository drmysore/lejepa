"""Unit tests for lejepa.univariate.Moments and scipy-free package import."""

import importlib
import sys

import pytest
import torch

from lejepa.univariate import Moments


class TestMoments:
    """Regression tests for Moments without requiring undeclared scipy."""

    def test_import_without_scipy(self, monkeypatch):
        """Importing lejepa and Moments must not require scipy."""
        monkeypatch.setitem(sys.modules, "scipy", None)
        monkeypatch.setitem(sys.modules, "scipy.stats", None)
        import lejepa.univariate.moments as moments_mod

        reloaded = importlib.reload(moments_mod)
        m = reloaded.Moments(k_max=6)
        assert torch.allclose(m.moments, torch.tensor([[1.0], [3.0], [15.0]]))

    @pytest.mark.parametrize(
        "k_max, expected",
        [
            (1, []),
            (2, [1.0]),
            (3, [1.0]),
            (4, [1.0, 3.0]),
            (6, [1.0, 3.0, 15.0]),
            (8, [1.0, 3.0, 15.0, 105.0]),
            (10, [1.0, 3.0, 15.0, 105.0, 945.0]),
        ],
    )
    def test_even_gaussian_moments_exact(self, k_max, expected):
        """Precomputed even standard-normal moments match (2m - 1)!!."""
        test = Moments(k_max=k_max)
        expected_tensor = torch.tensor(expected, dtype=torch.float32).unsqueeze(1)
        assert test.moments.shape == (len(expected), 1)
        assert torch.equal(test.moments, expected_tensor)

    def test_forward_normal_vs_shifted_and_scaled(self):
        """Standard normal samples yield smaller statistics than shifted/scaled samples."""
        torch.manual_seed(42)
        test = Moments(k_max=4)
        normal = torch.randn(2000, 4)
        shifted = normal + 2.0
        scaled = normal * 2.5

        stat_normal = test(normal)
        stat_shifted = test(shifted)
        stat_scaled = test(scaled)

        assert stat_normal.shape == (4,)
        assert torch.isfinite(stat_normal).all()
        assert (stat_normal >= 0).all()
        assert (stat_shifted > stat_normal).all()
        assert (stat_scaled > stat_normal).all()

    def test_forward_k_max_one(self):
        """k_max=1 evaluates only the first-moment deviation without error."""
        torch.manual_seed(0)
        x = torch.randn(50, 3) + 1.5
        stat = Moments(k_max=1)(x)
        assert stat.shape == (3,)
        assert torch.allclose(stat, x.mean(0).abs())

    def test_backward_produces_finite_gradients(self):
        """Moments supports autograd backpropagation on CPU."""
        torch.manual_seed(7)
        x = torch.randn(64, 4, requires_grad=True)
        loss = Moments(k_max=4)(x).mean()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0
