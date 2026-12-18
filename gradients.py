"""Check PyTorch differentiation one matrix entry at a time."""

import numpy as np
import torch


def pytorch_func(x, y, z):
    return torch.sum(x @ y @ z)


def finite_difference(x, y, z, h=1e-6):
    grad_x = np.empty_like(x, dtype=float)
    for index in np.ndindex(x.shape):
        delta = np.zeros_like(x, dtype=float)
        delta[index] = h
        plus = np.sum((x + delta) @ y @ z)
        minus = np.sum((x - delta) @ y @ z)
        grad_x[index] = (plus - minus) / (2 * h)
    return grad_x


def check_gradient():
    rng = np.random.default_rng(42)
    x, y, z = (torch.tensor(rng.normal(size=shape), requires_grad=True)
               for shape in [(2, 3), (3, 4), (4, 2)])
    pytorch_func(x, y, z).backward()
    numerical = finite_difference(*(a.detach().numpy() for a in (x, y, z)))
    return x.grad.numpy(), numerical


if __name__ == "__main__":
    automatic, numerical = check_gradient()
    np.testing.assert_allclose(automatic, numerical, atol=1e-7, rtol=1e-7)
    print(f"Maximum absolute error: {np.max(np.abs(automatic - numerical)):.3g}")
