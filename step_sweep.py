"""Lecture 11 experiment using the shared gradient descent implementation."""

import torch

from descent import gradient_descent


def quadratic(x):
    return x @ (x.new_tensor([1, 7]) * x)


def sweep(steps=100):
    start = torch.ones(2, dtype=torch.float64)
    grid = (0.001, 0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 2.0)
    return {rate: gradient_descent(quadratic, start, rate, steps)[1][-1]
            for rate in grid}


if __name__ == "__main__":
    for rate, value in sweep().items():
        print(f"Step {rate:8g}    final loss {value:.6g}")
