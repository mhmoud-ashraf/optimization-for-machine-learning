"""Lecture 17 regression experiments on a continuous response."""

import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from regression import mse


def data():
    x, y = load_diabetes(return_X_y=True, scaled=False)
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.2, random_state=17)
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.25, random_state=17
    )
    xs = StandardScaler().fit(x_train)
    ys = StandardScaler().fit(y_train[:, None])
    return [(xs.transform(a), ys.transform(b[:, None]).ravel())
            for a, b in [(x_train, y_train), (x_val, y_val), (x_test, y_test)]]


def elastic_path(train, validation, alpha=1e-4):
    x, y = train
    xv, yv = validation
    path = []
    for ratio in np.linspace(0, 1, 101):
        # Ridge uses the sum of squared errors, ElasticNet the mean.
        if ratio == 0:
            model = Ridge(alpha=len(y) * alpha)
        else:
            model = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=10000, tol=1e-8)
        model.fit(x, y)
        path.append((ratio, mse(yv, model.predict(xv)), model))
    return path


def torch_loss(prediction, target, coefficients, penalized):
    error = prediction - target
    if penalized:
        return error.abs().mean() + 1e-4 * coefficients.abs().pow(3).sum()
    return error.square().mean()


def fit_sgd(train, rate, penalized=False, steps=100):
    x, y = map(torch.as_tensor, train)
    design = torch.cat((x, x.new_ones(len(x), 1)), dim=1)
    coefficients = x.new_zeros(design.shape[1], requires_grad=True)
    optimizer = torch.optim.SGD([coefficients], lr=rate)
    history = []
    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = torch_loss(design @ coefficients, y, coefficients, penalized)
        if not torch.isfinite(loss):
            return None, history
        history.append(loss.item())
        if step < steps:
            loss.backward()
            optimizer.step()
    return coefficients.detach().numpy().copy(), history


def rate_sweep(train, penalized):
    return {10.0 ** power: fit_sgd(train, 10.0 ** power, penalized)
            for power in range(-5, 4)}


if __name__ == "__main__":
    train, validation, test = data()
    ratio, _, model = min(elastic_path(train, validation), key=lambda row: row[1])
    baseline = LinearRegression().fit(*train)
    for label, fitted in [("OLS", baseline), (f"Elastic Net (L1 mix {ratio:.2f})", model)]:
        for name, (x, y) in [("train", train), ("test", test)]:
            print(f"{label} {name} MSE {mse(y, fitted.predict(x)):.6f}")
    for penalized in (False, True):
        print("MAE + cubic penalty" if penalized else "MSE")
        for rate, (coef, history) in rate_sweep(train, penalized).items():
            value = "nonfinite" if coef is None else f"{history[-1]:.6g}"
            print(f"Rate {rate:g}    final training loss {value}")
