# Optimization for Machine Learning

Three small Python experiments explore how step size affects convergence, how to check automatic derivatives, and whether a regression model benefits from an extra feature.

These implementations were adapted from my coursework for **IE 2187 — Optimization for Machine Learning**. The course supplied the exercises and mathematical setup. This collection focuses on my implementation work, with revised numerical checks, standalone scripts, and tests. Lecture notebooks, instructor demos, assignment prompts, and starter code are excluded.

[Run the experiments](#run-the-experiments) · [Step-size comparison](#how-far-should-a-gradient-step-go) · [Gradient check](#can-we-trust-the-gradient) · [Regression experiment](#does-horsepower-improve-fuel-economy-predictions)

## How far should a gradient step go?

[descent.py](descent.py) compares nine fixed step sizes with Armijo backtracking on a five-dimensional quadratic. Every trial starts from the same all-ones vector and runs for 20 gradient updates.

![Loss over 20 updates. A fixed step of 0.10 diverges while Armijo reaches the lowest final loss.](convergence.svg)

| Strategy | Loss after 20 updates |
| --- | ---: |
| Fixed step 0.10 | 8,400,452.4 |
| Fixed step 0.08 | 0.428198 |
| Fixed step 0.07, best of nine | 0.002401 |
| Armijo backtracking | 0.000936 |

Why does a change of 0.02 matter so much? The steepest coordinate contributes $12x^2$ to the loss. A gradient step multiplies that coordinate by $1-24\eta$. For this coordinate to shrink, the multiplier’s magnitude must be below 1, which requires $0<\eta<1/12\approx0.0833$. At 0.10 the multiplier is −1.4, so the coordinate grows in magnitude. At 0.08 it is −0.92, so the coordinate shrinks slowly.

Armijo starts each search at twice the previously accepted step and halves it until the decrease is sufficient. It reached the lowest loss after 20 gradient updates. That comparison holds the number of updates fixed, not the number of objective evaluations: backtracking can evaluate the objective several times per update. Each trial uses a fresh gradient so results are independent of trial order.

## Two checks on model behavior

### Can we trust the gradient?

[gradients.py](gradients.py) differentiates the sum of the entries of a three-matrix product. It compares PyTorch’s gradient for the first matrix with centered finite differences. Perturbing one entry at a time checks every partial derivative individually. The largest absolute discrepancy in the seeded example was **2.74 × 10⁻¹⁰**.

### Does horsepower improve fuel economy predictions?

[regression.py](regression.py) fits two linear models on the same 235 training rows and evaluates both on 157 held-out rows from the [seaborn MPG dataset](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv). Both models exclude the vehicle name and origin. The script also includes a learning-curve function that refits on growing training subsets while keeping the test set fixed.

| Predictors | Test MSE | Test MAE (mpg) |
| --- | ---: | ---: |
| All six numeric predictors | 13.0554 | 2.8750 |
| Without horsepower | 13.0491 | 2.8743 |

Removing horsepower changed mean absolute error by less than 0.001 mpg on this split. A single split offers limited evidence about the feature’s usefulness on other samples.

## Run the experiments

Tested with Python 3.13 on macOS. From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python descent.py
python gradients.py
python regression.py
python plot.py
```

The regression example downloads the public CSV. For offline use, pass a local copy with `python regression.py --csv mpg.csv`. The tests use synthetic data and run offline. [plot.py](plot.py) regenerates the convergence figure.
