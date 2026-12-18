# Optimization for Machine Learning

Python and PyTorch experiments on gradient descent, automatic differentiation, regularized regression, and multiclass classification.

These implementations were adapted from my coursework for **IE 2187 — Optimization for Machine Learning**. The course supplied the exercises and mathematical setup. This collection focuses on my implementation work, with revised numerical checks, standalone scripts, and tests. Lecture notebooks, instructor demos, assignment prompts, and starter code are excluded.

[Run the experiments](#run-the-experiments) · [Step-size comparison](#how-far-should-a-gradient-step-go) · [Gradient check](#can-we-trust-the-gradient) · [Regression](#does-horsepower-improve-fuel-economy-predictions) · [Regularization](#regularized-regression) · [Classification](#multinomial-logistic-regression)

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

### Does the same step work on a different quadratic?

[The two-variable sweep](step_sweep.py) runs 100 updates on $x_1^2+7x_2^2$. Here, the steepest coordinate shrinks for steps below $1/7$. A step of 0.10 reaches a loss of about $4.15 \times 10^{-20}$, even though it diverges in the five-variable example above. The tests check all nine step sizes against the exact recurrence.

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

## Regularized regression

[regularization.py](regularization.py) adapts the regression experiments to the continuous response in scikit-learn’s diabetes dataset. The split uses 264 training, 89 validation, and 89 test observations. Both predictors and response are standardized using training statistics only.

**Elastic Net.** Holding the penalty strength at 0.0001, the script compares 101 mixtures of L1 and L2 penalties. Ridge handles the pure L2 endpoint. Validation selected the pure L1 endpoint. On the held-out test set, ordinary least squares achieved MSE **0.534613** and the selected model achieved **0.535232**. Regularization offered no improvement on this split.

**PyTorch optimization.** The second experiment compares squared error with absolute error plus a cubic penalty on every coefficient, including the intercept. Both use full-batch SGD from zero. The script sweeps nine learning rates from 0.00001 to 1,000 and flags nonfinite runs. The chart shows four stable rates. Compare rates within each panel because the loss functions have different scales.

![Training loss over 100 updates. A learning rate of 0.1 reduces both objectives faster than the other three rates shown.](training.svg)

## Multinomial logistic regression

[multinomial.py](multinomial.py) trains a three-class linear classifier on Iris without an intercept. The training loop infers the weight matrix dimensions, passes raw scores to cross-entropy, and updates the weights using full-batch SGD. The split is stratified and the feature scaling uses only the 105 training examples.

After 10 updates at a learning rate of 0.5, test accuracy was **35 of 45 (77.8%)**. Accuracy stayed flat from update 2 onward while test cross-entropy fell from 0.6346 to 0.5131. The probabilities improved on average even though the number of correct predictions stayed the same.

## Python and NumPy foundations

[array_tools.py](array_tools.py) collects smaller exercises in type conversion, dictionary counting, vector transformations, threshold searches, and adjacent differences. Running the module also saves a logarithmic plot of a rational function to `rational_curve.png`.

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
python array_tools.py
python step_sweep.py
python regularization.py
python multinomial.py
python plot.py
python plot_training.py
```

Only the MPG example downloads the public CSV. For offline use, pass a local copy with `python regression.py --csv mpg.csv`. The tests use synthetic data and run offline. [plot.py](plot.py) regenerates the convergence figure and [plot_training.py](plot_training.py) rebuilds the training curves.
