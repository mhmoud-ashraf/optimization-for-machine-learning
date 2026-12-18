# Optimization for Machine Learning

This repository captures my first hands-on work with PyTorch. The standalone Python experiments cover **how models are trained, how their gradients are checked, and how their predictions are evaluated**, using PyTorch and scikit-learn. Start with the gradient descent example: the same fixed step that converges on one quadratic diverges on another.

Adapted from **IE 2187: Optimization for Machine Learning** coursework. The course provided the exercises and mathematical setup; this repository contains my implementations, numerical checks, and tests. It does not include lecture notebooks, instructor demos, assignment prompts, or starter code.

## Start here

From the repository root, using Python 3.13 on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python descent.py
```

Each script runs independently. Choose an experiment below; no notebook or Gurobi license is required.

| Experiment | Command | What it shows |
| --- | --- | --- |
| [Gradient descent](#gradient-descent) | `python descent.py` | When a fixed step diverges and how Armijo backtracking responds |
| [Step-size transfer](#step-size-transfer) | `python step_sweep.py` | Why a step that fails on one objective can work on another |
| [Gradient checking](#gradient-checking) | `python gradients.py` | How to check PyTorch autograd against finite differences |
| [Fuel-economy regression](#fuel-economy-regression) | `python regression.py` | Whether dropping horsepower changes held-out error |
| [Regularized regression](#regularized-regression) | `python regularization.py` | Whether regularization helps on a test set, and how learning rate affects training |
| [Iris classification](#iris-classification) | `python multinomial.py` | How test loss can improve even when accuracy stays flat |

## 1. Optimization: choosing a step size

### Gradient descent

[descent.py](descent.py) compares nine fixed step sizes with Armijo backtracking on the same five-variable quadratic. Every run starts at the same point and takes 20 gradient updates.

| Strategy | Loss after 20 updates |
| --- | ---: |
| Fixed step 0.10 | 8,400,452.4 |
| Fixed step 0.08 | 0.428198 |
| Fixed step 0.07 (best fixed step tested) | 0.002401 |
| Armijo backtracking | 0.000936 |

![Loss on a logarithmic scale over 20 updates. The 0.10 fixed step diverges; Armijo ends with the lowest loss.](convergence.svg)

**Why it happens:** The steepest term is $12x^2$, so a step of size $\eta$ multiplies that coordinate by $1-24\eta$. The coordinate shrinks only when $0<\eta<1/12\approx0.0833$. That puts 0.08 below the cutoff and 0.10 above it.

Armijo chooses a step at each update by shrinking the trial step until the loss decreases enough. It finished with the lowest loss in this fixed-update comparison, but it can evaluate the objective several times per update. The experiment does not compare total computation or runtime.

### Step-size transfer

[step_sweep.py](step_sweep.py) repeats the fixed-step experiment on $x_1^2+7x_2^2$. The stability cutoff is now $1/7$, so the same 0.10 step converges, reaching roughly $4.15\times10^{-20}$ after 100 updates. The usable step size depends on the curvature of the objective.

## 2. Verification: checking a gradient

### Gradient checking

[gradients.py](gradients.py) computes the gradient of the sum of a three-matrix product with respect to its first matrix. It checks each PyTorch derivative by perturbing the corresponding matrix entry in both directions. In the seeded example, the largest absolute difference between autograd and centered finite differences was **$2.74\times10^{-10}$**.

## 3. Evaluation: measuring model behavior

### Fuel-economy regression

[regression.py](regression.py) fits two scikit-learn linear models on the same 235 training rows and compares them on 157 held-out rows from the [MPG dataset](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv). The only difference between the models is whether they include horsepower.

| Predictors | Test MSE | Test MAE (mpg) |
| --- | ---: | ---: |
| All six numeric predictors | 13.0554 | 2.8750 |
| Without horsepower | 13.0491 | 2.8743 |

Dropping horsepower changed mean absolute error by less than **0.001 mpg** on this split. That is not evidence that horsepower is unhelpful on other samples. The module also provides a learning-curve function that evaluates growing training subsets against the same test set.

### Regularized regression

[regularization.py](regularization.py) runs **two separate experiments** on scikit-learn’s diabetes dataset (264 training, 89 validation, and 89 test observations). Predictors and target are standardized using training statistics only.

- **Test performance:** With penalty strength fixed, the script uses validation error to choose among 101 L1/L2 mixtures. Validation selected pure L1. On the held-out set, standardized test MSE was **0.535232** for the selected model versus **0.534613** for ordinary least squares. Regularization did not improve test MSE on this split.
- **Training behavior:** PyTorch sweeps nine learning rates for two objectives: squared error and absolute error plus a cubic coefficient penalty. The chart shows four rates over 100 full-batch updates. Compare rates **within** each panel, because the two objectives have different scales.

![Training loss for four learning rates under each of two objectives.](training.svg)

### Iris classification

[multinomial.py](multinomial.py) trains a three-class logistic regression model without an intercept, using PyTorch and 105 training examples. After 10 full-batch updates, the model correctly classified **35 of 45 test examples (77.8%)**. From the first recorded checkpoint after two updates to the last, test accuracy stayed flat while cross-entropy fell from **0.6346 to 0.5131**. The probabilities scored better under cross-entropy without changing the number of correct predictions.

## Tests, plots, and offline use

- Run the offline test suite: `python -m unittest -v`.
- Rebuild the charts: `python plot.py` writes `convergence.svg`; `python plot_training.py` writes `training.svg`.
- Only the MPG experiment fetches a dataset at runtime. To use a local copy: `python regression.py --csv mpg.csv`.
- [array_tools.py](array_tools.py) contains supplemental Python and NumPy exercises. Running it also writes `rational_curve.png`.
