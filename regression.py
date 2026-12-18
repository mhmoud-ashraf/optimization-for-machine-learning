"""Measure the effect of excluding horsepower on one fixed train/test split."""

import argparse
import math
import random

import pandas as pd
from sklearn.linear_model import LinearRegression

DATA = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"


def mse(y, y_hat):
    return sum((y - y_hat) ** 2) / len(y)


def mae(y, y_hat):
    return sum(abs(y - y_hat)) / len(y)


def split(mpg):
    label = mpg["mpg"].values
    features = mpg.drop(columns=["mpg", "origin", "name"])
    nrows = len(features)
    train_size = math.floor(0.6 * nrows)
    train_indices = random.Random(1).sample(range(nrows), train_size)
    test_indices = sorted(set(range(nrows)) - set(train_indices))
    return (features.iloc[train_indices], label[train_indices],
            features.iloc[test_indices], label[test_indices])


def evaluate(train, y_train, test, y_test):
    fitted_model = LinearRegression().fit(train, y_train)
    predictions = fitted_model.predict(test)
    return mse(y_test, predictions), mae(y_test, predictions)


def learning_curve(train, y_train, test, y_test):
    train_error, test_error = [], []
    for i in range(1, len(train) + 1):
        subset = train.iloc[:i]
        model = LinearRegression().fit(subset, y_train[:i])
        train_error.append(mse(y_train[:i], model.predict(subset)))
        test_error.append(mse(y_test, model.predict(test)))
    return train_error, test_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DATA, help="Local copy of the seaborn MPG data")
    args = parser.parse_args()
    train, y_train, test, y_test = split(pd.read_csv(args.csv).dropna())
    print(f"Train: {len(train)}   Test: {len(test)}")
    for label, columns in [("Full", []), ("Without horsepower", ["horsepower"])]:
        loss, error = evaluate(train.drop(columns=columns), y_train,
                               test.drop(columns=columns), y_test)
        print(f"{label:20} MSE {loss:.4f}   MAE {error:.4f}")
