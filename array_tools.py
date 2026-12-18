"""Small Python and NumPy exercises adapted from Lecture 4."""

import numpy as np


def convert_if_string(value):
    return float(value) if isinstance(value, str) else value


def count_values(mapping, target):
    return sum(value == target for value in mapping.values())


def double_and_shift(values, shift=33):
    result = np.asarray(values, dtype=float) * 2
    if result.size:
        result[0] += shift
    return result


def largest_below(values, limit=5):
    largest = None
    for value in values:
        if value < limit and (largest is None or value > largest):
            largest = value
    return np.nan if largest is None else largest


def smallest_consecutive_difference(values):
    """Compare neighbors in input order, keeping ties."""
    if len(values) < 2:
        raise ValueError("At least two values are required")
    return min(abs(float(a) - float(b)) for a, b in zip(values, values[1:]))


def transform(values):
    x = np.asarray(values, dtype=float)
    return x / (1 + x**2)


def plot_curve():
    import matplotlib.pyplot as plt

    x = np.linspace(-2, 2, 201)
    fig, ax = plt.subplots()
    ax.semilogy(x, (0.1 + x**2) / (1 + x**2))
    ax.set(xlabel="x", ylabel="f(x) on a log scale", title="A bounded rational function")
    fig.tight_layout()
    fig.savefig("rational_curve.png")
    plt.close(fig)


if __name__ == "__main__":
    data = [convert_if_string(v) for v in ("4.56", -2, 9, 1)]
    print("Shifted vector", double_and_shift(data))
    print("Largest below five", largest_below(data))
    print("Closest adjacent pair distance", smallest_consecutive_difference(data))
    print("Transformed vector", transform(data))
    plot_curve()
