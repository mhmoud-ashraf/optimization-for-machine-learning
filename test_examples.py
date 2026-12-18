import unittest

import numpy as np
import pandas as pd
import torch

from descent import compare, gradient_descent_step, torch_func
from gradients import check_gradient
from regression import learning_curve, mae, mse, split


class Examples(unittest.TestCase):
    def test_trials_independent(self):
        x = torch.ones(5, requires_grad=True)
        gradient_descent_step(torch_func, x, 0.1)
        actual = gradient_descent_step(torch_func, x, 0.05)
        torch.testing.assert_close(actual, torch.tensor([0.9, 0.7, 0.6, 0.5, -0.2]))
        self.assertIsNone(x.grad)

    def test_backtracking(self):
        fixed, adaptive = compare()
        self.assertEqual(len(adaptive), 21)
        self.assertEqual(adaptive[0], 25)
        self.assertTrue(all(b < a for a, b in zip(adaptive, adaptive[1:])))
        self.assertLess(adaptive[-1], min(trial[-1] for trial in fixed.values()))

    def test_derivatives(self):
        automatic, numerical = check_gradient()
        np.testing.assert_allclose(automatic, numerical, atol=1e-7, rtol=1e-7)

    def test_regression(self):
        frame = pd.DataFrame({"mpg": np.arange(10) * 2, "weight": np.arange(10),
                              "name": "example", "origin": "example"})
        train, y_train, test, y_test = split(frame)
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual(len(train), 6)
        _, errors = learning_curve(train, y_train, test, y_test)
        self.assertLess(errors[-1], 1e-20)
        self.assertEqual(mse(np.array([1, 3]), np.array([1, 1])), 2)
        self.assertEqual(mae(np.array([1, 3]), np.array([1, 1])), 1)
