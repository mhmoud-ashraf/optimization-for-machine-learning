import unittest

import numpy as np

import array_tools as arrays
from multinomial import iris_split, train_model
from regularization import data, elastic_path, fit_sgd
from step_sweep import sweep


class Experiments(unittest.TestCase):
    def test_array_operations(self):
        x = np.array([2, 3, 1])
        np.testing.assert_equal(arrays.double_and_shift(x), [37, 6, 2])
        np.testing.assert_equal(x, [2, 3, 1])
        np.testing.assert_allclose(arrays.transform(x), [.4, .3, .5])
        self.assertEqual(arrays.largest_below([-5, -2, 5]), -2)
        self.assertTrue(np.isnan(arrays.largest_below([5, 6])))
        self.assertEqual(arrays.smallest_consecutive_difference([2, 9, 2]), 7)
        with self.assertRaises(ValueError):
            arrays.smallest_consecutive_difference([0])

    def test_step_sweep_matches_exact_recurrence(self):
        for rate, value in sweep().items():
            expected = (1 - 2 * rate)**200 + 7 * (1 - 14 * rate)**200
            self.assertAlmostEqual(value / expected, 1, places=10)

    def test_validation_grid(self):
        train, validation, _ = data()
        path = elastic_path(train, validation)
        self.assertEqual(len(path), 101)
        np.testing.assert_allclose(train[0].mean(axis=0), 0, atol=1e-12)
        for ratio, error, model in path:
            x, y = validation
            self.assertAlmostEqual(error, np.mean((model.predict(x) - y)**2))

    def test_regression_objectives(self):
        train, _, _ = data()
        for penalized in (False, True):
            coefficients, losses = fit_sgd(train, 0.1, penalized)
            self.assertEqual(len(losses), 101)
            self.assertLess(losses[-1], losses[0])
            x, y = train
            error = x @ coefficients[:-1] + coefficients[-1] - y
            expected = (np.mean(abs(error)) + 1e-4 * sum(abs(coefficients)**3)
                        if penalized else np.mean(error**2))
            self.assertAlmostEqual(losses[-1], expected)
        self.assertIsNone(fit_sgd(train, 1000)[0])

    def test_multinomial_scores(self):
        train, test = iris_split()
        weights, history = train_model(train, test)
        self.assertEqual(weights.shape, (3, 4))
        self.assertAlmostEqual(history[0][1], np.log(3))
        self.assertLess(history[-1][1], history[0][1])
        x, y = test
        accuracy = ((x @ weights.T).argmax(1) == y).double().mean().item()
        self.assertAlmostEqual(history[-1][-1], accuracy)
