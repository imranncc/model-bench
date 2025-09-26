import unittest
import numpy as np
import calibration as c


class Calibration(unittest.TestCase):
    def test_outlier(self):
        self.assertEqual(c.errors([0]*4, [0, 0, 0, 4]), dict(rmse=2, mae=1))

    def test_no_broadcast(self):
        for p in ([[1]], [np.nan], [], [1, 2]):
            with self.assertRaises(ValueError):
                c.errors([1], p)

    def test_mean(self):
        self.assertEqual(c.baseline(np.arange(240), np.repeat([1, 5], [180, 60]))["mae"], 4)


    def test_units(self):
        np.testing.assert_allclose(c.least_squares([10, 20, 30], [37, 67, 97]), [7, 3])

    def test_constant(self):
        with self.assertRaises(ValueError):
            c.least_squares([1, 1], [1, 2])


    def test_convergence(self):
        gaps = c.grid(*c.readings())
        self.assertGreater(gaps["0.25/1"], 1)
        self.assertLess(gaps["0.25/120"], 1e-10)
        self.assertGreater(gaps["0.01/120"], 0.1)

    def test_unstable(self):
        for rate in (0, 2, -1):
            with self.assertRaises(ValueError):
                c.descent([1, 2], [1, 2], rate)


    def test_parabola(self):
        np.testing.assert_allclose(c.curve([-1, 0, 1], [1, 0, 1], [2]), [4])

    def test_curvature(self):
        r = c.compare(*c.readings())
        self.assertLess(r["quadratic_0"]["rmse"], r["linear"]["rmse"]/2)


    def test_penalty(self):
        x, y = c.readings()
        a = c.select(x, y)
        self.assertEqual(a["penalty"], int(min(a["validation"], key=a["validation"].get)))
        y[180:] += 100
        b = c.select(x, y)
        self.assertEqual(a["validation"], b["validation"])
        self.assertNotEqual(a["holdout"], b["holdout"])

    def test_refit(self):
        x, y = c.readings()
        result = c.select(x, y)
        p = c.curve(x[:180], y[:180], x[180:], result["penalty"])
        self.assertEqual(result["holdout"], c.errors(y[180:], p))


    def test_paired_difference(self):
        a = c.repetitions()
        self.assertEqual(len(a["gains"]), 20)
        self.assertEqual(a["wins"], sum(v > 0 for v in a["gains"]))
        self.assertAlmostEqual(a["median"], np.median(a["gains"]))

    def test_direction(self):
        r = c.compare(*c.readings(50))
        gap = r["quadratic_0"]["rmse"] - r["quadratic_10"]["rmse"]
        self.assertAlmostEqual(c.repetitions()["gains"][0], gap)
