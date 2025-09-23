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
