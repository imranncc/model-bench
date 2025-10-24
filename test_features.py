import unittest
import numpy as np
import features as f


class Features(unittest.TestCase):
    def test_common_draw(self):
        x, y = f.sample(45, 1)
        other, truth = f.sample(45, -1)
        np.testing.assert_equal(x[:, 0], other[:, 0])
        np.testing.assert_equal(y, truth)
        np.testing.assert_allclose((x[:, 1]+other[:, 1])/2, f.sample(45, 0)[0][:, 1])

    def test_sign(self):
        x, y = f.sample(45, -1)
        self.assertLess(x[y == 1, 1].mean(), 0)
