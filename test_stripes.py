import unittest
import numpy as np
import stripes as s


class Stripes(unittest.TestCase):
    def test_orientation(self):
        x, y = s.images(4, [5], 0)
        self.assertTrue(np.all(x[y == 1, :, 5] == 1))
        self.assertTrue(np.all(x[y == 0, 5, :] == 1))

    def test_unseen(self):
        (x, y), (v, _), (u, _) = s.split()
        self.assertFalse(np.array_equal(x, v))
        self.assertTrue((u[y == 0].mean(2).argmax(1) >= 4).all())
