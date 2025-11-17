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


    def test_memorization(self):
        r = s.dense(s.pixels, 0.001)
        self.assertGreater(r["train"], 0.9)
        self.assertLess(r["unseen"], 0.4)

    def test_pixel_order(self):
        np.testing.assert_equal(s.pixels(np.arange(64).reshape(1, 8, 8))[0], np.arange(64))


    def test_axis(self):
        x, _ = s.images(12, [3])
        np.testing.assert_allclose(s.edges(x.transpose(0, 2, 1)), s.edges(x)[:, ::-1])
        np.testing.assert_allclose(s.edges(x+5), s.edges(x))

    def test_pooling(self):
        self.assertGreater(s.dense(s.edges, 0.001)["unseen"], 0.85)
