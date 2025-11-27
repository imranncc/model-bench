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


    def test_derivatives(self):
        x, y = s.images(3, [3])
        w, t = s.patches(x[:7]), s.initial()
        loss, gradient, _ = s.objective(t, w, y[:7], penalty=0.1)
        for i in range(len(t)):
            change = np.zeros_like(t)
            change[i] = 1e-6
            def at(sign):
                return s.objective(t+sign*change, w, y[:7], penalty=0.1)[0]
            self.assertAlmostEqual(gradient[i], (at(1)-at(-1))/2e-6, places=6)

    def test_zero_logit(self):
        x, y = s.images(11, [2])
        self.assertAlmostEqual(s.objective(np.zeros(41), s.patches(x), y)[0], np.log(2))


    def test_mask(self):
        x, y = s.images(11, [2])
        _, g, _ = s.objective(s.initial(), s.patches(x), y, mask=0)
        self.assertTrue((g[:-1] == 0).all())

    def test_regularization(self):
        x, y = s.images(11, [2])
        def step(d, p):
            return s.update(s.initial(), s.patches(x), y, np.random.default_rng(1), d, p)
        self.assertFalse(np.allclose(step(0, 0), step(0.3, 0)))
        self.assertFalse(np.allclose(step(0, 0), step(0, 0.1)))
        with self.assertRaises(ValueError):
            step(1, 0)


    def test_checkpoint(self):
        a, b, _ = s.split()
        theta, epoch, losses = s.train(a, b, 0.25, 0.01)
        self.assertEqual(epoch, 1+np.argmin(losses))
        self.assertAlmostEqual(s.objective(theta, s.patches(b[0]), b[1])[0], min(losses))

    def test_worse_validation(self):
        a, (v, y), _ = s.split()
        first, _, _ = s.train(a, (v, 1-y), 0, 0, 1)
        best, epoch, losses = s.train(a, (v, 1-y), 0, 0, 6)
        self.assertEqual(epoch, 1)
        self.assertGreater(losses[-1], losses[0])
        np.testing.assert_equal(best, first)

    def test_frozen_validation(self):
        a, b, _ = s.split()
        _, _, short = s.train(a, b, 0, 0, 3)
        _, _, long = s.train(a, b, 0, 0, 5)
        self.assertEqual(short, long[:3])


    def test_shared(self):
        r = s.trial(0, 0)
        self.assertAlmostEqual(r["unseen"], 0.625)
        self.assertEqual(s.positions(s.patches, 48)["6"], 0.0)
        self.assertLess(r["validation_loss"], np.log(2))

    def test_replay(self):
        a = s.trial(0.25, 0.01)
        self.assertEqual(a, s.trial(0.25, 0.01))


    def test_translation(self):
        x, y = s.images(88, [2])
        w = s.initial()
        a = s.objective(w, s.circular(x), y)[2]
        b = s.objective(w, s.circular(np.roll(x, 3, axis=1)), y)[2]
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_border_recovery(self):
        for result in s.boundary_study().values():
            self.assertLess(result["valid"]["6"], 0.5)
            self.assertGreater(min(result["circular"].values()), 0.8)
