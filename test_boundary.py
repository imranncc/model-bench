import unittest
from unittest.mock import patch
import numpy as np
import boundary as b


class Boundary(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(b.counts([1, 1, 0, 0, 0], [1, 0, 0, 1, 1]),
                         dict(tp=1, fn=1, tn=1, fp=2))

    def test_contract(self):
        for p in ([], [0], [0, 2], [[0], [1]]):
            with self.assertRaises(ValueError):
                b.counts([0, 1], p)


    def test_rates(self):
        r = b.score([1, 1, 0, 0, 0], [1, 0, 0, 1, 1])
        self.assertEqual(r["sensitivity"], 0.5)
        self.assertAlmostEqual(r["specificity"], 1/3)
        self.assertEqual(b.score([0, 1], [1, 0])["tss"], -1)

    def test_trivial(self):
        self.assertEqual(b.score([0]*9+[1], [0]*10)["tss"], 0)
        with self.assertRaises(ValueError):
            b.score([0], [0])


    def test_outlier_isolation(self):
        x, y = b.readings()
        x[480:] += 1e6
        (a, v, t), _ = b.split(x, y)
        np.testing.assert_allclose(a.mean(0), 0, atol=1e-12)
        self.assertEqual((len(a), len(v), len(t)), (360, 120, 120))

    def test_fisher(self):
        (x, _, t), (y, _, truth) = b.split(*b.readings())
        p = b.references(x, y, t)
        self.assertGreater(b.score(truth, p["fisher"])["tss"], 0.4)


    def test_snapshots(self):
        x, y = b.readings()
        path = list(b.epochs(x[:360], y[:360]))
        self.assertEqual(len(path), 40)
        self.assertFalse(np.shares_memory(path[0], path[-1]))

    def test_margin(self):
        np.testing.assert_equal(b.predict(np.array([[-1], [0], [1]]), np.array([1, 0])), [0, 1, 1])


    def test_label_isolation(self):
        x, y = b.readings()
        first = b.evaluate(x, y)
        y[480:] = 1-y[480:]
        second = b.evaluate(x, y)
        self.assertEqual(first["epoch"], 24)
        self.assertEqual(first["coefficients"], second["coefficients"])
        self.assertNotEqual(first["scores"], second["scores"])

    def test_earliest_tie(self):
        with patch.object(b, "epochs", return_value=[np.array([1, 0]), np.array([2, 0])]):
            self.assertEqual(b.pocket(None, None, np.array([[-1], [1]]), [0, 1])[0], 1)


    def test_cost_units(self):
        self.assertEqual(b.costs({"a": dict(fp=2, fn=3)}, 5), {"a": 17})
        with self.assertRaises(ValueError):
            b.costs({}, -1)

    def test_tradeoff(self):
        r = b.run()["cost"]
        self.assertLess(r["1"]["fisher"], r["1"]["pocket"])
        self.assertGreater(r["20"]["fisher"], r["20"]["pocket"])
