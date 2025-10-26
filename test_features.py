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


    def test_partition(self):
        x, y = f.sample(44, 1)
        parts = f.folds(y)
        np.testing.assert_equal(np.sort(np.concatenate([v for _, v in parts])), np.arange(400))
        with self.assertRaises(ValueError):
            f.validate(x, y, [(parts[0][0], parts[0][0])])
        with self.assertRaises(ValueError):
            f.folds([0]*10+[1])

    def test_scale(self):
        x, y = f.sample(44, 1)
        train, valid = f.folds(y)[0]
        m = f.model().fit(x[train], y[train])
        m.predict(x[valid]+1e5)
        np.testing.assert_allclose(m[0].mean_, x[train].mean(0))


    def test_ties(self):
        rows = {k: {"mean": v} for k, v in zip("zba", [0.4, 0.41, 0.41])}
        self.assertEqual(f.leaders(rows), ["a", "b"])

    def test_rank(self):
        result = f.compare()
        self.assertEqual(f.leaders(result), ["both"])
        self.assertAlmostEqual(result["stable"]["mean"], 0.526736861)


    def test_fold_identity(self):
        r = f.sensitivity()
        for n in ("5", "10"):
            row = r[n]["models"]["both"]
            self.assertEqual(len(row["folds"]), int(n))
            self.assertAlmostEqual(row["sd"], np.std(row["folds"]))

    def test_distinct_summaries(self):
        r = f.sensitivity()
        self.assertNotEqual(r["5"]["models"]["stable"]["sd"], r["10"]["models"]["stable"]["sd"])


    def test_reverse(self):
        r = f.stress(45)
        self.assertLess(r["-1"]["proxy"], -0.5)
        self.assertGreater(r["1"]["proxy"], 0.5)

    def test_reference(self):
        r = f.stress(45)
        self.assertEqual(len(set(v["stable"] for v in r.values())), 1)
        self.assertGreater(r["-1"]["stable"], 0.3)


    def test_tie_accounting(self):
        self.assertEqual(f.summarize([0, -2, 1]), dict(wins=1, losses=1, ties=1, median=0))

    def test_paired(self):
        result = f.paired()
        self.assertEqual(result["-1"]["losses"], 20)
        self.assertEqual(result["1"]["wins"], 20)
        self.assertEqual(set(result["0"]["delta"]), {str(i) for i in range(50, 70)})
