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
