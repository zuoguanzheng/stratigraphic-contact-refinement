"""Exact checks for the moving window and the two-interval identity."""
import unittest
from itertools import combinations
from fractions import Fraction as Q
from readout import Contact, window_masses
from mechanism import geometry_rows, interval_error, sweep


class MechanismTest(unittest.TestCase):
    def test_all_sparse_menus(self):
        support = (-11, -3, 0, 1, 4, 8, 10)
        weights = [Q(k, 37) for k in (7, 0, 2, 5, 4, 1, 15)]
        for n in range(1, 8):
            for menu in combinations(support, n):
                if 0 not in menu:
                    continue
                for width in (0, 1, 2, 3, 4, 5, 7, 11, 99):
                    c = Contact.from_values(support, weights, reversed(menu), tolerance=width,
                                            no_match=Q(3, 37))
                    self.assertEqual(dict(sweep(c)), window_masses(c))

    def test_minimizers_and_reversed_order(self):
        for a in range(-6, -1):
            for b in range(2, 7):
                for upper in range(1, 6):
                    for lower in range(1, 6):
                        for c in range(a+1, b):
                            d, g, lo, hi = interval_error((a, b), (-upper, 0, lower), c)
                            self.assertEqual(d, g)
                            self.assertEqual((d == hi-lo), lo <= c <= hi)

    def test_error_disagreement(self):
        rows = geometry_rows()
        mode, = [r for r in rows if r["is_mode"]]
        win, = [r for r in rows if r["is_window"]]
        self.assertEqual((mode["offset"],win["offset"]), (-.875,.5))
        self.assertEqual((mode["position"],win["position"]), (.875,.5))
        self.assertEqual((mode["length_sum"],win["length_sum"]), (1.,1.75))
        self.assertEqual((mode["hit"],win["hit"]),(False,True))
        self.assertEqual((win["lo"],win["hi"]),(-.625,-.125))
        self.assertEqual(sum(r["forced_legal"] for r in rows), 16)

    def test_invalid_order(self):
        for x in [((0, 0),(-1,0,1),0), ((-2,2),(-1,1,0),0), ((-1,1),(-2,0,2),1)]:
            with self.assertRaises(ValueError):
                interval_error(*x)


if __name__ == "__main__":
    unittest.main()
