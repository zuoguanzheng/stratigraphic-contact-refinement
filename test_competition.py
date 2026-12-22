from fractions import Fraction as Q
import unittest
from competition import count_hits, example


class CompetitionTest(unittest.TestCase):
    def test_ranking_reverses(self):
        pair = example()
        self.assertEqual(pair["overlap"], (2, 1, Q(1, 2)))
        self.assertEqual(pair["separate"], (Q(7, 4), Q(7, 4), Q(7, 8)))
        self.assertGreater(pair["overlap"][0], pair["separate"][0])
        self.assertLess(pair["overlap"][2], pair["separate"][2])

    def test_distinct_and_shared_targets(self):
        self.assertEqual(count_hits((0, 1), (Q(1, 2),)), (2, 1))
        self.assertEqual(count_hits((0, 1), (0, 1)), (2, 2))
        self.assertEqual(count_hits((0,), ()), (0, 0))
        self.assertEqual(count_hits((), (0,)), (0, 0))

    def test_reassignment_can_be_necessary(self):
        self.assertEqual(count_hits((Q(1, 2), 0), (0, 1)), (2, 2))
        with self.assertRaises(ValueError):
            count_hits((0,), (0,), -1)
