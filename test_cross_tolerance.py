"""Independent exact expectations for the frozen artificial radius sweep."""
from dataclasses import replace
from fractions import Fraction as F
import unittest
from cross_tolerance import fixture, choose, window_scores, example, RADII


class CrossToleranceTest(unittest.TestCase):
    def test_hand_calculated_choices(self):
        data = fixture()
        self.assertEqual([choose(data, "WIN", r) for r in RADII], [F(1,2), F(1,4), F(1,4)])
        self.assertEqual([choose(data, "BOX", r) for r in RADII], [F(1,2), F(1,2), F(1,4)])

    def test_unconditional_mass_and_boundary_normalization(self):
        data = fixture()
        self.assertEqual(window_scores(data, "WIN", F(1,4))[F(1,2)], F(40,100))
        self.assertEqual(window_scores(data, "BOX", F(1,4))[F(1,2)], F(61,100))
        scaled = replace(data, boundary=tuple(b/2 for b in data.boundary))
        self.assertEqual(window_scores(data, "BOX", F(1,2)), window_scores(scaled, "BOX", F(1,2)))

    def test_inclusive_endpoint(self):
        data = fixture()
        # At +0.5 and radius 0.25, include +0.25 and +0.75.
        self.assertEqual(window_scores(data, "WIN", F(1,4))[F(1,2)], sum(data.posterior[5:8]))

    def test_one_metre_truncation_and_ties(self):
        data = fixture()
        scores = window_scores(data, "WIN", F(1))
        self.assertEqual(scores[F(1,4)], F(87,100))
        self.assertEqual(scores[F(1,2)], F(82,100))
        flat = replace(data, posterior=tuple(F(1,10) for _ in data.support))
        self.assertEqual(choose(flat, "WIN", F(0)), F(-1,4))

    def test_radius_by_tolerance_grid_and_frozen_inputs(self):
        data = fixture()
        before = repr(data)
        rows = example()["rows"]
        self.assertEqual(len(rows), 18)
        for rule in ("WIN", "BOX"):
            for radius in RADII:
                selected = [x for x in rows if x["rule"] == rule and x["window_radius_m"] == str(radius)]
                self.assertEqual(len({x["chosen_offset_m"] for x in selected}), 1)
                half_hit = radius == 1 or (rule == "WIN" and radius == F(1,2))
                self.assertEqual([x["hit"] for x in selected], [False, half_hit, True])
        self.assertTrue(all(x["window_truncated"] for x in rows if x["window_radius_m"] == "1"))
        self.assertEqual(repr(data), before)

    def test_validation(self):
        with self.assertRaises(ValueError):
            replace(fixture(), boundary=(F(0),)*9)
        with self.assertRaises(ValueError):
            replace(fixture(), no_match=F(0))
        with self.assertRaises(ValueError):
            window_scores(fixture(), "WIN", F(-1))


if __name__ == "__main__":
    unittest.main()
