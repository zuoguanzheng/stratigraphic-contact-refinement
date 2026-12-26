"""Deterministic component checks. All identifiers and counts are artificial."""
from copy import deepcopy
from pathlib import Path
import json
import unittest

from allocation import final_utility, initial_choices, run, shift_utility, solve
from paired_counts import compare


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.job = json.loads(Path(__file__).with_name("allocation_example.json").read_text(encoding="utf8"))
        self.paths = self.job["paths"]
        self.pass1 = self.job["passes"][0]

    def test_fixed_then_capped(self):
        untouched = deepcopy(self.job)
        result = run(self.job)
        self.assertEqual([a["selected"] for a in result["audit"]], [["a2", "b1"], ["a5"]])
        self.assertEqual(result["paths"]["A"]["cuts"], [7, 13, 18])
        self.assertEqual(result["paths"]["B"]["cuts"], [4, 12, 16])
        self.assertEqual(self.job, untouched)

    def test_stale_input(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            solve(self.paths, self.job["passes"][1])

    def test_collision_and_exclusivity(self):
        choices = self.pass1["candidates"][:3]
        choices[2]["to"] = 7
        with self.assertRaisesRegex(ValueError, "allocation failed"):
            solve(self.paths, {"candidates": choices, "exact": 2})
        choices[2]["to"] = 8
        self.assertEqual(solve(self.paths, {"candidates": choices, "exact": 2})[1]["selected"],
                         ["a2", "a3"])

    def test_conflict_and_harm(self):
        self.pass1["forbidden_pairs"] = [["a2", "b1"]]
        self.assertEqual(solve(self.paths, self.pass1)[1]["selected"], ["a1", "b1"])
        self.pass1["groups"].append({"ids": ["a1", "a2"], "weights": [0.08, 0.03], "max": 0.04})
        self.assertEqual(solve(self.paths, self.pass1)[1]["selected"], ["a3", "b1"])
        self.pass1["forbidden_pairs"].append(["a3", "b1"])
        self.assertRaises(ValueError, solve, self.paths, self.pass1)

    def test_shortfall(self):
        self.assertRaises(ValueError, solve, self.paths, {"candidates": [], "exact": 1})
        self.assertEqual(solve(self.paths, {"candidates": [], "cap": 1})[1]["count"], 0)
        self.assertRaises(ValueError, solve, self.paths, dict(self.pass1, cap=2))

    def test_scores(self):
        self.assertAlmostEqual(shift_utility(.3, .12), .06)
        self.assertAlmostEqual(final_utility(.25, .05, .45, .9, .7, .1), .0125)
        self.assertRaises(ValueError, final_utility, .7, .2, .5, .9, .7, .1)
        self.assertRaises(ValueError, shift_utility, .8, .4)

    def test_outer_row_contributes_only_to_window(self):
        views = {s: {"posterior": [.29, .11, .10, .45], "box": [.7, .2, .1, 0],
                     "null": .05} for s in ("31", "32", "33")}
        d = initial_choices([0, .5, 1, 1.5, 2], [1, 2, 3, 4], [1, 2, 3], 2, views, "31")
        self.assertTrue(d["selected"])
        self.assertEqual(d["initial_pass"], {"MAP": 1, "WIN": 3, "BOX": 1, "restricted": 1})
        self.assertAlmostEqual(d["scores"][3]["WIN"], .66)
        self.assertAlmostEqual(d["scores"][3]["restricted"], .21)

    def test_no_better_window(self):
        views = {s: {"posterior": [.25, .5, .25], "box": [.5, .5, .5],
                     "null": 0} for s in ("31", "32", "33")}
        d = initial_choices([0, .25, .5, .75], [1, 2, 3], [1, 2, 3], 2, views, "33")
        self.assertFalse(d["selected"])
        self.assertEqual(set(d["initial_pass"].values()), {2})
        self.assertEqual(d["alternatives"]["MAP"], 1)

    def test_settings(self):
        data = json.loads(Path(__file__).with_name("workflow_settings.json").read_text(encoding="utf8"))
        points = data["checkpoints"]
        self.assertEqual([i for i, _, _ in points], list(range(1, 26)))
        self.assertEqual(sum(x[2]["exact"] for x in points[16:20]), 1132)
        residual = points[21][2]
        self.assertEqual(sum(map(sum, residual["seed_to_fold_totals"].values())), residual["exact"])
        self.assertEqual([x[2]["cap"] for x in points[22:]], [11, 11, 11])

    def test_invalid_and_nonpositive(self):
        a = self.pass1["candidates"][0]
        a["utility"] = 0
        self.assertEqual(solve(self.paths, {"candidates": [a], "cap": 2})[1]["count"], 0)
        a["utility"] = float("nan")
        self.assertRaises(ValueError, solve, self.paths, self.pass1)

    def test_paired_counts(self):
        fields = dict(draws=8, rng_seed=0, confidence=.95, within_folds=True)
        rows = [[w, s, w, arm, h, 4, 4] for w in ("one", "two") for s in ("x", "y")
                for arm, h in (("left", 3), ("right", 2))]
        result = compare(rows, "left", "right", **fields)
        self.assertEqual(result["difference_pp"], 25)
        self.assertEqual(result["interval_pp"], [25, 25])
        self.assertEqual(result["net_matches_by_well_sign"]["gain"], 2)
        self.assertRaises(ValueError, compare, rows[:-1], "left", "right", **fields)
        rows[1][6] = 6
        self.assertRaises(ValueError, compare, rows, "left", "right", **fields)

    def test_seed_means(self):
        rows = [["one", s, "f", arm, h, size, size] for s, size in [("x", 1), ("y", 3)]
                for arm, h in (("l", 1), ("r", 0))]
        r = compare(rows, "l", "r", draws=2, rng_seed=0, confidence=.95, within_folds=False)
        self.assertAlmostEqual(r["mean_pooled_F1"][0], (1 + 1/3)/2)


if __name__ == "__main__":
    unittest.main()
