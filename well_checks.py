"""CPU regression tests, including an independent interval and hit audit."""
import json
import math
from pathlib import Path
from unittest import TestCase, mock

import numpy as np
import torch

import whole_well as w


class TestWholeWell(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forecast = w.predict()
        cls.report = w.evaluate(cls.forecast, w.reference())

    def test_replay_including_sections_and_predictions(self):
        self.assertEqual(w.exercise(), self.report)
        json.dumps(self.report, allow_nan=False)

    def test_inputs_reach_the_decoder(self):
        raw = w.curves()
        # Remove the synthetic edge signal. Decoding should no longer yield
        # the same sequence, so the fixed fixture validation must stop.
        raw["SP"][:] = 0
        with mock.patch.object(w, "curves", return_value=raw):
            with self.assertRaisesRegex(ValueError, "unit sequence|initial contacts"):
                w.predict()

    def test_reference_is_late_and_paths_are_immutable(self):
        with mock.patch.object(w, "reference", side_effect=AssertionError("Reference leak")):
            other = w.predict()
        for path in [other.md, *other.paths.values()]:
            with self.assertRaises(ValueError):
                path.setflags(write=True)
        for name, path in other.paths.items():
            np.testing.assert_array_equal(path, self.forecast.paths[name])
        changed = w.evaluate(other, other.paths["ASRF"])
        self.assertEqual(changed["arms"]["ASRF"]["f1"], 1)
        self.assertNotEqual(changed["arms"]["ASRF"]["f1"], self.report["arms"]["ASRF"]["f1"])
        self.assertEqual(changed["audit"], self.report["audit"])

    def test_no_rng_or_training_state_leaks(self):
        before = torch.get_rng_state().clone()
        with mock.patch.object(torch.Tensor, "backward", side_effect=AssertionError("Training")):
            w.predict()
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_fixed_discrete_output(self):
        expected = json.loads(Path(__file__).with_name("whole_well_expected.json").read_text("utf8"))
        self.assertEqual(self.report["reference"]["cut_rows"], expected["reference"])
        self.assertEqual(set(expected["paths"]), set(self.report["arms"]))
        for arm, wanted in expected["paths"].items():
            with self.subTest(arm=arm):
                row = self.report["arms"][arm]
                self.assertEqual(row["cut_rows"], wanted["cuts"])
                self.assertEqual(row["matched"], wanted["hits"])
                self.assertEqual(row["complete"], wanted["complete"])
                self.assertAlmostEqual(row["interval_mae_m"], wanted["mae_m"], places=10)

    def test_scores_from_rows_without_assignment_solver(self):
        # Every directed pair in this fixture is unique. Index-wise matching
        # is valid here, but would be wrong for arbitrary wells.
        ref = [16, 51, 58, 91, 112, 125, 156]
        ref_units = [i for i in range(1, 7) if ref[i]-ref[i-1] < 16]
        self.assertEqual(ref_units, [2, 5])
        original = {0, 2, 4, 5, 6}
        for arm, record in self.report["arms"].items():
            with self.subTest(arm=arm):
                rr = record["cut_rows"]
                self.assertEqual(rr, sorted(set(rr)))
                self.assertEqual(len(rr), 7)
                hit = {k for k, (r, p) in enumerate(zip(ref, rr, strict=True)) if abs(r-p) <= 4}
                self.assertEqual(record["matches"], [[i, rr[i]] for i in sorted(hit)])
                self.assertEqual(record["lost_contacts"], sorted(original - hit))
                self.assertEqual(record["gained_contacts"], sorted(hit - original))
                self.assertAlmostEqual(record["f1"], len(hit)/7)
                errors = []
                for i in range(1, 7):
                    err = abs((rr[i]-rr[i-1]) - (ref[i]-ref[i-1]))/8
                    self.assertEqual(record["intervals"]["U"+str(i)]["absolute_error_m"], err)
                    errors.append(err)
                self.assertAlmostEqual(record["interval_mae_m"], sum(errors)/6)
                complete = {"U"+str(i) for i in ref_units if {i-1, i} <= hit}
                self.assertEqual(set(record["complete"]), complete)
                self.assertEqual(set(record["retained"]), {"U5"} & complete)
                self.assertEqual(set(record["lost"]), {"U5"} - complete)
                self.assertEqual(set(record["recovered"]), complete - {"U5"})

    def test_legal_centres_and_full_support(self):
        a = self.report["audit"]["fixed_contacts"]
        self.assertEqual([v["selected"] for v in a], [False] + [True]*5 + [False])
        outer_mattered = False
        for i, v in enumerate(a):
            for arm in ("WIN", "BOX", "HIT", "MAP"):
                row = self.report["arms"][arm]["cut_rows"][i]
                self.assertIn(row, v["actions"])
                self.assertEqual(row != v["origin"], v["selected"])
            if v["selected"]:
                self.assertAlmostEqual(math.fsum(v["posterior"]) + v["null"], 1, places=5)
                for c, score in zip(v["rows"], v["scores"]["WIN"], strict=True):
                    mass = sum(p for z, p in zip(v["support"], v["posterior"], strict=True)
                               if abs(c-z) <= 4)
                    self.assertAlmostEqual(mass, score, places=12)
                    outer_mattered |= any(abs(c-z) <= 4 and z not in v["actions"] for z in v["support"])
        self.assertTrue(outer_mattered)

    def test_two_pass_budget_and_rescoring(self):
        used = set()
        before = self.report["arms"]["ASRF"]["cut_rows"].copy()
        stages = self.report["audit"]["selective_rounds"]
        for k, stage in enumerate(stages, 1):
            votes = stage["offers"]
            self.assertEqual(stage["budget"], 3-k)
            self.assertEqual(len(votes), 5-len(used))
            self.assertEqual(votes, sorted(votes, key=lambda x: (-x["gain"], x["contact"])))
            for rank, offer in enumerate(votes):
                i = offer["contact"]
                self.assertNotIn(i, used)
                self.assertEqual(offer["origin"], before[i])
                self.assertEqual(offer["accepted"], rank < stage["budget"] and offer["gain"] > 0)
                p = dict(zip(offer["support_rows"], offer["posterior"], strict=True))
                self.assertAlmostEqual(sum(p.values()) + offer["null"], 1., places=5)
                scores = {c: math.fsum(v for z, v in p.items() if abs(z-c) <= 4)
                          for c in offer["allowed_rows"]}
                stay = scores.pop(before[i])
                choice = min(scores, key=lambda c: (-scores[c], abs(c-before[i]), c))
                self.assertEqual(choice, offer["target"])
                self.assertAlmostEqual(offer["gain"], scores[choice]-stay, places=12)
                if offer["accepted"]:
                    used.add(i)
                    before[i] = choice
            self.assertEqual(before, stage["cut_rows"])
        self.assertEqual(used, {2, 4, 5})
        self.assertEqual([next(x["target"] for x in s["offers"] if x["contact"] == 4)
                          for s in stages], [118, 126])

    def test_zero_gain_and_zero_budget_are_kept(self):
        md = np.arange(64)/8
        path = np.repeat([1, 2], 32)
        rows = np.arange(16, 49)
        g = dict(origin=32, pair=(1, 2), support=rows, actions=rows,
                 posterior=np.ones(33)/33, box=np.ones(33), hit=np.ones(33), null=0)
        for budget in (0, 1):
            result, used, _ = w.selective_round(md, path, [g], set(), budget)
            self.assertFalse(used)
            np.testing.assert_array_equal(result, path)
        with self.assertRaises(ValueError):
            w.selective_round(md, path, [g], set(), -1)
        g["origin"] = 33
        with self.assertRaisesRegex(ValueError, "Stale menus"):
            w.selective_round(md, path, [g], set(), 1)

    def test_guard_restores_only_original_contacts(self):
        arms = self.report["arms"]
        for name, indices in self.report["audit"]["restored_contact_indices"].items():
            guarded = arms[name+"_GUARD"]
            self.assertEqual(guarded["retained"], ["U5"])
            source = arms[name]["cut_rows"]
            at = [i for i, x in enumerate(source) if x != guarded["cut_rows"][i]]
            self.assertEqual(at, indices)
            self.assertTrue(all(guarded["cut_rows"][i] == arms["ASRF"]["cut_rows"][i] for i in at))

    def test_reject_incompatible_evaluation(self):
        f = self.forecast
        with self.assertRaisesRegex(ValueError, "Fixture grid"):
            w.evaluate(f, w.reference()[:-1])
        with self.assertRaisesRegex(ValueError, "Expected U0"):
            w.evaluate(f, np.zeros(len(f.md), dtype=int))
        with self.assertRaisesRegex(ValueError, "frozen"):
            w.evaluate(w.Forecast(f.md, {"ASRF": f.paths["ASRF"].copy()}, {}), w.reference())
        with self.assertRaisesRegex(ValueError, "unique"):
            w.lengths(np.arange(5), np.array([1, 1, 2, 1, 1]))
