"""Tests contain invented inputs only; run with python -B -m unittest -v."""
from dataclasses import replace
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import synthetic_rehearsal as s


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.queries = s.fixtures()
        self.sites = tuple(x for q in self.queries for x in s.build_sites(q))

    def simple_site(self):
        q = s.SyntheticQuery("SYNTH-TIE", "SYNTH-GEO", 31,
                             tuple(F(i, 10) for i in range(12)), (0,)*5+(1,)*7)
        return s.Site(q, 5, (0, 1), (4, 5, 6), tuple(range(1, 12)), (0, 12))

    def test_roster_no_pseudoreplication_and_no_axis_drift(self):
        first, rest = self.queries[0], self.queries[1:]
        for queries in ((), rest, self.queries+(first,), (replace(first, seed=31.0),)+rest,
                        (replace(first, geo="SYNTH-OTHER"),)+rest,
                        (replace(first, md=tuple(d+1 for d in first.md)),)+rest):
            with self.assertRaises(ValueError):
                s.roster_selection(queries)
        bank, a, x = s.roster_selection(reversed(self.queries))
        _, b, y = s.roster_selection(self.queries)
        self.assertEqual((a, x), (b, y))
        self.assertEqual(len(bank), 15)

    def test_integration_across_both_gap_types(self):
        # Three small sections, separated by an execution gap and a physical gap.
        md = [F(0)]
        for i in range(1, 48):
            md.append(md[-1] + (F("0.2") if i==16 else F("0.51") if i==32 else F("0.1")))
        path = tuple((i//4)%4 for i in range(48))
        q = s.SyntheticQuery("SYNTH-GAPS", "SYNTH-GEO", 31, tuple(md), path)
        sites = s.build_sites(q)
        by = {x.origin:x for x in sites}
        self.assertEqual([x.origin for x in sites if len(x.legal)>1], [8,24,40])
        self.assertEqual(by[16].legal, (16,))
        self.assertNotIn(32, by)
        for i in (8,24,40):
            self.assertTrue(all(r//16==i//16 for r in by[i].legal))
            self.assertTrue(all(by[i].physical_run[0] < r < by[i].physical_run[1] for r in by[i].support))
        result = s.reconstruct(q, sites, {8:9,24:23,40:41})
        self.assertEqual([i for i,(a,b) in enumerate(zip(path,result)) if a!=b], [8,23,40])
        with self.assertRaises(ValueError):
            s.reconstruct(q, sites, {8:24})
        with self.assertRaises(ValueError):
            s.reconstruct(q, sites, {16:17})

    def test_exact_quota_and_tiny_strata(self):
        self.assertEqual([s.quota(n) for n in range(7)], [0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(s.quota(1, F(1, 2)), 1)
        self.assertEqual(s.quota(3, F(1, 2)), 2)
        self.assertEqual(s.quota(10**30+2), (10**30+3)//3)
        for bad in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                s.quota(bad)

    def test_canonical_key_and_order_independence(self):
        selected, ledger = s.select_sites(self.sites)
        other, other_ledger = s.select_sites(tuple(reversed(self.sites)))
        self.assertEqual(selected, other)
        self.assertEqual(ledger, other_ledger)
        self.assertEqual(len(selected), 3)
        self.assertEqual(s.canonical([s.PROTOCOL, "SYNTH-A", 31, 10, "SYNTH-GEO-1", [1, 2]]),
                         b'["CAGEO-P203-PLAN-v1","SYNTH-A",31,10,"SYNTH-GEO-1",[1,2]]')
        self.assertEqual(hashlib.sha256(s.canonical(selected[0].key)).hexdigest(),
                         hashlib.sha256(s.canonical(other[0].key)).hexdigest())
        with self.assertRaises(ValueError):
            s.select_sites(self.sites+self.sites[:1])

    def test_hash_collision_uses_complete_canonical_key(self):
        class Collision:
            def digest(self):
                return bytes(32)
        with patch.object(s.hashlib, "sha256", return_value=Collision()):
            selected, _ = s.select_sites(self.sites)
        self.assertEqual({x.query.anonymous_id for x in selected}, {"SYNTH-A"})

    def test_native_irregular_depth_and_complete_support(self):
        q = self.queries[0]
        self.assertGreater(len(set(b-a for a, b in zip(q.md, q.md[1:]))), 1)
        self.assertTrue(any((d-q.md[0])/F("0.125") % 1 for d in q.md))
        site = next(x for x in self.sites if len(x.legal)>1)
        self.assertTrue(set(site.support)-set(site.legal))
        self.assertIn(site.origin, site.support)
        with self.assertRaises(ValueError):
            s.validate_site(replace(site, support=site.legal))
        with self.assertRaises(ValueError):
            s.build_sites(replace(q, md=(q.md[0],)*len(q.md)))

    def test_closed_window_full_support_origin_and_null(self):
        site = self.simple_site()
        p = tuple(F("0.4") if r == 5 else F("0.5") if r == 11 else F(0) for r in site.support)
        evidence = s.Evidence(p, F("0.1"), (F(1),)*11, (F(0),)*11)
        row, scores = s.readout(site, evidence, "WIN")
        self.assertEqual(row, 6)
        self.assertEqual(scores, {4: F("0.4"), 6: F("0.9")})
        # Row 11 is outside legal actions, exactly +0.50 from action 6.
        self.assertEqual(site.query.md[11]-site.query.md[6], F("0.50"))
        self.assertEqual(s.readout(site, evidence, "BOX")[1][6], F(1))
        self.assertEqual(s.readout(site, evidence, "MAP")[0], 4)

    def test_ties_displacement_then_native_row_no_origin(self):
        site = self.simple_site()
        p = tuple(F(1, 11) for _ in site.support)
        e = s.Evidence(p, F(0), p, p)
        for arm in ("MAP", "HIT"):
            self.assertEqual(s.readout(site, e, arm)[0], 4)
        # Equal score: row 6 is nearer than row 3; no MD-distance tie rule.
        site = replace(site, legal=(3, 5, 6))
        self.assertEqual(s.readout(site, e, "MAP")[0], 6)

    def test_query_only_selection_and_no_backfill_after_failure(self):
        selected, _ = s.select_sites(self.sites)
        site = selected[0]
        sites = s.build_sites(site.query)
        result = s.attempt_arm(site.query, sites, [site], {}, "WIN")
        self.assertEqual(result["status"], "failed_not_confirmable")
        self.assertIsNone(result["path"])
        self.assertTrue(result["no_backfill"])
        self.assertEqual(result["selected_origins"], [site.origin])
        self.assertEqual(s.select_sites(self.sites)[0], selected)
        e = s.fixture_evidence(site)
        e = replace(e, boundary=(F(0),)*len(site.support))
        self.assertEqual(s.attempt_arm(site.query, sites, [site], {site.origin:e}, "BOX")["status"],
                         "failed_not_confirmable")
        self.assertEqual(s.attempt_arm(site.query, sites, [site], {site.origin:e}, "MAP")["status"],
                         "synthetic_valid")

    def test_no_eligible_wells_retained_and_all_arms_share_sites(self):
        result = s.example()
        self.assertEqual(result["retained_well_seeds"], 15)
        self.assertEqual(sum(r["eligible"] for r in result["well_seeds"]), 12)
        self.assertEqual(result["selected_sites_shared_by_all_arms"], 3)
        self.assertTrue(any(g["eligible"] == 1 and g["quota"] == 0 for g in result["groups"]))
        empty = [r for r in result["well_seeds"] if r["anonymous_id"] == "SYNTH-EMPTY"]
        self.assertEqual(len(empty), 3)
        for record in result["well_seeds"]:
            self.assertEqual({p["moves"] for p in record["paths"].values()}, {record["selected"]})
            if record["eligible"] == 0:
                self.assertEqual(len({p["sha256"] for p in record["paths"].values()}), 1)

    def test_frozen_geometry_identity_order_and_signature(self):
        site = next(x for x in self.sites if len(x.legal)>1)
        sites = s.build_sites(site.query)
        row = next(r for r in site.legal if r != site.origin)
        path = s.reconstruct(site.query, sites, {site.origin:row})
        self.assertEqual(s.signature(path), s.signature(site.query.baseline))
        for replacement in ({site.origin:site.origin}, {site.origin:0}, {999:row}):
            with self.assertRaises(ValueError):
                s.reconstruct(site.query, sites, replacement)
        with self.assertRaises(ValueError):
            s.reconstruct(site.query, tuple(reversed(sites)), {})
        with self.assertRaises(ValueError):
            s.reconstruct(site.query, (replace(sites[0], pair=(6, 7)),)+sites[1:], {})

    def test_protected_actions_gap_boundary_and_seed_guard(self):
        for q in self.queries:
            sites = s.build_sites(q)
            if sites:
                self.assertEqual(sites[0].legal, (sites[0].origin,))
                self.assertEqual(sites[-1].legal, (sites[-1].origin,))
        q = self.queries[0]
        with self.assertRaises(ValueError):
            s.build_sites(replace(q, seed=999))
        with self.assertRaises(ValueError):
            s.build_sites(replace(q, anonymous_id="actual-well"))
        # Exact execution discontinuity: first 0.1875 accepted, 0.1876 splits.
        self.assertEqual(s.runs((F(0),F("0.1875"),F("0.3751")), F("0.1875")), ((0,2),(2,3)))

    def test_native_radius_midpoint_tie_and_protected_pair(self):
        q = s.SyntheticQuery("SYNTH-RADIUS", "SYNTH-GEO", 31,
                             tuple(F(i,10) for i in range(130)),
                             (0,)*10+(1,)*50+(2,)*50+(3,)*20)
        centre = s.build_sites(q)[1]
        self.assertEqual((centre.legal[0], centre.legal[-1]), (40,80))
        self.assertEqual((centre.support[0], centre.support[-1]), (35,85))
        q = replace(q, md=tuple(F(i,10) for i in range(40)),
                    baseline=(0,)*10+(1,)*10+(2,)*10+(3,)*10)
        centre = s.build_sites(q)[1]
        self.assertEqual((centre.legal[0], centre.legal[-1]), (15,24))
        protected = replace(q, baseline=(0,)*10+(14,)*10+(15,)*10+(3,)*10)
        self.assertEqual(s.build_sites(protected)[1].legal, (20,))
        mutated = replace(centre, legal=(16,)+centre.legal[1:])
        with self.assertRaises(ValueError):
            s.select_sites((mutated,))

    def test_cli_rejects_external_records(self):
        result = subprocess.run([sys.executable, "-B", str(Path(s.__file__)), "fictional-input.json"],
                                capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No file/data arguments accepted", result.stderr)

    def test_example_matches_deterministic_machine_readable_artifact(self):
        saved = json.loads(Path(__file__).with_name("example_result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, s.example())


if __name__ == "__main__":
    unittest.main()
