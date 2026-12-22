"""Standard-library tests for fixed-site allocation."""
from unittest import TestCase
from unittest.mock import patch

import site_example as demo


class TestSiteSelection(TestCase):
    def setUp(self):
        self.sites = demo.catalogue()
        self.group = next(iter(demo.BUDGET))

    def test_expected_sites_and_serialization(self):
        import hashlib
        original = hashlib.sha256
        with patch("implementation.site_ranking.hashlib.sha256", wraps=original) as compute:
            self.assertEqual(demo.example()["selected"], [["SYNTH-A", 24], ["SYNTH-C", 24]])
            self.assertEqual([call.args[0] for call in compute.call_args_list],
                             [f"SYNTH-{c}|31|24|common-readout-v1".encode() for c in "ABC"])

    def test_equal_digest_uses_catalogue_index(self):
        with patch("implementation.site_ranking.hashlib.sha256") as compute:
            compute.return_value.digest.return_value = bytes(32)
            self.assertEqual(demo.choose(self.sites, demo.BUDGET), [1, 4])

    def test_zero_or_full_quota(self):
        self.assertEqual(demo.choose(self.sites, {self.group: 0}), [])
        self.assertEqual(demo.choose(self.sites, {self.group: 3}), [1, 4, 7])

    def test_bad_quota(self):
        for bad in (-1, 4, 2.0, True):
            with self.assertRaises(ValueError):
                demo.choose(self.sites, {self.group: bad})
        with self.assertRaises(ValueError):
            demo.choose(self.sites, {})

    def test_duplicate_and_invalid_menu(self):
        with self.assertRaises(ValueError):
            demo.choose(self.sites + [self.sites[1]], demo.BUDGET)
        self.sites[1]["rows"] = [24, 24]
        with self.assertRaises(ValueError):
            demo.choose(self.sites, demo.BUDGET)

    def test_outcome_and_score_blindness(self):
        for field in ("truth", "posterior", "label", "score"):
            with self.assertRaises(ValueError):
                demo.choose([dict(x, **{field: 0}) for x in self.sites], demo.BUDGET)
        self.sites[1]["well"] = "OTHER"
        with self.assertRaises(ValueError):
            demo.choose(self.sites, demo.BUDGET)
