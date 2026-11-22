"""Reference-value tests for the dependency-free statistics core.

These are the tests that matter most: if a p-value or a rank statistic drifts,
every downstream conclusion in a report drifts with it. Expected values come
from standard tables (and were cross-checked against ``scipy.stats`` on a
machine where it was importable).
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from caselib import dist as D  # noqa: E402


class TestTails(unittest.TestCase):
    def test_t_upper_tail(self):
        self.assertAlmostEqual(D.t_sf(2.0, 10), 0.036694, places=5)
        self.assertAlmostEqual(D.t_sf(0.0, 5), 0.5, places=9)

    def test_t_two_sided_symmetry(self):
        self.assertAlmostEqual(D.t_two_sided(-2.0, 10), D.t_two_sided(2.0, 10), places=9)

    def test_f_upper_tail(self):
        # pf(4, 2, 20, lower.tail = FALSE) = 0.034574
        self.assertAlmostEqual(D.f_sf(4.0, 2, 20), 0.034574, places=5)

    def test_chi2_upper_tail(self):
        self.assertAlmostEqual(D.chi2_sf(3.841, 1), 0.05, places=3)
        self.assertAlmostEqual(D.chi2_sf(0.0, 3), 1.0, places=12)

    def test_normal(self):
        self.assertAlmostEqual(D.normal_two_sided(1.959964), 0.05, places=5)

    def test_no_nan_for_degenerate_input(self):
        self.assertTrue(math.isfinite(D.t_sf(1.0, 1.0)))
        self.assertTrue(math.isnan(D.t_sf(1.0, 0)))


class TestTests(unittest.TestCase):
    def test_pearson_known_pair(self):
        res = D.pearson([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        self.assertAlmostEqual(res["r"], 0.774597, places=5)
        self.assertAlmostEqual(res["p_value"], 0.1240, places=4)
        self.assertAlmostEqual(res["r_squared"], 0.6, places=6)

    def test_welch_known(self):
        res = D.welch_ttest([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(res["t"], -3.674234, places=5)
        self.assertAlmostEqual(res["df"], 4.0, places=6)
        self.assertAlmostEqual(res["p_value"], 0.021311, places=5)

    def test_anova_known(self):
        res = D.anova_oneway([("a", np.array([1.0, 2, 3])), ("b", np.array([4.0, 5, 6])), ("c", np.array([7.0, 8, 9]))])
        self.assertAlmostEqual(res["F"], 27.0, places=6)
        self.assertEqual(res["df"], [2, 6])
        self.assertLess(res["p_value"], 0.01)
        self.assertAlmostEqual(res["eta_squared"], 0.9, places=6)

    def test_chi2_independence_known(self):
        res = D.chi2_independence(np.array([[10, 20], [30, 40]]))
        self.assertAlmostEqual(res["statistic"], 0.793651, places=5)
        self.assertAlmostEqual(res["p_value"], 0.373, places=3)

    def test_mann_whitney_direction(self):
        high_vs_low = D.mann_whitney([10, 11, 12, 13], [1, 2, 3, 4])
        self.assertGreater(high_vs_low["z"], 0)
        self.assertAlmostEqual(high_vs_low["p_value"], D.mann_whitney([1, 2, 3, 4], [10, 11, 12, 13])["p_value"], places=6)

    def test_auc_perfect_separation(self):
        self.assertAlmostEqual(D.auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])), 1.0, places=9)
        self.assertAlmostEqual(D.auc_score(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])), 0.0, places=9)

    def test_jarque_bera_flags_skew(self):
        normal_like = np.random.default_rng(0).normal(size=2000)
        skewed = np.random.default_rng(0).exponential(size=2000)
        self.assertGreater(D.jarque_bera(normal_like)["p_value"], 0.01)
        self.assertLess(D.jarque_bera(skewed)["p_value"], 1e-6)

    def test_cohen_d_sign(self):
        self.assertAlmostEqual(D.cohen_d([3, 4, 5], [1, 2, 3]), 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
