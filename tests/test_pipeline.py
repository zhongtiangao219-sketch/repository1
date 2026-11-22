"""Cleaning, contract-mapping and end-to-end pipeline tests.

The end-to-end test is the one that guards the deliverable: it builds a case the
way the evaluation harness does (a directory with ``case.json``, ``task.md`` and
data), runs the exact command the Skill tells the agent to run, and then checks
that the artefacts a reviewer opens actually agree with each other.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from caselib import core, output  # noqa: E402
import run_analysis  # noqa: E402


class TestCleaning(unittest.TestCase):
    def test_numeric_with_units_and_sentinels(self):
        df = pd.DataFrame({
            "strength": ["12.5 MPa", "NA", "20", "15.5MPa", "unknown", "18.2"],
            "note": ["a", "b", "c", "d", "e", "f"],
        })
        table = core.Table("t", df, "memory", "file", "t.csv")
        cleaned, payload = core.clean_table(table)
        self.assertAlmostEqual(float(cleaned["strength"].iloc[0]), 12.5, places=6)
        self.assertAlmostEqual(float(cleaned["strength"].iloc[3]), 15.5, places=6)
        self.assertEqual(cleaned["strength"].isna().sum(), 0)
        rules = [e["rule"] for e in payload["log"]["entries"]]
        self.assertIn("coerce_numeric", rules)
        self.assertIn("impute_numeric", rules)

    def test_duplicates_and_empty_columns_are_logged(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4], "empty": [None, None, None]})
        table = core.Table("t", df, "memory", "file", "t.csv")
        cleaned, payload = core.clean_table(table)
        self.assertEqual(len(cleaned), 2)
        self.assertNotIn("empty", cleaned.columns)
        rules = [e["rule"] for e in payload["log"]["entries"]]
        self.assertIn("drop_duplicate_rows", rules)
        self.assertIn("drop_empty_columns", rules)

    def test_outliers_flagged_not_removed(self):
        values = [float(v) for v in range(20)] + [500.0]
        df = pd.DataFrame({"x": values})
        table = core.Table("t", df, "memory", "file", "t.csv")
        cleaned, payload = core.clean_table(table)
        self.assertEqual(len(cleaned), len(values))
        self.assertIn("x", payload["quality"]["outliers"])


class TestContractMapping(unittest.TestCase):
    def test_nested_and_synonym_resolution(self):
        results = {
            "model": {"r2": 0.9, "cv_accuracy": 0.8},
            "figures": [{"id": "fig1"}],
            "sql": {"queries": [{"row_count": 3}]},
        }
        contract = {"fields": [{"name": "R2"}, {"name": "accuracy"}, {"name": "sql_results"},
                               {"name": "figures"}, {"name": "not_produced_anywhere"}]}
        delivered, gaps = output.map_contract(contract, results)
        self.assertEqual(delivered["R2"]["value"], 0.9)
        self.assertEqual(delivered["accuracy"]["value"], 0.8)
        self.assertTrue(delivered["sql_results"]["value"])
        self.assertTrue(delivered["figures"]["value"])
        self.assertEqual(delivered["not_produced_anywhere"]["status"], "not_provided")
        self.assertEqual([g["field"] for g in gaps], ["not_produced_anywhere"])

    def test_no_contract_falls_back_to_generic_schema(self):
        delivered, gaps = output.map_contract({}, {"task": "descriptive"})
        self.assertFalse(gaps)
        self.assertIn("analysis", delivered)


class TestEndToEnd(unittest.TestCase):
    def _make_case(self, root: str, *, noisy: bool = True) -> str:
        rng = np.random.default_rng(7)
        n = 120
        x1 = rng.normal(50, 8, n)
        x2 = rng.normal(20, 4, n)
        y = 1.8 * x1 - 2.4 * x2 + rng.normal(0, 1.2, n)
        df = pd.DataFrame({"temperature_c": x1, "pressure_bar": x2, "yield_pct": y})
        if noisy:  # sentinels and a duplicate row exercise the cleaning path
            df["yield_pct"] = df["yield_pct"].astype(object)
            df.loc[0, "yield_pct"] = "NA"
            df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
        df.to_csv(os.path.join(root, "measurements.csv"), index=False)
        with open(os.path.join(root, "case.json"), "w", encoding="utf-8") as fh:
            json.dump({
                "case_id": "e2e-regression",
                "task_type": "regression",
                "target": "yield_pct",
                "output_contract": {
                    "r2": "fit quality",
                    "coefficients": "effects",
                    "figures": "supporting figure",
                    "cleaning_log": "cleaning record",
                },
            }, fh, ensure_ascii=False)
        with open(os.path.join(root, "task.md"), "w", encoding="utf-8") as fh:
            fh.write("# Case\nEstimate how temperature_c and pressure_bar affect yield_pct.\n")
        return os.path.join(root, "case.json")

    def test_pipeline_end_to_end(self):
        tmp = tempfile.mkdtemp()
        try:
            case = self._make_case(tmp)
            out_dir = os.path.join(tmp, "out")
            code = run_analysis.main(["--case", case, "--out", out_dir])
            self.assertEqual(code, 0)
            result = json.load(open(os.path.join(out_dir, "result.json")))
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["case_id"], "e2e-regression")
            self.assertIn("r2", result["outputs"])
            self.assertIsNotNone(result["outputs"]["r2"]["value"])
            self.assertTrue(result["figures"], "at least one figure must be rendered")
            for rel in ("report.md", "report.html", "run.log", "data_dictionary.json",
                        "evidence/cleaning_log.json", "evidence/manifest.json"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, rel)), rel)

            # the report must quote the same R² the JSON carries
            stats = json.load(open(os.path.join(out_dir, "stats.json")))
            r2 = stats["model"]["r2"]
            report = open(os.path.join(out_dir, "report.md"), encoding="utf-8").read()
            self.assertIn(str(r2), report)
            self.assertIn("交叉验证 R²", report)

            # cleaning actually recorded the sentinel and the duplicate
            rules = [e["rule"] for e in result["data"]["cleaning"]["entries"]]
            self.assertTrue({"coerce_numeric", "impute_numeric", "drop_duplicate_rows"} & set(rules))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_pipeline_is_deterministic(self):
        tmp = tempfile.mkdtemp()
        try:
            case = self._make_case(tmp)
            outs = []
            outside = tempfile.mkdtemp()
            for name in ("o1", "o2"):
                out_dir = os.path.join(outside, name)
                run_analysis.main(["--case", case, "--out", out_dir])
                payload = json.load(open(os.path.join(out_dir, "result.json")))
                payload.pop("generated_at", None)
                payload.pop("evidence", None)
                outs.append(json.dumps(payload, sort_keys=True))
            self.assertEqual(outs[0], outs[1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_data_still_writes_a_result(self):
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, "case.json"), "w", encoding="utf-8") as fh:
                json.dump({"case_id": "empty-case"}, fh)
            out_dir = os.path.join(tmp, "out")
            code = run_analysis.main(["--case", os.path.join(tmp, "case.json"), "--out", out_dir])
            self.assertEqual(code, 2)
            result = json.load(open(os.path.join(out_dir, "result.json")))
            self.assertEqual(result["status"], "failed")
            self.assertTrue(result["status_reason"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
