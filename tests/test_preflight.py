"""Tests for the pre-submission format check.

The platform rejects a whole submission when one file is not valid UTF-8 text, so
this check is load-bearing rather than cosmetic: a regression here would silently
ship a bundle that never reaches evaluation.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import preflight_text  # noqa: E402


class TestPreflight(unittest.TestCase):
    def test_text_only_directory_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "SKILL.md"), "w", encoding="utf-8") as fh:
                fh.write("# 标题\n内容\n")
            self.assertEqual(preflight_text.main(["--dir", tmp]), 0)

    def test_binary_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "SKILL.md"), "w", encoding="utf-8") as fh:
                fh.write("# 标题\n")
            with open(os.path.join(tmp, "iris.db"), "wb") as fh:
                fh.write(b"SQLite format 3\x00\xff\xfe\x00binary")
            self.assertEqual(preflight_text.main(["--dir", tmp]), 1)

    def test_symlink_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "real.md")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write("text\n")
            os.symlink(target, os.path.join(tmp, "link.md"))
            self.assertEqual(preflight_text.main(["--dir", tmp]), 1)


if __name__ == "__main__":
    unittest.main()
