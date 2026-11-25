#!/usr/bin/env python3
"""Pre-submission checks that mirror the platform's format rules.

The platform runs a format pre-check before the sandbox evaluation: every file in
the submission must be valid UTF-8 text, at most 50 text files, at most 500 KB
each and 2 MB total, with no symlinks. A single binary file fails the whole
submission before it is graded, so this script exists to catch that locally.

Usage:
    python3 scripts/preflight_text.py                       # checks the package root
    python3 scripts/preflight_text.py --dir /path/to/outputs  # checks a bundle staging dir

Exit code 0 means every file passed; 1 means at least one rule was violated.
"""

from __future__ import annotations

import argparse
import os
import sys

MAX_FILES = 50
MAX_FILE_BYTES = 500 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".pytest_cache"}


def collect(root: str) -> list[str]:
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in sorted(filenames):
            files.append(os.path.join(dirpath, name))
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a directory against the submission format rules.")
    parser.add_argument("--dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="directory to check (default: this package's root)")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.dir)
    files = collect(root)
    problems: list[str] = []
    total = 0

    if not files:
        print(f"FAIL no files under {root}")
        return 1
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files exceeds the limit of {MAX_FILES}")

    for path in files:
        rel = os.path.relpath(path, root)
        if os.path.islink(path):
            problems.append(f"symlink not allowed: {rel}")
            continue
        size = os.path.getsize(path)
        total += size
        if size > MAX_FILE_BYTES:
            problems.append(f"{rel}: {size} bytes exceeds {MAX_FILE_BYTES} per-file limit")
        try:
            with open(path, "rb") as fh:
                fh.read().decode("utf-8")
        except UnicodeDecodeError as exc:
            problems.append(f"{rel}: not valid UTF-8 ({exc.reason} at byte {exc.start}) — the platform pre-check fails on this")

    if total > MAX_TOTAL_BYTES:
        problems.append(f"total {total} bytes exceeds {MAX_TOTAL_BYTES}")

    print(f"checked {len(files)} files, {total} bytes ({total / 1024:.0f} KB) under {root}")
    if problems:
        print(f"FAIL {len(problems)} problem(s):")
        for item in problems:
            print(f"  - {item}")
        print("hint: generate binary artefacts at run time (see examples/case-c-iris-groups-sql/build_db.py)")
        return 1
    print("OK every file is UTF-8 text, within the file-count and size limits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
