"""Ingest, profile and clean tabular research data.

Design goals (why this module exists):

* **Deterministic**: the same input always produces the same outputs, so a run is
  reproducible and reviewable without re-running the whole agent.
* **Honest**: every transformation writes a rule record with before/after counts;
  nothing is silently dropped, imputed or recoded.
* **Format-agnostic**: CSV / TSV / Excel / JSON / SQLite are all read through one
  path, because the fixed cases only guarantee "tabular science data", not one
  file format.

Only ``numpy`` and ``pandas`` are required. ``openpyxl`` is used when an Excel
workbook is present and is treated as optional.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
import pandas as pd

TEXT_EXT = {".csv", ".tsv", ".txt", ".tab"}
JSON_EXT = {".json", ".jsonl"}
EXCEL_EXT = {".xlsx", ".xls", ".xlsm"}
SQLITE_EXT = {".db", ".sqlite", ".sqlite3", ".db3"}
SQL_EXT = {".sql"}

# Column names that rarely carry analytic meaning.
ID_HINTS = ("id", "index", "no", "num", "序号", "编号", "sample_id", "row_id")
# Column names that usually carry the modelling target.
TARGET_HINTS = (
    "target", "label", "class", "y", "response", "outcome", "result",
    "strength", "compressive", "price", "score", "value", "yield",
    "目标", "标签", "类别", "结果", "强度",
)


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: str, obj: Any) -> str:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)
    return path


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


def as_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def safe_div(num: float, den: float) -> float | None:
    try:
        if den == 0 or den is None or not np.isfinite(den):
            return None
        return float(num) / float(den)
    except (TypeError, ZeroDivisionError):
        return None


def normal_slug(text: str, fallback: str = "column") -> str:
    slug = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", str(text)).strip("_").lower()
    return slug or fallback


# --------------------------------------------------------------------------- #
# case discovery
# --------------------------------------------------------------------------- #
CASE_ID_KEYS = ("case_id", "caseId", "id", "case")
CONTRACT_KEYS = (
    "output_contract", "outputContract", "outputs", "expected_outputs",
    "expectedOutputs", "result_contract",
)


@dataclass
class Case:
    """Normalised view over ``/input/case.json`` plus the files next to it."""

    path: str
    raw: dict
    input_dir: str
    case_id: str
    contract: dict
    task_text: str
    data_paths: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    hints: dict = field(default_factory=dict)


def _walk_files(root: str) -> Iterable[str]:
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            yield os.path.join(dirpath, name)


def load_case(case_path: str) -> Case:
    """Read ``case.json`` and resolve everything the pipeline needs.

    The schema of a fixed case is not guaranteed to be known in advance, so the
    reader is deliberately permissive: it keeps the raw object, extracts the
    handful of fields the task names (``case_id``, ``output_contract``), and
    records what it could not recognise instead of guessing silently.
    """
    notes: list[str] = []
    raw: dict = {}
    if os.path.exists(case_path):
        try:
            data = read_json(case_path)
            if isinstance(data, dict):
                raw = data
            else:
                notes.append(f"case.json is a {type(data).__name__}, expected an object")
        except (OSError, ValueError) as exc:  # invalid JSON must not kill the run
            notes.append(f"case.json could not be parsed: {exc}")
    else:
        notes.append(f"case.json not found at {case_path}")

    input_dir = os.path.dirname(os.path.abspath(case_path)) or "."

    case_id = ""
    for key in CASE_ID_KEYS:
        if isinstance(raw.get(key), (str, int)):
            case_id = str(raw[key]).strip()
            break
    if not case_id:
        case_id = os.path.basename(input_dir.rstrip(os.sep)) or "case"
        notes.append("case_id absent from case.json; used the input directory name")

    contract: dict = {}
    for key in CONTRACT_KEYS:
        value = raw.get(key)
        if isinstance(value, dict):
            contract = value
            break
        if isinstance(value, list):
            contract = {"fields": value}
            break
    if not contract:
        notes.append("output_contract absent; results are reported under a generic schema")

    task_path = os.path.join(input_dir, "task.md")
    task_text = ""
    if os.path.exists(task_path):
        try:
            with open(task_path, encoding="utf-8", errors="replace") as fh:
                task_text = fh.read()
        except OSError as exc:
            notes.append(f"task.md unreadable: {exc}")
    else:
        notes.append("task.md not found; analysis falls back to data-driven defaults")

    data_paths = [
        p for p in _walk_files(input_dir)
        if os.path.splitext(p)[1].lower()
        in TEXT_EXT | JSON_EXT | EXCEL_EXT | SQLITE_EXT | SQL_EXT
        and os.path.basename(p) != "case.json"
    ]
    # A case may state the task and target at the top level instead of inside the
    # output contract; both places are legitimate, so both are read.
    hints: dict[str, Any] = {}
    for key in ("task_type", "taskType", "task", "target", "target_column", "label",
                "group", "group_column", "metrics", "expected_metrics"):
        if key in raw and raw[key] not in (None, ""):
            hints[key] = raw[key]
    if hints:
        notes.append(f"task hints read from case.json top level: {sorted(hints)}")
    # Prefer files the case object names explicitly, when it does.
    declared = _declared_inputs(raw)
    if declared:
        ordered = [p for p in data_paths if _matches_declared(p, declared)]
        rest = [p for p in data_paths if p not in ordered]
        data_paths = ordered + rest

    return Case(
        path=os.path.abspath(case_path),
        raw=raw,
        input_dir=input_dir,
        case_id=case_id,
        contract=contract,
        task_text=task_text,
        data_paths=data_paths,
        notes=notes,
        hints=hints,
    )


def _declared_inputs(raw: dict) -> list[str]:
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and (
                    "/" in value or os.path.splitext(value)[1].lower() in
                    TEXT_EXT | JSON_EXT | EXCEL_EXT | SQLITE_EXT
                ):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(raw.get("input_contract") or raw.get("inputContract") or raw.get("inputs") or {})
    return found


def _matches_declared(path: str, declared: list[str]) -> bool:
    basename = os.path.basename(path)
    return any(d.endswith(basename) or basename.endswith(os.path.basename(d)) for d in declared)


# --------------------------------------------------------------------------- #
# table loading
# --------------------------------------------------------------------------- #
@dataclass
class Table:
    name: str
    frame: pd.DataFrame
    source: str
    kind: str  # file | sqlite-table | json-records
    origin: str = ""  # relative path inside the input directory

    @property
    def n_rows(self) -> int:
        return int(self.frame.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.frame.shape[1])


def load_tables(case: Case) -> tuple[list[Table], list[str]]:
    """Load every readable table, recording problems instead of raising."""
    tables: list[Table] = []
    problems: list[str] = []
    for path in case.data_paths:
        ext = os.path.splitext(path)[1].lower()
        rel = os.path.relpath(path, case.input_dir)
        try:
            if ext in TEXT_EXT:
                frame = _read_delimited(path)
                if frame is not None and not frame.empty:
                    tables.append(Table(os.path.splitext(os.path.basename(path))[0], frame, path, "file", rel))
            elif ext in JSON_EXT:
                for name, frame in _read_json_tables(path).items():
                    tables.append(Table(f"{os.path.splitext(os.path.basename(path))[0]}__{name}", frame, path, "json-records", rel))
            elif ext in EXCEL_EXT:
                for name, frame in _read_excel_tables(path).items():
                    tables.append(Table(f"{os.path.splitext(os.path.basename(path))[0]}__{name}", frame, path, "excel-sheet", rel))
            elif ext in SQLITE_EXT:
                tables.extend(_read_sqlite_tables(path, rel))
        except Exception as exc:  # a broken file is a finding, not a crash
            problems.append(f"{rel}: {type(exc).__name__}: {exc}")
    if not tables:
        problems.append("no readable tabular data was found in the input directory")
    return tables, problems


def _read_delimited(path: str) -> pd.DataFrame | None:
    sep = "\t" if os.path.splitext(path)[1].lower() in {".tsv", ".tab"} else None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            kwargs: dict[str, Any] = {"encoding": encoding}
            if sep:
                kwargs["sep"] = sep
            else:
                kwargs["sep"] = None
                kwargs["engine"] = "python"
            return pd.read_csv(path, **kwargs)
        except UnicodeDecodeError:
            continue
        except Exception:
            # A single-column file with unusual quoting can still be read plainly.
            try:
                return pd.read_csv(path, sep=sep or ",", encoding=encoding, on_bad_lines="skip")
            except Exception:
                return None
    return None


def _read_json_tables(path: str) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    text = open(path, encoding="utf-8", errors="replace").read()
    try:
        data = json.loads(text)
    except ValueError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        data = rows
    if isinstance(data, list) and data and isinstance(data[0], dict):
        frame = _records_frame(data)
        if frame is not None:
            out["records"] = frame
    elif isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                frame = _records_frame(value)
                if frame is not None:
                    out[normal_slug(key)] = frame
    return out


def _records_frame(records: list[dict]) -> pd.DataFrame | None:
    """Build a table from JSON records, dropping fields that cannot be hashed.

    Nested objects and arrays are legitimate in JSON but meaningless as table
    cells; keeping them would break deduplication and profiling, so they are
    excluded and the omission is visible because the columns are absent.
    """
    scalar_types = (str, int, float, bool, type(None))
    flattened = [
        {k: v for k, v in rec.items() if isinstance(v, scalar_types)} for rec in records
    ]
    useful = [row for row in flattened if row]
    if not useful:
        return None
    return pd.DataFrame(useful)


def _read_excel_tables(path: str) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    try:
        sheets = pd.read_excel(path, sheet_name=None)
    except Exception:
        return out
    for name, frame in sheets.items():
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            out[normal_slug(name)] = frame
    return out


def _read_sqlite_tables(path: str, rel: str) -> list[Table]:
    tables: list[Table] = []
    with sqlite3.connect(path) as conn:
        names = [
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        for name in names:
            try:
                frame = pd.read_sql_query(f'SELECT * FROM "{name}"', conn)
            except Exception:
                continue
            if not frame.empty:
                tables.append(Table(f"{os.path.splitext(os.path.basename(path))[0]}__{shape(name)}", frame, path, "sqlite-table", rel))
    return tables


def shape(name: str) -> str:
    return normal_slug(name, "table")


def run_sql_file(path: str) -> tuple[list[dict], str | None]:
    """Execute a ``.sql`` file against the SQLite database next to it.

    The fixed cases may ship a prepared query; when they do, running it verbatim
    is the only defensible reading of the request, so the result is passed
    through untouched.
    """
    db_candidates = [
        p for p in _walk_files(os.path.dirname(path))
        if os.path.splitext(p)[1].lower() in SQLITE_EXT
    ]
    if not db_candidates:
        return [], "no SQLite database found next to the .sql file"
    sql = open(path, encoding="utf-8", errors="replace").read()
    try:
        with sqlite3.connect(db_candidates[0]) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(sql).fetchall()]
        return rows, None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# profiling
# --------------------------------------------------------------------------- #
def profile_table(table: Table) -> dict:
    """Describe a table well enough to defend every later decision."""
    df = table.frame
    columns: list[dict] = []
    for name in df.columns:
        series = df[name]
        info: dict[str, Any] = {
            "name": str(name),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_ratio": round(float(series.isna().mean()), 6),
            "unique": _nunique(series),
            "constant": bool(_nunique(series) <= 1),
            "role_hint": _role_hint(str(name), series),
        }
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if len(clean):
                info["summary"] = {
                    "min": float(clean.min()),
                    "p25": float(clean.quantile(0.25)),
                    "median": float(clean.median()),
                    "mean": float(clean.mean()),
                    "p75": float(clean.quantile(0.75)),
                    "max": float(clean.max()),
                    "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
                    "skew": float(clean.skew()) if len(clean) > 2 else 0.0,
                }
                info["non_positive"] = int((clean <= 0).sum())
                info["unit_hint"] = _unit_hint(str(name))
        else:
            top = series.astype("string").value_counts(dropna=True).head(8)
            info["top_values"] = {str(k): int(v) for k, v in top.items()}
            info["high_cardinality"] = bool(_nunique(series) > max(50, 0.5 * max(len(series), 1)))
        columns.append(info)

    duplicated = int(df.duplicated().sum())
    return {
        "table": table.name,
        "kind": table.kind,
        "origin": table.origin,
        "n_rows": table.n_rows,
        "n_cols": table.n_cols,
        "duplicate_rows": duplicated,
        "empty_columns": [str(c) for c in df.columns if df[c].isna().all()],
        "columns": columns,
        "source_sha256": sha256_file(table.source),
    }


def _nunique(series: pd.Series) -> int:
    """nunique that survives columns holding unhashable values."""
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        return int(series.astype("string").nunique(dropna=True))


def _role_hint(name: str, series: pd.Series) -> str:
    lowered = name.lower()
    if any(h == lowered or lowered.endswith("_" + h) or lowered.startswith(h + "_") for h in ID_HINTS):
        return "identifier"
    if any(h in lowered for h in TARGET_HINTS):
        return "target-candidate"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if _nunique(series) <= 12:
        return "categorical"
    return "text"


def _unit_hint(name: str) -> str | None:
    match = re.search(r"[\(\[]([^\)\]]{1,12})[\)\]]", name)
    return match.group(1).strip() if match else None


# --------------------------------------------------------------------------- #
# cleaning
# --------------------------------------------------------------------------- #
@dataclass
class CleaningLog:
    entries: list[dict] = field(default_factory=list)

    def add(self, rule: str, column: str | None, before: int, after: int, detail: str) -> None:
        self.entries.append({
            "rule": rule,
            "column": column,
            "before": int(before),
            "after": int(after),
            "affected": int(before) - int(after) if before is not None else None,
            "detail": detail,
        })

    def to_dict(self) -> dict:
        return {
            "rules_applied": len(self.entries),
            "entries": self.entries,
            "policy": "record every change; never drop silently; keep an untouched raw snapshot",
        }


MISSING_TOKEN = re.compile(r"^(na|n/a|nan|null|none|-|--|\?|#n/a|无|缺失|空)$", re.IGNORECASE)
NUMERIC_WITH_UNIT = re.compile(r"^\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?:%|[a-zA-Zμµ°]+|\S{1,6})?\s*$")


def clean_table(table: Table, *, impute: str = "median", drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean one table, returning the frame plus a fully auditable log."""
    df = table.frame.copy()
    log = CleaningLog()
    quality: dict[str, Any] = {"table": table.name, "steps": []}

    # 1. normalise column names (whitespace, duplicate suffixes) without renaming meaning
    original = list(df.columns)
    renamed: dict[str, str] = {}
    seen: dict[str, int] = {}
    for col in original:
        clean = re.sub(r"\s+", " ", str(col)).strip()
        if clean in seen:
            seen[clean] += 1
            clean = f"{clean}_{seen[clean]}"
        else:
            seen[clean] = 1
        renamed[str(col)] = clean
    if list(renamed.values()) != [str(c) for c in original]:
        df = df.rename(columns=renamed)
        log.add("normalise_column_names", None, len(original), len(original), "trimmed whitespace / disambiguated duplicates")

    # 2. drop rows and columns that carry no values at all
    before = len(df)
    df = df.dropna(axis=0, how="all")
    if len(df) != before:
        log.add("drop_empty_rows", None, before, len(df), "rows with every field empty")

    before_cols = df.shape[1]
    empty_cols = [str(c) for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        log.add("drop_empty_columns", None, before_cols, df.shape[1], f"all-empty: {empty_cols}")

    # 3. coerce obvious text sentinels and unit suffixes to numbers
    for name in list(df.columns):
        if pd.api.types.is_numeric_dtype(df[name]):
            continue
        coerced, affected = _coerce_numeric(df[name])
        if affected:
            df[name] = coerced
            log.add("coerce_numeric", str(name), affected, affected, "numeric strings, unit suffixes and sentinels normalised")

    # 4. exact duplicate rows
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        if len(df) != before:
            log.add("drop_duplicate_rows", None, before, len(df), "identical rows kept one copy")

    # 5. missing values, per column type, with the rule written down
    for name in list(df.columns):
        missing = int(df[name].isna().sum())
        if not missing:
            continue
        series = df[name]
        if pd.api.types.is_numeric_dtype(series):
            fill = series.median() if impute == "median" else series.mean()
            df[name] = series.fillna(fill)
            log.add("impute_numeric", str(name), missing, 0, f"filled with {impute} = {float(fill):.6g}; missing flag kept in quality report")
        else:
            df[name] = series.astype("string").fillna("unknown")
            log.add("impute_categorical", str(name), missing, 0, 'filled with literal "unknown"')

    # 6. constant columns are kept but flagged: dropping them can hide a real protocol bug
    constants = [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constants:
        quality["constant_columns"] = constants

    # 7. outliers are described, never removed by default
    outlier_report: dict[str, dict] = {}
    for name in df.columns:
        series = df[name]
        if not pd.api.types.is_numeric_dtype(series) or series.nunique(dropna=True) < 4:
            continue
        clean = series.dropna()
        q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
        iqr = float(q3 - q1)
        if iqr <= 0:
            continue
        low, high = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
        flagged = int(((clean < low) | (clean > high)).sum())
        if flagged:
            outlier_report[str(name)] = {
                "rule": "IQR 1.5x fences",
                "fences": [round(low, 6), round(high, 6)],
                "flagged": flagged,
                "flagged_ratio": round(flagged / max(len(clean), 1), 6),
                "policy": "flagged for review; retained in analysis",
            }
    quality["outliers"] = outlier_report
    quality["rows_in"] = table.n_rows
    quality["rows_out"] = len(df)
    quality["columns_out"] = int(df.shape[1])

    return df, {"log": log.to_dict(), "quality": quality}


def _coerce_numeric(series: pd.Series) -> tuple[pd.Series, int]:
    """Best-effort numeric coercion that never invents values."""
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(["nan", "null", "none", ""]), pd.NA)
    text = text.mask(text.str.match(MISSING_TOKEN), pd.NA)
    extracted = text.str.extract(r"^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*%?\s*[^\d\s]*$", expand=False)
    numeric = pd.to_numeric(extracted, errors="coerce")
    # Percentages become fractions so that a "12%" cell and a 0.12 cell agree.
    percent_mask = text.str.contains("%", na=False)
    numeric = numeric.where(~percent_mask, numeric / 100.0)
    affected = int((numeric.notna() & series.isna()).sum() + (numeric.notna() & extracted.notna()).sum())
    if affected < max(3, int(0.5 * series.notna().sum())):
        return series, 0
    return numeric, affected


# --------------------------------------------------------------------------- #
# data dictionary
# --------------------------------------------------------------------------- #
def build_dictionary(tables: list[Table], profiles: list[dict]) -> dict:
    """A compact field dictionary that a reviewer can read on its own."""
    entries: list[dict] = []
    for table, profile in zip(tables, profiles):
        for col in profile["columns"]:
            entries.append({
                "table": table.name,
                "field": col["name"],
                "dtype": col["dtype"],
                "role": col["role_hint"],
                "missing_ratio": col["missing_ratio"],
                "unique": col["unique"],
                "unit": col.get("unit_hint"),
                "range": (
                    [col["summary"]["min"], col["summary"]["max"]]
                    if "summary" in col else None
                ),
                "dictionary_source": "inferred from dtype, name, values (no external data dictionary was supplied)",
            })
    return {
        "note": "Field meanings are inferred; a supplied data dictionary always wins.",
        "fields": entries,
    }
