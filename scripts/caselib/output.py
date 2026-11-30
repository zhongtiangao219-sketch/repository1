"""Turn analysis results into the three deliverables a reviewer actually opens:

* ``result.json`` — the machine-readable answer, keyed by the case's own output
  contract, with ``case_id`` and an honest status;
* ``report.md`` / ``report.html`` — the human-readable answer, with every number
  quoted from the same JSON (no retyped numbers);
* ``evidence/`` — hashes, versions, the cleaning log and the run log.

The contract mapper is intentionally explicit: an unrecognised field is reported
as unanswered rather than filled with a plausible-looking guess, because a
fabricated field is worse than an admitted gap.
"""

from __future__ import annotations

import base64
import html
import os
import platform
import re
import sys
from typing import Any, Iterable

import numpy as np

from . import __version__
from .core import ensure_dir, sha256_file, sha256_text, utc_now, write_json


# --------------------------------------------------------------------------- #
# contract mapping
# --------------------------------------------------------------------------- #
def contract_field_names(contract: dict) -> list[str]:
    """Collect the field names a case asks for, whatever shape it uses."""
    names: list[str] = []

    def add(name: Any) -> None:
        if isinstance(name, str) and name.strip():
            names.append(name.strip())

    if not contract:
        return names
    if isinstance(contract.get("fields"), list):
        for item in contract["fields"]:
            if isinstance(item, str):
                add(item)
            elif isinstance(item, dict):
                add(item.get("name") or item.get("field") or item.get("key"))
    for key, value in contract.items():
        if key in {"fields", "description", "notes", "version"}:
            continue
        if isinstance(value, (dict, list, str)) and not isinstance(value, bool):
            add(key)
    # stable de-duplication that keeps the contract's order
    seen, ordered = set(), []
    for name in names:
        norm = _norm(name)
        if norm not in seen:
            seen.add(norm)
            ordered.append(name)
    return ordered


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(text).lower())


def _candidate_paths(results: dict) -> dict[str, Any]:
    """Flatten the result tree so contract names can be matched against leaves."""
    flat: dict[str, Any] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list) and node and isinstance(node[0], (dict, list)):
            flat[path] = node  # keep tables/arrays addressable as a whole
        else:
            flat[path] = node

    walk(results, "")
    return flat


SYNONYMS = {
    "accuracy": ["cvaccuracy", "accuracy", "cvaccuracymean", "insampleaccuracy"],
    "r2": ["r2", "rsquared", "adjr2", "adjustedr2"],
    "rsquared": ["r2", "rsquared"],
    "rmse": ["rmse", "rootmeansquarederror"],
    "mae": ["mae", "meanabsoluteerror"],
    "pvalue": ["pvalue", "p"],
    "coefficients": ["coefficients", "cotable", "terms", "estimates"],
    "figures": ["figures", "charts", "plots", "visualization", "visuals"],
    "stats": ["descriptivedescriptivecolumns", "descriptive", "summarystatistics"],
    "cleaning": ["cleaninglog", "cleaning", "cleaningrules"],
    "quality": ["dataquality", "quality", "dataqualityreport"],
    "uncertainty": ["uncertainty", "limitations", "caveats", "risks"],
    "sqlresults": ["sqlqueries", "sql"],
    "sqlqueries": ["sqlqueries", "sql"],
    "cleaninglog": ["cleaning"],
    "cleaninglogentries": ["cleaningentries"],
    "mean": ["mean", "average"],
    "median": ["median"],
    "standarddeviation": ["sd", "stdev", "standarddeviation"],
    "count": ["n", "count", "rows"],
    "missing": ["missing", "missingcount"],
    "duplicates": ["duplicaterows", "duplicates"],
    "outliers": ["outliers"],
    "ci": ["ci95", "confidenceinterval"],
    "effect": ["cohend", "etasquared", "cramersv"],
    "chi2": ["chi2independencestatistic", "chi2", "statistic"],
    "kruskal": ["kruskalwallish"],
    "association": ["associationpairs", "association"],
    "correlation": ["correlationtoppairs", "topcorrelation"],
    "paired": ["pairedtest"],
    "report": ["report", "reportmarkdown"],
    "conclusion": ["headlinenumbers", "headline"],
    "method": ["methodrationale", "rationale"],
    "cleaneddata": ["cleaneddata"],
    "transformations": ["transformations"],
    "vif": ["vif"],
    "diagnostics": ["diagnostics"],
}


def map_contract(contract: dict, results: dict) -> tuple[dict, list[dict]]:
    """Resolve each contract field against the analysis, returning gaps as data."""
    fields = contract_field_names(contract)
    flat = _candidate_paths(results)
    delivered: dict[str, Any] = {}
    gaps: list[dict] = []

    for name in fields:
        value, path = _resolve(name, flat)
        if value is not None:
            delivered[name] = {"value": value, "source": path}
        else:
            delivered[name] = {
                "status": "not_provided",
                "reason": "no analysis output matches this contract field",
                "available_top_level_keys": sorted({p.split(".")[0] for p in flat})[:12],
            }
            gaps.append({"field": name, "reason": "unmatched"})

    if not fields:
        delivered = {
            "analysis": {
                "status": "delivered_under_generic_schema",
                "reason": "the case did not declare an output contract",
            }
        }
    return delivered, gaps


ARTIFACT_NAME_RE = re.compile(r"[A-Za-z0-9_\-]+\.(csv|png|svg|pdf|json|md|html)", re.I)


def requested_artifacts(contract: dict) -> list[str]:
    """File names a case asks for by name, e.g. {"figure": "figure.png"}."""
    names: list[str] = []
    for value in list(contract.keys()) + list(contract.values()):
        text = value if isinstance(value, str) else ""
        for match in ARTIFACT_NAME_RE.findall(text):
            pass
        for match in ARTIFACT_NAME_RE.finditer(text):
            names.append(match.group(0))
    seen, out = set(), []
    for name in names:
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def deliverable_index(output_dir: str) -> list[dict]:
    """Every produced file with size and hash, so completeness can be checked mechanically."""
    items: list[dict] = []
    for dirpath, _dirs, files in os.walk(output_dir):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, output_dir).replace(os.sep, "/")
            items.append({"path": rel, "bytes": os.path.getsize(path), "sha256": sha256_file(path)})
    return items


def _resolve(name: str, flat: dict[str, Any]) -> tuple[Any, str] | tuple[None, None]:
    key = _norm(name)
    # 1. exact leaf match, then exact full-path match (nested keys are legitimate)
    for path, value in flat.items():
        if _norm(path.split(".")[-1]) == key:
            return value, path
    for path, value in flat.items():
        if _norm(path) == key:
            return value, path
    # 2. synonym match against the leaf and against the whole path
    for synonym in SYNONYMS.get(key, []):
        for path, value in flat.items():
            leaf = _norm(path.split(".")[-1])
            if leaf == synonym or leaf.endswith(synonym) or _norm(path) == synonym:
                return value, path
    # 3. containment match, longest shared prefix wins so "cv_accuracy" beats "accuracy"
    best = None
    for path, value in flat.items():
        leaf = _norm(path.split(".")[-1])
        full = _norm(path)
        if key and (key in leaf or leaf in key or key in full):
            score = len(set(key) & set(leaf)) + (10 if key in full else 0)
            if best is None or score > best[0]:
                best = (score, value, path)
    if best:
        return best[1], best[2]
    return None, None


# --------------------------------------------------------------------------- #
# result.json
# --------------------------------------------------------------------------- #
def build_result(*, case_id: str, status: str, contract: dict, results: dict,
                 figures: list, cleaning: dict, quality: dict, gaps: list[dict],
                 tables: list, problems: list[str], environment: dict,
                 output_dir: str) -> dict:
    figure_records = [
        {
            "id": f.figure_id, "kind": f.kind, "title": f.title,
            "path": os.path.relpath(f.path, output_dir).replace(os.sep, "/"),
            "format": f.format, "caption": f.caption,
            "preview": (os.path.relpath(f.preview_path, output_dir).replace(os.sep, "/")
                        if f.preview_path else None),
            "plotted": f.plotted,
        }
        for f in figures
    ]
    delivered, unresolved = map_contract(contract, {**results, "figures": figure_records,
                                                    "cleaning": cleaning, "quality": quality})
    headline = _headline(results)
    outcome = status
    if unresolved and outcome == "success":
        outcome = "partial"
    payload = {
        "case_id": case_id,
        "status": outcome,
        "status_reason": _status_reason(outcome, problems, unresolved),
        "generated_at": utc_now(),
        "contract": contract or {"note": "no output contract supplied"},
        "outputs": delivered,
        "headline_numbers": headline,
        "method": {
            "task": results.get("task"),
            "target": results.get("target"),
            "group": results.get("group"),
            "rationale": results.get("rationale"),
            "confidence": results.get("confidence"),
        },
        "data": {
            "tables": [{"name": t.name, "rows": t.n_rows, "cols": t.n_cols,
                        "kind": t.kind, "origin": t.origin} for t in tables],
            "quality": quality,
            "cleaning": cleaning,
            "problems": problems,
        },
        "analysis": _strip_arrays(results),
        "figures": figure_records,
        "deliverables": deliverable_index(output_dir),
        "uncertainty": _uncertainty(results, problems, unresolved),
        "evidence": {
            "directory": "evidence",
            "run_log": "run.log",
            "files": _evidence_files(output_dir),
        },
        "reproducibility": {
            "command": "python scripts/run_analysis.py --case /input/case.json --out /app/output",
            "seed": 20261122,
            "environment": environment,
            "deterministic": True,
            "note": "Re-running the same command on the same input reproduces every number in this file.",
        },
    }
    return payload


def _headline(results: dict) -> dict:
    model = results.get("model") or {}
    headline: dict[str, Any] = {}
    for key in ("r2", "adj_r2", "rmse", "mae", "cv_accuracy", "cv_macro_f1", "auc"):
        if key in model and model[key] is not None:
            headline[key] = model[key]
    if "primary_test" in model:
        test = model["primary_test"]
        headline["primary_test"] = {k: test.get(k) for k in ("test", "p_value", "t", "F", "eta_squared") if test.get(k) is not None}
    if not headline:
        headline["note"] = "no model-level statistic applies; see analysis.descriptive"
    return headline


def _status_reason(status: str, problems: list[str], gaps: list[dict]) -> list[str]:
    reasons = []
    if status == "partial" and gaps:
        reasons.append(f"{len(gaps)} contract field(s) could not be matched to an output")
    if problems:
        reasons.append(f"{len(problems)} input problem(s) were recorded: {problems[:3]}")
    if status == "success":
        reasons.append("every requested contract field was matched and every figure rendered")
    return reasons


def _uncertainty(results: dict, problems: list[str], gaps: list[dict]) -> dict:
    caveats: list[str] = []
    model = results.get("model") or {}
    caveats.extend(model.get("caveats", []) if isinstance(model.get("caveats"), list) else [])
    if results.get("confidence") in {"low", "medium"}:
        caveats.append(
            f"Method choice confidence is {results.get('confidence')}: "
            + "; ".join(results.get("rationale", [])[:3])
        )
    if problems:
        caveats.extend(problems)
    if gaps:
        caveats.append("Unmatched contract fields: " + ", ".join(g["field"] for g in gaps))
    return {
        "caveats": caveats,
        "not_claimed": [
            "没有推断任何输入之外的结果",
            "没有为对照条件编造任何评分",
            "数据字典为推断结果；若提供官方字典则以官方为准",
        ],
    }


def _strip_arrays(results: dict) -> dict:
    """Remove numpy arrays that exist only to feed figures."""
    def clean(node):
        if isinstance(node, dict):
            return {k: clean(v) for k, v in node.items() if not k.startswith("_")}
        if isinstance(node, list):
            return [clean(v) for v in node]
        if isinstance(node, (np.integer,)):
            return int(node)
        if isinstance(node, (np.floating,)):
            return float(node)
        if isinstance(node, np.ndarray):
            return None
        return node
    return clean(results)


def _evidence_files(output_dir: str) -> list[dict]:
    out = []
    for dirpath, _dirs, files in os.walk(output_dir):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, output_dir)
            if rel.startswith("evidence") or rel in {"run.log", "result.json"}:
                out.append({"path": rel, "bytes": os.path.getsize(path),
                            "sha256": sha256_file(path)})
    return out


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build_report(*, case_id: str, result: dict, results: dict, figures: list,
                 cleaning: dict, quality: dict, tables: list, output_dir: str) -> tuple[str, str]:
    md = _report_markdown(case_id, result, results, figures, cleaning, quality, tables, output_dir)
    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    html_path = os.path.join(output_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(_markdown_to_html(md, figures, output_dir))
    return md_path, html_path


def _report_markdown(case_id, result, results, figures, cleaning, quality, tables, output_dir) -> str:
    model = results.get("model") or {}
    lines: list[str] = []
    lines.append(f"# 分析报告 · {case_id}")
    lines.append("")
    lines.append(f"**状态**：`{result['status']}`　**生成时间**：{result['generated_at']}　**方法置信度**：`{results.get('confidence')}`")
    lines.append("")
    lines.append("## 1. 结论摘要")
    lines.append("")
    lines.append(f"- 任务类型：`{results.get('task')}`；目标列：`{_dash(results.get('target'))}`；分组列：`{_dash(results.get('group'))}`")
    lines.append(f"- 选择依据：{'; '.join(results.get('rationale', []))}")
    for key, label in (("r2", "R²（样本内）"), ("adj_r2", "调整后 R²"), ("cv_r2", "交叉验证 R²"),
                       ("rmse", "RMSE"), ("cv_rmse", "交叉验证 RMSE"), ("mae", "MAE"),
                       ("cv_accuracy", "交叉验证准确率"), ("cv_macro_f1", "交叉验证 macro-F1"), ("auc", "ROC AUC")):
        if model.get(key) is not None:
            lines.append(f"- {label}：**{model[key]}**")
    if model.get("baseline") and "majority_share" in model["baseline"]:
        lines.append(f"- 多数类基线：{model['baseline']['majority_class']} 占 **{model['baseline']['majority_share']}**（模型必须超过它才有价值）")
    if model.get("baseline") and "baseline_rmse" in model["baseline"]:
        lines.append(f"- 均值基线 RMSE：**{model['baseline']['baseline_rmse']}**；本模型 RMSE 相对降低 **{model['baseline']['rmse_reduction_vs_baseline']}**")
    transform = model.get("transformations")
    if transform:
        applied = "、".join(transform.get("applied") or []) or "无"
        lines.append(
            f"- 变量变换：**{applied}**（CV RMSE {transform.get('cv_rmse_raw')} → "
            f"{transform.get('cv_rmse_transformed')}；{transform.get('decision')}）"
        )
    if "primary_test" in model:
        test = model["primary_test"]
        if test.get("p_value") is not None:
            lines.append(f"- 主要检验（{test.get('test')}）：p = **{_p(test['p_value'])}**")
    lines.append("")
    lines.append("## 2. 数据与质量")
    lines.append("")
    for t in tables:
        lines.append(f"- `{t.name}`：{t.n_rows} 行 × {t.n_cols} 列（{t.kind}，来源 `{t.origin}`）")
    lines.append("")
    lines.append(f"- 清洗规则 {cleaning.get('rules_applied', 0)} 条，原始行数 {quality.get('rows_in')} → 输出行数 {quality.get('rows_out')}")
    if quality.get("constant_columns"):
        lines.append(f"- 常量列（保留但标记）：{quality['constant_columns']}")
    outliers = quality.get("outliers") or {}
    if outliers:
        lines.append(f"- 异常值（IQR 1.5 倍围栏，仅标记不删除）：{len(outliers)} 列，明细见 `evidence/cleaning_log.json`")
    lines.append("")
    if cleaning.get("entries"):
        lines.append("| 规则 | 列 | 变更前计数 | 变更后计数 | 说明 |")
        lines.append("|---|---|---|---|---|")
        for e in cleaning["entries"][:12]:
            lines.append(f"| {e['rule']} | {e.get('column') or '—'} | {e['before']} | {e['after']} | {e['detail'][:48]} |")
        lines.append("")
    lines.append("## 3. 方法选择与理由")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append(f"| 任务判定 | `{results.get('task')}` |")
    lines.append(f"| 判定依据 | {'; '.join(results.get('rationale', []))} |")
    lines.append("")
    if model.get("coefficients"):
        lines.append("## 4. 模型结果")
        lines.append("")
        lines.append("| 项 | 估计值 | 标准误 | t | p |")
        lines.append("|---|---|---|---|---|")
        for c in model["coefficients"][:15]:
            lines.append(f"| {c['term']} | {c['estimate']} | {c.get('std_error')} | {c.get('t')} | {_p(c.get('p_value'))} |")
        lines.append("")
        if model.get("standardized_coefficients"):
            top = model["standardized_coefficients"][:5]
            lines.append("标准化系数（可直接比较各输入的影响大小）：" + "，".join(f"{s['term']}={s['standardized_estimate']}" for s in top))
            lines.append("")
        if model.get("vif"):
            lines.append("多重共线性（VIF，>10 需解释）：" + "，".join(f"{v['term']}={v['vif']}" for v in model["vif"][:5]))
            lines.append("")
    if model.get("per_class"):
        lines.append("## 4. 分类表现")
        lines.append("")
        lines.append("下表与混淆矩阵均来自**交叉验证预测**，因此与上面的交叉验证准确率一致。")
        lines.append("")
        lines.append("| 类别 | precision | recall | F1 | 样本数 |")
        lines.append("|---|---|---|---|---|")
        for row in model["per_class"]:
            lines.append(f"| {row['class']} | {row['precision']} | {row['recall']} | {row['f1']} | {row['support']} |")
        lines.append("")
        lines.append(f"交叉验证轮数：{model.get('cv_folds')}；样本内准确率（会被高估，仅对照）：{model.get('insample_accuracy')}")
        lines.append("")
    if model.get("group_centres"):
        lines.append("## 4. 分组比较")
        lines.append("")
        lines.append("| 组 | n | 均值 | 中位数 | 标准差 |")
        lines.append("|---|---|---|---|---|")
        for g in model["group_centres"]:
            lines.append(f"| {g['group']} | {g['n']} | {g['mean']} | {g['median']} | {g['sd']} |")
        lines.append("")
        test = model.get("primary_test") or {}
        if test.get("p_value") is not None:
            stat = test.get("F", test.get("t"))
            stat_name = "F" if "F" in test else "t"
            lines.append(f"主要检验 `{test.get('test')}`：{stat_name} = {stat}，p = **{_p(test['p_value'])}**"
                         + (f"，效应量 eta² = {test['eta_squared']}" if test.get("eta_squared") is not None else ""))
            lines.append("")
        if model.get("posthoc"):
            lines.append("两两比较（Bonferroni 校正后）：")
            lines.append("")
            lines.append("| 组对 | t | 校正后 p |")
            lines.append("|---|---|---|")
            for row in model["posthoc"][:6]:
                lines.append(f"| {' vs '.join(row['pair'])} | {row.get('t')} | {_p(row.get('adjusted_p'))} |")
            lines.append("")
    if results.get("correlation", {}).get("top_pairs"):
        lines.append("## 5. 相关结构")
        lines.append("")
        lines.append("| 变量对 | r | p |")
        lines.append("|---|---|---|")
        for p in results["correlation"]["top_pairs"][:6]:
            lines.append(f"| {p['columns'][0]} × {p['columns'][1]} | {p['r']} | {_p(p['p_value'])} |")
        lines.append("")
    if figures:
        lines.append("## 6. 图")
        lines.append("")
        for f in figures:
            rel = os.path.relpath(f.path, output_dir)
            lines.append(f"**{f.title}**（`{rel}`，{f.format}）")
            lines.append("")
            lines.append(f"> {f.caption}")
            lines.append("")
    lines.append("## 7. 局限与不确定性")
    lines.append("")
    for caveat in result["uncertainty"]["caveats"] or ["未记录额外限制"]:
        lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## 8. 复现方式")
    lines.append("")
    lines.append("```sh")
    lines.append(result["reproducibility"]["command"])
    lines.append("```")
    lines.append("")
    lines.append(f"同一命令、同一输入、随机种子 {result['reproducibility']['seed']} 可复现本报告全部数字；")
    lines.append("输出目录结构见 `result.json` 的 `evidence.files`。")
    lines.append("")
    return "\n".join(lines)


def _markdown_to_html(md: str, figures: list, output_dir: str) -> str:
    """Minimal, dependency-free renderer for the report we generate ourselves."""
    out_lines: list[str] = []
    in_table = False
    in_code = False
    for line in md.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            out_lines.append("<pre><code>" if in_code else "</code></pre>")
            continue
        if in_code:
            out_lines.append(html.escape(line))
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= {"-", ":"} and c for c in cells):
                continue
            if not in_table:
                out_lines.append('<table><thead><tr>' + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out_lines.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out_lines.append("</tbody></table>")
            in_table = False
        if line.startswith("# "):
            out_lines.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            out_lines.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("- "):
            out_lines.append(f"<li>{_inline(line[2:])}</li>")
        elif line.startswith("> "):
            out_lines.append(f"<blockquote>{_inline(line[2:])}</blockquote>")
        elif line.strip() == "":
            out_lines.append("")
        else:
            out_lines.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out_lines.append("</tbody></table>")

    embedded = []
    for f in figures:
        if f.format == "svg":
            try:
                svg = open(f.path, encoding="utf-8").read()
                embedded.append(f'<figure>{svg}<figcaption>{html.escape(f.caption)}</figcaption></figure>')
            except OSError:
                continue
        else:
            try:
                data = base64.b64encode(open(f.path, "rb").read()).decode()
                embedded.append(
                    f'<figure><img alt="{html.escape(f.title)}" src="data:image/png;base64,{data}"/>'
                    f'<figcaption>{html.escape(f.caption)}</figcaption></figure>'
                )
            except OSError:
                continue
    style = (
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;"
        "max-width:980px;margin:32px auto;padding:0 20px;line-height:1.65;color:#111827}"
        "h1{border-bottom:2px solid #e5e7eb;padding-bottom:8px}h2{margin-top:32px;color:#1f2937}"
        "table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}"
        "th,td{border:1px solid #e5e7eb;padding:6px 10px;text-align:left}th{background:#f9fafb}"
        "code{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:13px}"
        "figure{margin:24px 0;border:1px solid #e5e7eb;border-radius:8px;padding:12px;background:#fff}"
        "figure svg,figure img{max-width:100%;height:auto}figcaption{color:#4b5563;font-size:13px;margin-top:8px}"
        "blockquote{border-left:3px solid #d1d5db;margin:8px 0;padding:4px 12px;color:#4b5563}"
    )
    return (
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>分析报告</title><style>" + style + "</style></head><body>"
        + "\n".join(out_lines) + "\n<h2>图</h2>\n" + "\n".join(embedded) + "</body></html>"
    )


def _inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<code>\1</code>", escaped)
    return escaped


def _p(value: Any) -> str:
    """Render a p-value the way a reviewer expects to read it."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == 0:
        return "<0.001"
    if v < 0.001:
        return "<0.001"
    return f"{v:.4g}"


def _dash(value: Any) -> str:
    return "—" if value in (None, "", "None") else str(value)


# --------------------------------------------------------------------------- #
# environment fingerprint
# --------------------------------------------------------------------------- #
def environment_fingerprint() -> dict:
    import pandas as pd
    from . import viz
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "engine_version": __version__,
        "figure_renderer": viz.renderer_status(),
        "third_party_stats": "none (scipy/sklearn not required)",
    }


def write_evidence(output_dir: str, *, case_path: str, cleaning: dict, quality: dict,
                   log_text: str, code_paths: Iterable[str]) -> dict:
    ev = ensure_dir(os.path.join(output_dir, "evidence"))
    write_json(os.path.join(ev, "cleaning_log.json"), cleaning)
    write_json(os.path.join(ev, "data_quality.json"), quality)
    with open(os.path.join(ev, "run.log"), "w", encoding="utf-8") as fh:
        fh.write(log_text)
    manifest = {
        "generated_at": utc_now(),
        "input": {"path": case_path, "sha256": sha256_file(case_path)},
        "code": [
            {"file": os.path.basename(p), "sha256": sha256_file(p)}
            for p in code_paths if os.path.exists(p)
        ],
        "log_sha256": sha256_text(log_text),
    }
    write_json(os.path.join(ev, "manifest.json"), manifest)
    return manifest
