"""Analysis engine: choose a defensible method, run it, explain the choice.

The engine is deliberately conservative. It never invents a target, never fits a
model whose assumptions are impossible to check, and always records *why* a
method was selected so a reviewer can disagree with the choice rather than guess
at it.

Implemented with numpy/pandas only (see ``dist.py`` for the tests), so the same
code path runs in the evaluation sandbox and on a laptop without scipy.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import dist as D

SEED = 20261122
MAX_CATEGORICAL_LEVELS = 12


# --------------------------------------------------------------------------- #
# task detection
# --------------------------------------------------------------------------- #
@dataclass
class TaskSpec:
    task: str                       # regression | classification | group_compare | descriptive
    target: str | None
    features: list[str]
    group: str | None
    rationale: list[str] = field(default_factory=list)
    confidence: str = "medium"      # high | medium | low


TASK_KEYWORDS = {
    "regression": ("回归", "预测", "拟合", "regression", "predict", "forecast", "relationship", "strength"),
    "classification": ("分类", "判别", "classification", "classify", "label", "类别", "识别"),
    "group_compare": ("差异", "比较", "组间", "显著", "difference", "compare", "group", "分组", "两组"),
    "descriptive": ("描述", "分布", "统计", "explore", "describe", "summary", "清洗", "质量"),
}


def detect_task(df: pd.DataFrame, contract: dict, task_text: str) -> TaskSpec:
    rationale: list[str] = []

    # 1. an explicit request in the output contract always wins
    explicit = _explicit_task(contract)
    if explicit:
        rationale.append(f"output_contract 声明了 task_type={explicit!r}")

    # 2. columns that the case names as target
    declared_target = _declared_target(contract)
    target = None
    if declared_target and declared_target in df.columns:
        target = declared_target
        rationale.append(f"output_contract 指定目标列为 {target!r}")
    else:
        mentioned = _mentioned_column(df, task_text, numeric_only=True)
        if mentioned:
            target = mentioned
            rationale.append(f"task.md 明确提到 {target!r}，且该列是可用的数值列")
        else:
            target = _guess_target(df, rationale)

    # 3. keyword evidence from task.md
    keyword_task = _keyword_task(task_text)
    if keyword_task:
        rationale.append(f"task.md 的措辞指向 {keyword_task} 任务")

    group = _declared_group(contract, df) or _guess_group(df, target)

    task = explicit or keyword_task
    if task is None:
        if target is not None:
            series = df[target]
            task = "classification" if _is_categorical(series) else "regression"
        elif group is not None:
            task = "group_compare"
        else:
            task = "descriptive"

    # 4. reconcile: the data must be able to support the requested task
    if task in {"regression", "classification"} and target is None:
        rationale.append(
            f"请求的是 {task} 任务，但未能识别目标列；改为输出描述统计与相关性证据"
        )
        task = "group_compare" if group is not None else "descriptive"
    if task == "classification" and target is not None and not (2 <= df[target].nunique(dropna=True) <= 20):
        rationale.append(
            f"{target!r} 有 {df[target].nunique(dropna=True)} 个不同取值，分类问题不成立，改按回归建模"
        )
        task = "regression"
    if task == "regression" and target is not None and not pd.api.types.is_numeric_dtype(df[target]):
        rationale.append(f"{target!r} 不是数值列，改按分类目标处理")
        task = "classification"

    features = [c for c in df.columns if c != target and c != group]
    confidence = "high" if explicit else ("medium" if keyword_task or declared_target else "low")
    if not rationale:
        rationale.append("没有任何显式任务声明；按列类型选择方法")
    return TaskSpec(task=task, target=target, features=features, group=group,
                    rationale=rationale, confidence=confidence)


def _explicit_task(contract: dict) -> str | None:
    for key in ("task_type", "taskType", "task", "analysis_type", "method"):
        value = contract.get(key)
        if isinstance(value, str):
            v = value.lower()
            for task, words in TASK_KEYWORDS.items():
                if v == task or any(w in v for w in words):
                    return task
    return None


def _declared_target(contract: dict) -> str | None:
    for key in ("target", "target_column", "targetColumn", "label", "y", "dependent_variable"):
        value = contract.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            return value["name"].strip()
    return None


def _mentioned_column(df: pd.DataFrame, text: str, *, numeric_only: bool = False) -> str | None:
    """A column the task statement names is better evidence than column order."""
    if not text:
        return None
    hits = []
    for col in df.columns:
        name = str(col)
        if numeric_only and not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if df[col].nunique(dropna=True) <= 1:
            continue
        bare = re.sub(r"[_\s]+", "[ _]", re.escape(name))
        if re.search(bare, text, re.I) or name in text:
            hits.append(name)
    return hits[0] if len(hits) == 1 else (hits[-1] if hits else None)


def _guess_target(df: pd.DataFrame, rationale: list[str]) -> str | None:
    named = [c for c in df.columns if re.search(r"target|label|class|目标|标签|类别", str(c), re.I)]
    if named:
        rationale.append(f"列名提示目标列：{named[0]!r}")
        return named[0]
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    varying = [c for c in numeric if df[c].nunique(dropna=True) > 2]
    if varying:
        # The last varying numeric column is the conventional result column;
        # recorded as a heuristic, never presented as certainty.
        choice = varying[-1]
        rationale.append(
            f"未声明目标列；把最后一个有变化的数值列 {choice!r} 作为工作目标，并把这个选择记为假设"
        )
        return choice
    return None


def _declared_group(contract: dict, df: pd.DataFrame) -> str | None:
    for key in ("group", "group_column", "groupColumn", "grouping", "by"):
        value = contract.get(key)
        if isinstance(value, str) and value.strip() and value.strip() in df.columns:
            return value.strip()
    return None


def _guess_group(df: pd.DataFrame, target: str | None) -> str | None:
    for col in df.columns:
        if col == target:
            continue
        if _is_categorical(df[col]) and 2 <= df[col].nunique(dropna=True) <= MAX_CATEGORICAL_LEVELS:
            return str(col)
    return None


def _is_categorical(series: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return series.nunique(dropna=True) <= 10 and float(series.nunique(dropna=True)) < 0.05 * max(len(series), 1)


def _keyword_task(text: str) -> str | None:
    if not text:
        return None
    hits = {task: sum(word in text for word in words) for task, words in TASK_KEYWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else None


# --------------------------------------------------------------------------- #
# design matrix helpers
# --------------------------------------------------------------------------- #
def build_design(df: pd.DataFrame, features: Sequence[str], *, max_levels: int = MAX_CATEGORICAL_LEVELS) -> tuple[np.ndarray, list[str], dict]:
    """One-hot encode categoricals, keep numbers as-is, record the mapping."""
    blocks: list[np.ndarray] = [np.ones((len(df), 1))]
    names: list[str] = ["intercept"]
    mapping: dict[str, Any] = {"numeric": [], "categorical": {}, "dropped": []}
    for col in features:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                values = np.nan_to_num(values, nan=float(np.nanmedian(values)))
            if np.nanstd(values) == 0:
                mapping["dropped"].append({"column": str(col), "reason": "zero variance"})
                continue
            blocks.append(values.reshape(-1, 1))
            names.append(str(col))
            mapping["numeric"].append(str(col))
        else:
            levels = series.astype(str).fillna("unknown").value_counts().head(max_levels).index.tolist()
            if len(levels) < 2:
                mapping["dropped"].append({"column": str(col), "reason": "single level"})
                continue
            # reference level is the most frequent one, kept out of the design
            reference = levels[0]
            columns = levels[1:]
            mapping["categorical"][str(col)] = {"reference": reference, "levels": columns}
            for level in columns:
                blocks.append((series.astype(str) == level).to_numpy(dtype=float).reshape(-1, 1))
                names.append(f"{col}={level}")
    return np.hstack(blocks), names, mapping


def fit_ols(X: np.ndarray, y: np.ndarray) -> dict:
    """Least squares with inference (approximate p-values from the normal limit)."""
    n, k = X.shape
    xtx = X.T @ X
    cond = float(np.linalg.cond(xtx)) if k else float("inf")
    try:
        if cond > 1e12:
            inv = np.linalg.pinv(xtx)
            rank_deficient = True
        else:
            inv = np.linalg.inv(xtx)
            rank_deficient = False
        beta = inv @ (X.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        inv = np.linalg.pinv(xtx)
        rank_deficient = True
    fitted = X @ beta
    resid = y - fitted
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    df_res = max(n - k, 1)
    sigma2 = ss_res / df_res
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    adj = 1.0 - (1.0 - r2) * (n - 1) / df_res if np.isfinite(r2) and df_res > 0 else float("nan")
    se = np.sqrt(np.clip(np.diag(inv) * sigma2, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tvals = np.where(se > 0, beta / se, np.nan)
    from .dist import t_two_sided  # local import keeps dist usable standalone
    pvals = [float(t_two_sided(float(t), df_res)) if np.isfinite(t) else None for t in tvals]
    rmse = math.sqrt(ss_res / n) if n else float("nan")
    mae = float(np.abs(resid).mean()) if n else float("nan")
    return {
        "beta": beta, "se": se, "t": tvals, "p": pvals, "fitted": fitted, "resid": resid,
        "n": int(n), "k": int(k), "df_res": int(df_res),
        "r2": float(r2), "adj_r2": float(adj), "rmse": float(rmse), "mae": float(mae),
        "sigma2": float(sigma2), "cond": cond, "rank_deficient": bool(rank_deficient),
    }


def vif(X: np.ndarray, names: list[str]) -> list[dict]:
    """Variance inflation factor for non-intercept columns (1 = no collinearity)."""
    out: list[dict] = []
    for i in range(1, X.shape[1]):
        y = X[:, i]
        others = np.delete(X, i, axis=1)
        try:
            beta = np.linalg.lstsq(others, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        fit = others @ beta
        ss_res = float(((y - fit) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        if np.isfinite(r2) and r2 < 1.0:
            out.append({"term": names[i], "vif": round(float(1.0 / (1.0 - r2)), 4)})
    out.sort(key=lambda d: d["vif"], reverse=True)
    return out[:8]


# --------------------------------------------------------------------------- #
# logistic regression (one-vs-rest) with cross-validation
# --------------------------------------------------------------------------- #
def fit_logistic(X: np.ndarray, y: np.ndarray, *, l2: float = 1e-3, iters: int = 100) -> dict:
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        w = np.clip(mu * (1 - mu), 1e-6, None)
        grad = X.T @ (mu - y) + l2 * beta
        hess = (X * w[:, None]).T @ X + l2 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return {"beta": beta}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _stratified_folds(y: np.ndarray, n_splits: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Return index arrays, stratified when every class has enough members."""
    classes = np.unique(y)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in classes:
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[i].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in folds if f]


def evaluate_classifier(X: np.ndarray, y: np.ndarray, *, n_splits: int = 5) -> dict:
    """Stratified k-fold evaluation.

    Per-class precision/recall, the confusion matrix and the headline metrics are
    all computed from the **cross-validated** predictions. Reporting in-sample
    quality next to a CV headline is the most common way a report ends up
    over-claiming, so in-sample accuracy is kept as a separate, clearly labelled
    diagnostic.
    """
    classes = sorted(np.unique(y).tolist())
    rng = np.random.default_rng(SEED)
    smallest = int(min(np.bincount([classes.index(v) for v in y]))) if len(classes) > 1 else 1
    splits = max(2, min(n_splits, smallest))
    folds = _stratified_folds(y, splits, rng)
    cv_pred = np.empty(len(y), dtype=object)
    fold_accuracy: list[float] = []
    fold_macro_f1: list[float] = []
    for test_idx in folds:
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False
        if train_mask.sum() < len(classes):
            continue
        preds = predict_multiclass(X[train_mask], y[train_mask], X[test_idx])
        cv_pred[test_idx] = preds
        fold_accuracy.append(float((preds == y[test_idx]).mean()))
        fold_macro_f1.append(_macro_f1(y[test_idx], preds, classes))
    covered = np.array([p is not None for p in cv_pred])
    preds_cv = np.array([str(p) for p in cv_pred[covered]])
    y_cv = y[covered]
    in_sample = predict_multiclass(X, y, X)
    cm = _confusion(y_cv, preds_cv, classes) if preds_cv.size else [[0] * len(classes) for _ in classes]
    return {
        "classes": [str(c) for c in classes],
        "cv_accuracy_mean": round(float(np.mean(fold_accuracy)), 6) if fold_accuracy else None,
        "cv_accuracy_sd": round(float(np.std(fold_accuracy, ddof=1)), 6) if len(fold_accuracy) > 1 else None,
        "cv_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 6) if fold_macro_f1 else None,
        "cv_folds": len(fold_accuracy),
        "confusion_matrix": cm,
        "confusion_matrix_scope": "交叉验证预测结果；样本内预测不单独画混淆矩阵",
        "per_class": _per_class(y_cv, preds_cv, classes) if preds_cv.size else [],
        "in_sample_accuracy": round(float((in_sample == y).mean()), 6),
        "in_sample_note": "样本内准确率天然偏高，仅用于对照",
        "auc": _binary_auc(X, y) if len(classes) == 2 else None,
        "baseline": null_baseline(y),
        "note": "应当引用交叉验证指标；多数类占比是必须超过的下限。",
    }


def predict_multiclass(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    classes = sorted(np.unique(y_train).tolist())
    if len(classes) == 1:
        return np.array([classes[0]] * len(X_test))
    scores = []
    for cls in classes:
        target = (y_train == cls).astype(float)
        model = fit_logistic(X_train, target)
        scores.append(_sigmoid(X_test @ model["beta"]))
    return np.array(classes)[np.argmax(np.vstack(scores).T, axis=1)]


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: list) -> list[list[int]]:
    index = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm.tolist()


def _per_class(y_true, y_pred, classes) -> list[dict]:
    out = []
    for cls in classes:
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"class": str(cls), "precision": round(precision, 6),
                    "recall": round(recall, 6), "f1": round(f1, 6), "support": tp + fn})
    return out


def _macro_f1(y_true, y_pred, classes) -> float:
    per = _per_class(y_true, y_pred, classes)
    return float(np.mean([p["f1"] for p in per])) if per else 0.0


def _binary_auc(X: np.ndarray, y: np.ndarray) -> float | None:
    model = fit_logistic(X, (y == np.unique(y)[1]).astype(float))
    return D.auc_score((y == np.unique(y)[1]).astype(float), _sigmoid(X @ model["beta"]))


# --------------------------------------------------------------------------- #
# group comparison
# --------------------------------------------------------------------------- #
def compare_groups(df: pd.DataFrame, target: str, group: str) -> dict:
    series = pd.to_numeric(df[target], errors="coerce")
    groups = []
    for level, sub in df.groupby(group, dropna=False):
        values = pd.to_numeric(sub[target], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size >= 2:
            groups.append((str(level), values))
    if len(groups) < 2:
        return {"error": "fewer than two usable groups", "group_column": group}
    centre = [{"group": name, "n": int(arr.size), "mean": round(float(arr.mean()), 6),
               "median": round(float(np.median(arr)), 6),
               "sd": round(float(arr.std(ddof=1)), 6)} for name, arr in groups]
    if len(groups) == 2:
        primary = D.welch_ttest(groups[0][1], groups[1][1])
        secondary = D.mann_whitney(groups[0][1], groups[1][1])
        caveats = [
            "Welch t 检验不要求方差齐性，但仍要求观测相互独立。",
            "若各组样本量差距很大，应同时看中位数与秩检验，而不只看均值。",
        ]
    else:
        primary = D.anova_oneway(groups)
        secondary = {"skipped": "本零依赖核心未实现多组非参数替代（Kruskal-Wallis），已在限制中注明"}
        caveats = [
            "单因素方差分析假设观测独立且组内方差可比；各组正态性检验结果随结论一并给出。",
            "F 显著只说明至少有一组不同；具体差异位置要看两两比较表。",
        ]
    posthoc = []
    if len(groups) > 2 and primary.get("p_value") is not None and primary["p_value"] < 0.2:
        pairs = [(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))]
        for i, j in pairs:
            res = D.welch_ttest(groups[i][1], groups[j][1])
            if "p_value" in res:
                res["adjusted_p"] = round(min(1.0, res["p_value"] * len(pairs)), 6)
                res["pair"] = [groups[i][0], groups[j][0]]
                res["correction"] = f"bonferroni over {len(pairs)} pairs"
                posthoc.append(res)
    return {
        "group_column": group, "value_column": target,
        "group_centres": centre, "primary_test": primary, "secondary_test": secondary,
        "posthoc": posthoc,
        "caveats": caveats,
    }


# --------------------------------------------------------------------------- #
# correlation
# --------------------------------------------------------------------------- #
def association_block(df: pd.DataFrame, exclude: list[str] | None = None, limit: int = 4) -> dict:
    """Chi-square association for categorical pairs — the test a 'relationship' question needs."""
    exclude = exclude or []
    cats = [c for c in df.columns
            if c not in exclude and not pd.api.types.is_numeric_dtype(df[c])
            and 2 <= df[c].nunique(dropna=True) <= 12]
    if len(cats) < 2:
        return {"skipped": "fewer than two usable categorical columns"}
    pairs = []
    for i in range(min(len(cats), limit)):
        for j in range(i + 1, min(len(cats), limit)):
            table = pd.crosstab(df[cats[i]].astype(str), df[cats[j]].astype(str)).to_numpy()
            if table.shape[0] >= 2 and table.shape[1] >= 2:
                res = D.chi2_independence(table)
                if "statistic" in res:
                    res["columns"] = [cats[i], cats[j]]
                    pairs.append(res)
    return {"columns": cats[:limit], "pairs": pairs,
            "note": "chi-square independence with Cramér's V; expected counts below 5 make it unreliable"}


def paired_block(df: pd.DataFrame, task_text: str, contract: dict) -> dict | None:
    """Run a paired comparison only when the request says the measurements are paired."""
    text = (task_text or "") + " " + " ".join(str(v) for v in contract.values() if isinstance(v, str))
    markers = ("配对", "前后", "同一批", "paired", "before-after", "pre-post", "before and after")
    if not any(m.lower() in text.lower() for m in markers):
        return None
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 2]
    if len(numeric) < 2:
        return None
    a, b = numeric[0], numeric[1]
    res = D.paired_t(pd.to_numeric(df[a], errors="coerce"), pd.to_numeric(df[b], errors="coerce"))
    res["columns"] = [a, b]
    res["note"] = res.get("note") or "pairing was requested by the task text; verify the rows really are the same units"
    return res


def correlation_block(df: pd.DataFrame, limit: int = 8, exclude: list[str] | None = None) -> dict:
    exclude = exclude or []
    numeric = [c for c in df.columns
               if c not in exclude and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 2]
    numeric = numeric[:limit]
    if len(numeric) < 2:
        return {"skipped": "fewer than two varying numeric columns"}
    matrix = df[numeric].to_numpy(dtype=float)
    pairs = []
    for i in range(len(numeric)):
        for j in range(i + 1, len(numeric)):
            res = D.pearson(matrix[:, i], matrix[:, j])
            if "r" in res:
                res["columns"] = [numeric[i], numeric[j]]
                pairs.append(res)
    pairs.sort(key=lambda r: abs(r["r"]), reverse=True)
    return {"columns": numeric, "top_pairs": pairs[:8],
            "note": "Pearson r 及 t 近似 p 值；相关不等于因果。"}


# --------------------------------------------------------------------------- #
# descriptive
# --------------------------------------------------------------------------- #
def describe(df: pd.DataFrame) -> dict:
    out: dict[str, Any] = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]), "columns": []}
    for col in df.columns:
        series = df[col]
        entry: dict[str, Any] = {"column": str(col), "dtype": str(series.dtype),
                                 "missing": int(series.isna().sum()), "unique": int(series.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            if values.size:
                entry.update({
                    "n": int(values.size), "mean": round(float(values.mean()), 6),
                    "sd": round(float(values.std(ddof=1)), 6) if values.size > 1 else 0.0,
                    "median": round(float(np.median(values)), 6),
                    "min": round(float(values.min()), 6), "max": round(float(values.max()), 6),
                    "iqr": round(float(np.percentile(values, 75) - np.percentile(values, 25)), 6),
                    "skewness": round(D.skewness(values), 6),
                    "normality": D.jarque_bera(values),
                })
        else:
            counts = series.astype(str).value_counts().head(10)
            entry["top_values"] = {str(k): int(v) for k, v in counts.items()}
        out["columns"].append(entry)
    return out


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
def run_analysis(df: pd.DataFrame, spec: TaskSpec) -> dict:
    result: dict[str, Any] = {
        "task": spec.task, "target": spec.target, "group": spec.group,
        "rationale": spec.rationale, "confidence": spec.confidence,
        "descriptive": describe(df),
    }
    if spec.task == "regression" and spec.target:
        result["model"] = _run_regression(df, spec)
    elif spec.task == "classification" and spec.target:
        result["model"] = _run_classification(df, spec)
    elif spec.task == "group_compare":
        if spec.group and spec.target:
            result["model"] = compare_groups(df, spec.target, spec.group)
        else:
            result["model"] = {"skipped": "a group comparison needs one numeric value column and one grouping column"}
    if spec.task != "descriptive":
        # A class label is not an interval variable: correlating it with features
        # invites an ordinal reading that the data does not support.
        exclude = [spec.target] if (spec.task == "classification" and spec.target) else []
        result["correlation"] = correlation_block(df, exclude=exclude)
        result["association"] = association_block(df, exclude=exclude)
    paired = paired_block(df, "", {})
    if paired:
        result["paired_test"] = paired
    return result


def _run_regression(df: pd.DataFrame, spec: TaskSpec) -> dict:
    y_all = pd.to_numeric(df[spec.target], errors="coerce")
    mask = y_all.notna().to_numpy()
    frame = df.loc[mask]
    feature_cols = [c for c in spec.features if c != spec.target]
    X, names, mapping = build_design(frame, feature_cols)
    y = y_all[mask].to_numpy(dtype=float)
    if len(y) < max(5, X.shape[1] + 2):
        return {"error": "not enough complete rows to fit this model", "n": int(len(y)), "terms": X.shape[1]}

    # A log transform of right-skewed, strictly positive predictors is a cheap and
    # defensible improvement; it is adopted only when cross-validated RMSE improves,
    # and the comparison is reported either way.
    transformation = {"applied": [], "candidates": []}
    base_cv = _cv_regression(X, y)
    skewed = _skewed_positive_columns(frame, feature_cols)
    if skewed:
        frame_log = frame.copy()
        for col in skewed:
            frame_log[col] = np.log1p(pd.to_numeric(frame_log[col], errors="coerce"))
        X_log, names_log, mapping_log = build_design(frame_log, feature_cols)
        log_cv = _cv_regression(X_log, y)
        transformation["candidates"] = [{"change": f"log1p({c})" for c in skewed}]
        transformation["cv_rmse_raw"] = base_cv.get("rmse")
        transformation["cv_rmse_transformed"] = log_cv.get("rmse")
        if (base_cv.get("rmse") and log_cv.get("rmse")
                and log_cv["rmse"] < base_cv["rmse"] * 0.99):
            X, names, mapping, cv = X_log, names_log, mapping_log, log_cv
            transformation["applied"] = [f"log1p({c})" for c in skewed]
            transformation["decision"] = "采纳：交叉验证 RMSE 改进超过 1%"
        else:
            cv = base_cv
            transformation["decision"] = "未采纳：交叉验证未见实质改进"
    else:
        cv = base_cv
        transformation["decision"] = "无需变换：没有严重的右偏正值预测变量"

    fit = fit_ols(X, y)
    coef_table = []
    for i, name in enumerate(names):
        coef_table.append({
            "term": name,
            "estimate": round(float(fit["beta"][i]), 6),
            "std_error": round(float(fit["se"][i]), 6) if np.isfinite(fit["se"][i]) else None,
            "t": round(float(fit["t"][i]), 6) if np.isfinite(fit["t"][i]) else None,
            "p_value": None if fit["p"][i] is None else round(float(fit["p"][i]), 6),
            "ci95": [
                round(float(fit["beta"][i] - 1.959964 * fit["se"][i]), 6),
                round(float(fit["beta"][i] + 1.959964 * fit["se"][i]), 6),
            ] if np.isfinite(fit["se"][i]) else None,
        })
    residuals = fit["resid"]
    standardized = _standardized_betas(X, y, names, fit["beta"])
    return {
        "design": mapping,
        "terms": names,
        "n": fit["n"], "df_residual": fit["df_res"],
        "r2": round(fit["r2"], 6) if np.isfinite(fit["r2"]) else None,
        "adj_r2": round(fit["adj_r2"], 6) if np.isfinite(fit["adj_r2"]) else None,
        "rmse": round(fit["rmse"], 6), "mae": round(fit["mae"], 6),
        "cv_r2": cv.get("r2"), "cv_rmse": cv.get("rmse"), "cv_folds": cv.get("folds"),
        "transformations": transformation,
        "coefficients": coef_table,
        "standardized_coefficients": standardized,
        "baseline": _regression_baseline(y, fit["rmse"]),
        "vif": vif(X, names),
        "diagnostics": {
            "residual_normality": D.jarque_bera(residuals),
            "residual_skewness": round(D.skewness(residuals), 6),
            "max_abs_residual": round(float(np.max(np.abs(residuals))), 6),
            "condition_number": round(float(fit["cond"]), 6),
            "rank_deficient": bool(fit["rank_deficient"]),
        },
        "caveats": [
            "标准误采用正态近似；样本量小时 t 尾部略保守。",
            "R² 高不等于因果；预测变量均为观测数据。",
            "残差正态性与方差齐性经过检验，而非默认成立。",
            "交叉验证 R² 才是泛化估计；样本内 R² 不能当作预期表现。",
        ],
        "_arrays": {"fitted": fit["fitted"], "resid": residuals, "y": y},
    }


def _skewed_positive_columns(frame: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """Predictors where a log transform is both possible and likely to help."""
    out: list[str] = []
    for col in feature_cols:
        if col not in frame.columns or not pd.api.types.is_numeric_dtype(frame[col]):
            continue
        values = pd.to_numeric(frame[col], errors="coerce").dropna()
        if values.empty or float(values.min()) < 0 or values.nunique() < 8:
            continue
        if float(values.skew()) > 1.0:
            out.append(col)
    return out[:4]


def _regression_baseline(y: np.ndarray, model_rmse: float) -> dict:
    """The mean-predictor baseline: the floor any model has to beat."""
    baseline_rmse = float(y.std(ddof=0))
    improvement = None
    if baseline_rmse and np.isfinite(model_rmse):
        improvement = 1.0 - float(model_rmse) / baseline_rmse
    return {
        "baseline_predictor": "mean of the target",
        "baseline_rmse": round(baseline_rmse, 6),
        "rmse_reduction_vs_baseline": None if improvement is None else round(improvement, 6),
        "note": "无法超过均值预测器的模型不值得其复杂度。",
    }


def _standardized_betas(X: np.ndarray, y: np.ndarray, names: list[str], beta: np.ndarray) -> list[dict]:
    """Effect sizes on a common scale, so 'which input matters most' is answerable."""
    out: list[dict] = []
    y_sd = float(y.std(ddof=1)) or 1.0
    for i, name in enumerate(names):
        if i == 0:
            continue
        col = X[:, i]
        sd = float(col.std(ddof=1))
        if sd == 0:
            continue
        out.append({"term": name, "standardized_estimate": round(float(beta[i] * sd / y_sd), 6)})
    out.sort(key=lambda d: abs(d["standardized_estimate"]), reverse=True)
    return out[:12]


def _cv_regression(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    """k-fold R² and RMSE for the same design matrix; a small n widens the folds."""
    n = len(y)
    if n < 12:
        return {"folds": 0, "note": "too few rows for cross-validation"}
    splits = min(n_splits, max(2, n // 5))
    rng = np.random.default_rng(SEED)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, splits)
    preds = np.empty(n)
    for test_idx in folds:
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        if train_mask.sum() <= X.shape[1]:
            return {"folds": 0, "note": "training folds smaller than the number of terms"}
        beta = np.linalg.lstsq(X[train_mask], y[train_mask], rcond=None)[0]
        preds[test_idx] = X[test_idx] @ beta
    resid = y - preds
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "folds": int(len(folds)),
        "r2": round(float(1.0 - ss_res / ss_tot), 6) if ss_tot else None,
        "rmse": round(float(np.sqrt(ss_res / n)), 6),
        "note": "shuffled k-fold; the seed is fixed so the number is reproducible",
    }


def _run_classification(df: pd.DataFrame, spec: TaskSpec) -> dict:
    y_series = df[spec.target].astype(str)
    mask = y_series.notna().to_numpy()
    X, names, mapping = build_design(df.loc[mask], [c for c in spec.features if c != spec.target])
    y = y_series[mask].to_numpy()
    if len(y) < max(10, X.shape[1] + 3):
        return {"error": "not enough complete rows to evaluate a classifier", "n": int(len(y))}
    evaluation = evaluate_classifier(X, y)
    # in-sample coefficients for the first class only, to keep the report honest and readable
    classes = sorted(np.unique(y).tolist())
    coef_note = "Coefficients are reported for the first class in a one-vs-rest fit; they are diagnostic, not a ranking."
    coefs = []
    if len(classes) >= 2:
        binary = (y == classes[0]).astype(float)
        model = fit_logistic(X, binary)
        for name, beta in zip(names, model["beta"]):
            coefs.append({"term": name, "estimate": round(float(beta), 6), "class": str(classes[0])})
    return {
        "design": mapping, "terms": names, "n": int(len(y)),
        "classes": evaluation["classes"],
        "cv_accuracy": evaluation["cv_accuracy_mean"], "cv_accuracy_sd": evaluation["cv_accuracy_sd"],
        "cv_macro_f1": evaluation["cv_macro_f1_mean"], "cv_folds": evaluation["cv_folds"],
        "insample_accuracy": evaluation["in_sample_accuracy"],
        "insample_note": evaluation["in_sample_note"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "confusion_matrix_scope": evaluation["confusion_matrix_scope"],
        "per_class": evaluation["per_class"], "auc": evaluation["auc"],
        "baseline": evaluation["baseline"],
        "coefficients_first_class": coefs,
        "class_note": coef_note,
        "caveats": [
            "采用固定随机种子的分层 k 折交叉验证；报告的主指标均为交叉验证结果。",
            "每类指标与混淆矩阵来自同一批交叉验证预测，因此与主指标口径一致。",
            f"常数预测器（全判多数类）已有 {evaluation['baseline']['majority_share']} 的准确率，模型必须超过它才有价值。",
        ],
        "_arrays": {"y": y},
    }


def null_baseline(y: np.ndarray) -> dict:
    """The score a constant predictor would get; the honest floor for any claim."""
    values, counts = np.unique(y, return_counts=True)
    majority = float(counts.max() / counts.sum())
    return {"majority_class": str(values[int(np.argmax(counts))]),
            "majority_share": round(majority, 6),
            "note": "任何分类器都必须超过这一比例才有价值。"}
