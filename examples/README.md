# 本地自测用例

三个用例与赛题的三类固定案例同构：回归、分类、分组比较（含 SQLite + SQL）。数据来自 UCI 公开数据集，
仅用于本地验证管线，不是赛题官方案例。

| 目录 | 目标 | 数据 | 期望结果 |
|---|---|---|---|
| `case-a-concrete-regression` | `compressive_strength_mpa` 回归 | `concrete.csv`（1030×9） | R²≈0.6038，CV R²≈0.5933，均值基线 RMSE 16.28 → 降低 37% |
| `case-b-wine-classification` | `class` 三分类 | `wine.csv`（178×14） | CV 准确率≈0.9552，macro-F1≈0.9563，多数类基线 0.3989 |
| `case-c-iris-groups-sql` | 按 `species` 比较 `petal_length_cm` + 执行 `query.sql` | `iris.csv`（文本）+ `build_db.py` 生成的 SQLite + `query.sql` | ANOVA F≈1176.8（df=2,146），p<0.001，η²≈0.9416 |

运行：

```sh
python3 scripts/run_analysis.py --case examples/case-a-concrete-regression/case.json --out /tmp/out-a
python3 scripts/run_analysis.py --case examples/case-b-wine-classification/case.json --out /tmp/out-b
python3 examples/case-c-iris-groups-sql/build_db.py   # 先从文本 CSV 生成 iris.db
python3 scripts/run_analysis.py --case examples/case-c-iris-groups-sql/case.json --out /tmp/out-c
```

每个用例都应输出 `status: success`，且 `selfcheck: contract fields unmatched: none`。
若出现 `partial`，先读该用例 `result.json` 的 `outputs` 与 `uncertainty`，再按
`references/troubleshooting.md` 排查。

注意：提交物只允许 UTF-8 文本，所以仓库里不放二进制 `iris.db`，请先跑 `build_db.py`；
提交前用 `python3 scripts/preflight_text.py` 自检。

数据来源：UCI Machine Learning Repository（Concrete Compressive Strength / Wine / Iris），
各数据集的引用与许可要求见 UCI 页面；`iris.db` 由 `iris.csv` 导入生成，未做任何值变换。
