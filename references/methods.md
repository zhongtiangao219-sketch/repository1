# 方法：怎么判定任务、怎么选检验、每个数字的口径

## 1. 任务判定（`caselib/stats.detect_task`）

判断顺序（前者优先，后者只在前者缺失时生效）：

1. `output_contract.task_type`（或顶层 `task_type`）；
2. `output_contract.target`（或顶层 `target`）→ 目标列存在则按列类型定任务：数值→回归，类别→分类；
3. `task.md` 关键词：回归/预测/拟合 → regression；分类/判别/标签 → classification；差异/比较/分组 → group_compare；描述/分布/清洗 → descriptive；
4. 数据启发式：最后一个有变化的数值列作工作目标（**记为假设**），有类别列则作分组列。

一致性修正（都会被记录）：

- 请求回归/分类但找不到目标列 → 退化为分组比较或描述统计；
- 分类目标取值 > 20 个 → 改按回归处理；
- 回归目标不是数值列 → 改按分类处理。

判定结果写进 `result.json.method`：`task`、`target`、`group`、`rationale[]`、`confidence`。

## 2. 清洗口径（`caselib/core.clean_table`）

| 步骤 | 规则 | 留痕 |
|---|---|---|
| 列名规范化 | 去首尾空白、压缩内部空白、重名加 `_2` 后缀 | `normalise_column_names` |
| 全空行/列 | 删除 | `drop_empty_rows` / `drop_empty_columns` |
| 数值化 | `"12.5 MPa"` → 12.5；`"12%"` → 0.12；`NA/null/-/无/空` → 缺失 | `coerce_numeric` |
| 重复行 | 完全相同的行保留一行 | `drop_duplicate_rows` |
| 数值缺失 | 以中位数填补（可 `--impute mean` 改均值），并记录缺失比例 | `impute_numeric` |
| 类别缺失 | 填字面量 `"unknown"` | `impute_categorical` |
| 异常值 | IQR 1.5 倍围栏**只标记不删除** | `data_quality.outliers` |
| 常量列 | 保留但标记（可能是协议错误） | `data_quality.constant_columns` |

原则：任何一步都写 `before/after` 计数与说明；"删了但没说"和"编了没说"一样严重。

## 3. 方法选择与口径

### 回归（最小二乘）

- 设计矩阵：数值列原样 + 类别列 one-hot（以出现最多的水平为参照），输出 `design` 映射；
- 系数、标准误、t、p：`sigma²·(XᵀX)⁻¹`，p 值用 t 尾（正态近似实现，见 `dist.py`）；
- 质量：样本内 `r2 / adj_r2 / rmse / mae`，**外加 5 折交叉验证 `cv_r2 / cv_rmse`**；
- 对照：均值预测器的 RMSE 与相对降幅（`baseline.rmse_reduction_vs_baseline`）；
- 诊断：Jarque-Bera 残差正态性、残差偏度、最大绝对残差、条件数、`rank_deficient` 标记；
- 共线性：VIF（>10 需解释）；影响大小：标准化系数（可直接比较不同量纲的输入）。

### 分类（一对多 logistic，IRLS + L2）

- 分层 k 折（默认 5，最小类样本数决定折数上界），随机种子固定 20261122；
- 主指标：交叉验证准确率、macro-F1；每类 precision/recall/support 与混淆矩阵**均取自交叉验证预测**，
  因此混淆矩阵求和 = 样本数、与主指标口径一致；
- 对照：多数类基线占比（`baseline.majority_share`）；
- 二分类额外报 ROC AUC（秩公式实现，不依赖第三方库）；
- 样本内准确率单独标注"会被高估，仅对照"，绝不作为结论指标。

### 分组比较

- 两组：Welch t（不要求方差齐性）+ Mann-Whitney U（正态近似）；
- 多组：单因素方差分析 F + η²（效应量）+ 每组 Jarque-Bera 正态性检查；显著或 p<0.2 时给 Bonferroni 校正的
  两两 Welch t；
- 输出组内均值/中位数/标准差/样本量；限制写在 `caveats`（独立性、样本量、检验前提）。

### 相关性

- 全部数值列两两 Pearson r 与 t 近似 p 值，按 |r| 排序取前 8 对；
- `note` 明确"相关不等于因果"。

### 描述统计

- 每列：缺失数、唯一值、均值/中位数/标准差/极值/IQR/偏度、Jarque-Bera；类别列给 top-10 频数。

### SQL

- 输入目录含 `.sql` 时，对同目录的 SQLite 数据库**原样执行**并把结果集写入 `analysis.sql.queries`；
- 无 `.sql` 时，SQLite 表本身作为数据表参与上面的分析流程；
- 执行失败写 `error` 字段，不静默跳过。

## 4. 数字自洽的保证

- 报告里每个数字都从 `stats.json` / `result.json` 的同一份结构渲染（`output.py` 没有独立计算），
  因此"正文数字、表格、图注"不会互相矛盾；
- `tests/test_pipeline.py::test_pipeline_end_to_end` 断言：`report.md` 里必须出现 `stats.json` 的 R² 字符串；
- `result.json.evidence.files` 给每个证据文件的 sha256，任何人可校验是否被改动。
