# 变更记录

## 1.0.0

首个可提交版本。要点：

- **一条命令的管线**：`python3 scripts/run_analysis.py --case /input/case.json --out /app/output`。
- **零依赖统计核心**：t / F / χ² 尾概率、Jarque-Bera、Welch t、单因素 ANOVA + η²、Mann-Whitney U、
  Pearson/Spearman、ROC AUC、OLS（系数/标准误/t/p/VIF/标准化系数/交叉验证）、一对多 logistic（IRLS+L2）
  全部用 numpy 实现，不引入 scipy/sklearn。
- **清洗留痕**：列名规范化、全空行列、单位/百分号/缺失哨兵数值化、重复行、缺失填补、IQR 异常值围栏
  （只标记不删除），每条规则记录 before/after。
- **契约映射**：支持 `output_contract` 的字符串、字段列表、字段对象三种写法；匹配顺序为叶子名 →
  整路径 → 同义词 → 包含匹配；未匹配写 `not_provided` 并把 `status` 降为 `partial`。
- **报告数字自洽**：报告只从 `stats.json` 渲染；端到端测试断言报告里的 R² 与 JSON 一致。
- **降级**：空输入 → `failed` + 原因 + 退出码 2；无可读表格不崩溃；无 matplotlib → SVG 图。
- **确定性**：同输入两次运行，除 `generated_at`/`evidence` 外 `result.json` 完全一致（有测试覆盖）。
- **测试**：22 个（分布参考值、统计检验参考值、清洗规则、契约映射、端到端、确定性、空输入）。

已知限制：分类为线性决策边界；数据字典为推断值；SVG 在无 matplotlib 时无法直接嵌入 Office。
