---
name: multi-step-data-analysis
description: 把一份科研表格从原始输入推进到可复核的分析结果：清洗留痕、统计检验、图表、数字自洽的报告，并把结果按 case 的 output_contract 映射成 result.json。适用于「科研数据分析」「多步骤数据分析 Agent」这类要求可复跑、可核验的分析任务。
---

# 多步骤数据分析（可复核、可复跑）

## 什么时候用

- 输入是一份或多份科研表格（CSV/XLSX/JSON/SQLite），任务是清洗 → 统计 → 出图 → 写报告；
- 需要留下"为什么这么做"的证据（清洗规则、检验前提、口径说明），而不只是给一个结论；
- 输出要按 `case.json` 的 `output_contract` 逐字段交付。

不适用于：需要联网检索的任务、纯写作任务、以及需要未提供软件（如专用仿真器）的任务。

## 默认动作：一条命令

```sh
python3 scripts/run_analysis.py --case /input/case.json --out /app/output
```

（若环境里没有 `python3`，用 `python`；两者都失败才进入下面的失败分支。）

这一条命令会完成：读数据 → 质量画像 → 清洗并留痕 → 判定任务类型 → 统计/建模 → 出图 → 报告 → `result.json` → 自检。
**不要手工改输出文件**：所有数字都从 `stats.json` 派生，手改会破坏数字自洽，而"数字自洽"本身就是评分项。

运行结束后按这个清单核一遍（缺一项就是没做完）：

- [ ] `status` 是 `success`，或 `partial` 且每个未答字段都有原因
- [ ] `selfcheck` 没有 `MISS`，且 `contract fields unmatched` 为空
- [ ] `deliverables` 非空，`report.md` / `result.json` / `figures/` / `tables/` 都在
- [ ] `uncertainty.caveats` 已读，能在回答里复述限制
- [ ] 契约里点名的文件名（如 `figure.png`、`cleaned.csv`）确有对应产物

必看三样：

1. 命令输出的 `selfcheck:` 行——`MISS` 表示缺文件，`contract fields unmatched` 列出未匹配的契约字段；
2. `/app/output/result.json` 的 `status`、`artifacts` 与 `uncertainty`；
3. `/app/output/report.md` 的「局限与不确定性」一节。

交付物除 `result.json` 外还包括 `tables/cleaned_data.csv`（清洗后的主表）与
`tables/*.csv`（系数表、分组统计、每类指标等），便于人工逐项核对。

## 预算内怎么用（64 次模型请求 / 900 秒）

| 步骤 | 建议请求数 |
|---|---|
| 读 `case.json`、`task.md` | 1–2 |
| 跑上面的命令（必要时 `--no-figures` 或加 `--max-figures 4`） | 1 |
| 读 `result.json` + `report.md`，核对数字 | 2–3 |
| 回填/说明（仅在 `status=partial` 时） | 1–3 |

一次命令约 1–10 秒；把预算花在**复核**上，而不是重跑。只有数据格式确实超出脚本能力时才改代码，且改动要写进报告的限制里。

## 结果契约

`case.json` 里可能有 `output_contract`（字段名 → 说明）、`task_type`、`target`、`group`，也可能这些字段写在顶层。脚本两处都会读。

`result.json` 的结构（固定）：

```
case_id, status, status_reason, contract, outputs{字段: {value, source}},
headline_numbers, method{task,target,group,rationale,confidence},
data{tables,quality,cleaning,problems}, analysis{...}, figures[],
uncertainty{caveats,not_claimed}, evidence{files}, reproducibility{...}
```

- `outputs[字段].value` 是交付值，`outputs[字段].source` 指向它在 `analysis` 里的路径；
- 匹配不上的字段会写成 `{"status":"not_provided","reason":...}`，并把 `status` 降为 `partial`——**这是诚实行为，不要手工补一个猜测值**。

## 失败分支（照做，不要清零重来）

| 现象 | 处理 |
|---|---|
| `status=failed`，`status_reason` 说没有可读表格 | 检查 `/input` 下真实文件名；把 `--case` 指向实际 `case.json`，或用 `--case` 指向 `task.md` 同目录 |
| 表格读到了但列名乱码/单位混排 | 保留原始表；在报告限制里写明，不要静默改列名含义 |
| `status=partial`，某些字段 `not_provided` | 读 `outputs` 里的 `reason` 与 `available_top_level_keys`，判断是"确实没算"还是"名字对不上"；必要时读 `references/contracts.md` |
| 契约字段很多但脚本只覆盖一部分 | 交付已覆盖部分 + 在 `uncertainty` 里列未覆盖字段；**禁止**编造数值 |
| 脚本本身报错 | 先 `--no-figures` 重跑排除图形依赖；仍报错则把 traceback 写进报告限制，交付 `status=partial` 的诚实结果 |

## 提升"完整 + 严谨"的两个开关

- 契约里写明的字段与文件名都会被尽量满足；未匹配的会写进 `outputs` 的 `not_provided`，不要手工补。
- 报告与 `result.json` 同源；若某维度没有数据支撑（例如只有一列数值），脚本会写 `skipped` 而不是编一个数。

## 不允许做的事

- 不允许把平台白板/对照结果写进报告冒充自己的成绩；
- 不允许编造缺失数据、软件状态、DOI、文献；
- 不允许删除异常值后不记录（可以删除，但必须留规则与影响行数）；
- 不允许把样本内指标当作泛化指标（分类必须报交叉验证，回归必须报交叉验证 R²）。

## 需要更多细节时

按需读取，不要一次全读：

| 场景 | 文件 |
|---|---|
| 契约形状、字段匹配规则、`result.json` 逐字段说明 | `references/contracts.md` |
| 任务判定逻辑、检验选择、每个统计量的口径与前提 | `references/methods.md` |
| 报错、异常输入、性能与降级策略 | `references/troubleshooting.md` |
| 提交前自检清单、评分维度对照 | `README.md` |
