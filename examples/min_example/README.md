# 最小调用示例（示意，不是正式案例）

这个目录只用来演示**接口与产物形态**，不代表任何正式案例的结果。

```
input/
  case.json           用例契约（task_type=regression, target=yield_pct, output_contract 5 个字段）
  task.md             任务书
  measurements.csv    40 行 × 3 列，刻意放入 1 个缺失值（"NA"）和 1 个带单位数值（"62.5 C"）
expected/
  result.json         由 run_analysis.py 在 input 上真实生成的输出，附 example_notice 标明为示例
  figures/            同一批图表（SVG，matplotlib 可用时为 PNG+PDF）
```

复跑：

```sh
python3 scripts/run_analysis.py --case examples/min_example/input/case.json --out /tmp/min-out
```

预期：

- `status: success`，契约 5 个字段全部匹配（`contract fields unmatched: none`）；
- 清洗记录 2 条：`coerce_numeric`（"62.5 C" → 62.5）、`impute_numeric`（"NA" 以中位数填补）；
- `expected/result.json` 与 `--out` 目录下的结果结构一致，仅 `generated_at`/路径不同。

如何读 `expected/result.json`：

| 字段 | 看什么 |
|---|---|
| `outputs.r2.value` / `outputs.rmse.value` | 契约要求的主指标 |
| `outputs.coefficients.value` | 系数表（估计值、标准误、t、p） |
| `data.cleaning.entries` | 每条清洗规则与影响行数 |
| `figures[]` | 图的路径、口径说明（caption）与绘图数据摘要 |
| `uncertainty` | 已声明的限制与"没有主张"的内容 |
