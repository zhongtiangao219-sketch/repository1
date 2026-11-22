# 排错与降级

## 1. 退出码与状态

| 退出码 | 含义 | 怎么办 |
|---|---|---|
| 0 | 已写出 `result.json`（`success` 或 `partial`） | 读 `status` 与 `selfcheck` 行 |
| 2 | 输入目录里没有可读表格，`result.json` 记为 `failed` 并说明原因 | 核对 `/input` 文件名与 `--case` 指向 |
| 1 | 脚本自身异常（理论上不该出现） | 保留 traceback，写进报告限制，按 `partial` 交付 |

`status=partial` 的两种常见原因：契约字段未匹配（`outputs[*].status=not_provided`）、或输入文件有读取问题（`data.problems`）。

## 2. 常见输入问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `no readable tabular data` | 目录里只有 PDF/图片/压缩包 | 若确实无法读，交付 `failed` + 说明；不要伪造表格 |
| 表格行数远小于预期 | 分隔符不是逗号 | 改后缀为 `.tsv`，或把文件重存为 CSV |
| 列名变 `Unnamed: 0` | 首行是数据、表头缺失 | 在报告里说明；必要时用 `--case` 指向已加表头的副本（副本要放进提交目录） |
| 数值列被读成文本 | 混入单位、千分位、全角字符 | 清洗阶段的 `coerce_numeric` 会尝试；仍失败的列会在 `data_dictionary.json` 里保持文本类型，需在限制中写明 |
| Excel 报 `xlrd` 缺失 | `.xls` 需要 `xlrd` | `pip install xlrd`；离线环境请让平台在 `environment/resources.yaml` 里提供 |
| SQLite 表为空 | 表在别的库文件里 | 检查同目录是否还有 `.db`；脚本按目录扫描 |

## 3. 图形降级

- matplotlib 不可用（本地常见，评测环境通常有）：自动改用内置 SVG 渲染器，日志会写
  `figure_renderer: built-in SVG`；图仍然存在、有标题刻度与图注，可用浏览器打开；
- 即便完全不想出图：`--no-figures`，但**这会丢分**（图是评分项之一），除非正在排错；
- 图数量上限 `--max-figures`（默认 6），避免图太多冲淡结论。

## 4. 契约字段没匹配上

`outputs[字段]` 里的提示结构：

```json
{"status": "not_provided",
 "reason": "no analysis output matches this contract field",
 "available_top_level_keys": ["analysis", "cleaning", "figures", "quality"]}
```

处理顺序：

1. 看 `analysis` 里是否已算出等价量（如契约要 `mean_absolute_error`，而结果在 `analysis.model.mae`）；
2. 若确实没算，在 `uncertainty.caveats` 写明"未交付字段 + 原因"，不要填猜测值；
3. 只在这两种情况下才改代码，并在报告「方法」一节记录改动。

## 5. 预算与性能

- 一次完整运行：小表（<1 万行）通常 <5 秒；回归含交叉验证仍在秒级；
- 分类的交叉验证按"最小类样本数"限制折数，样本极少时自动降到 2 折；
- 大表（>10 万行）建议先抽样或加 `--max-figures 3`，但抽样必须写进限制；
- 全部计算是单进程、无网络、无随机性（除固定种子），可重复。

## 6. 需要人工介入的信号

- `method.confidence=low`：没有任何显式任务声明，目标列是猜的；
- `data.problems` 非空：有文件读失败；
- `diagnostics.rank_deficient=true`：设计矩阵共线，系数不可单独解释；
- `baseline.majority_share` 很高（如 >0.9）：分类"看起来准"其实是数据不平衡，结论要谨慎。
