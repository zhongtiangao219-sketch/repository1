# 契约：输入怎么读、输出怎么交

## 1. 输入约定

评测时输入目录固定为 `/input`，其中至少有：

| 文件 | 必需 | 说明 |
|---|---|---|
| `case.json` | 是 | 用例元信息：`case_id`、可能含 `task_type` / `target` / `group` / `output_contract` |
| `task.md` | 是 | 自然语言任务书；脚本用它做关键词兜底，并允许从正文里识别被点名的列 |
| 数据文件 | 是 | `.csv .tsv .txt .json .jsonl .xlsx .xls .sqlite .db` 之一或多种；可含 `.sql` 查询文件 |

`case.json` 的三种合法写法（脚本都支持）：

```json
{ "case_id": "c1", "task_type": "regression", "target": "y",
  "output_contract": { "r2": "...", "coefficients": "...", "figures": "..." } }
```

```json
{ "case_id": "c1",
  "output_contract": { "fields": [ {"name": "r2"}, {"name": "figures"} ] } }
```

```json
{ "case_id": "c1",
  "output_contract": { "r2": {"description": "...", "type": "float"} } }
```

读取优先级：`output_contract` 里的声明 > 顶层 `task_type` / `target` / `group` > `task.md` 措辞 > 列类型启发式。
每次判定都写进 `result.json.method.rationale`，并在 `method.confidence` 标注 `high/medium/low`。

## 2. 输出约定

输出目录 `/app/output`（可用 `--out` 改），固定形态：

```
result.json            机器可读的最终答案（见下）
stats.json             分析结果全集（result.json.analysis 的来源）
data_dictionary.json   字段字典（名称/类型/角色/缺失率/取值范围/单位提示）
report.md / report.html 人读的报告（数字全部来自 stats.json）
figures/               图表（matplotlib 可用时 png+pdf，否则 svg）
tables/cleaned_data.csv  清洗后的主表（可与原始表逐行核对）
tables/*.csv           系数表 / 标准化系数 / 分组统计 / 每类指标 / 相关对
run.log                运行日志（含 selfcheck 结果）
evidence/
  cleaning_log.json    每条清洗规则、影响行数、说明
  data_quality.json    质量画像：缺失、重复、空列、常量列、异常值围栏
  manifest.json        输入与代码的 sha256、日志摘要、生成时间
```

`result.json` 必含：

| 字段 | 含义 |
|---|---|
| `case_id` | 原样回传，来自 `case.json` 或输入目录名（后者会在 `notes` 里说明） |
| `status` | `success` / `partial` / `failed`；契约字段有未匹配即为 `partial` |
| `outputs` | 按契约字段名组织的交付值：`{value, source}` 或 `{status:"not_provided", reason}` |
| `headline_numbers` | 主指标（R²、CV 准确率、p 值等），供快速核对 |
| `method` | 任务判定结果与依据、置信度 |
| `analysis` | 全量结果（系数表、诊断、分组比较、相关结构、SQL 结果） |
| `figures` | 图清单：id/kind/title/path/format/caption/plotted |
| `uncertainty` | `caveats`（已知限制）与 `not_claimed`（明确没有主张的东西） |
| `artifacts` | 可单独打开的表格产物（name/path/format/rows/note） |
| `evidence` | 证据文件路径与 sha256 |
| `reproducibility` | 复现命令、随机种子、环境指纹 |

## 3. 契约字段是怎么匹配到的

`scripts/caselib/output.py` 里的 `map_contract` 按以下顺序解析每个字段名（全部小写、去掉非字母数字后比较）：

1. **叶子名精确匹配**：`r2` → `analysis.model.r2`；
2. **整路径精确匹配**：`sql_results` → `sql.queries`（路径归一化后为 `sqlqueries`）；
3. **同义词表**：`accuracy→cv_accuracy`、`mae→mean_absolute_error`、`figures→figures`、`cleaning_log→cleaning` 等；
4. **包含匹配**：`cv_accuracy` 优先于 `accuracy`（共享前缀更长的胜出）。

全部失败才写 `not_provided`，并把顶层可用键列在 `reason.available_top_level_keys` 里，方便人工判断是"没算"还是"名字对不上"。

## 4. 交付清单（提交给平台时）

```
SKILL.md                技能入口（本文件所在目录的根）
README.md               作品说明、评分对照、限制
GITHUB_URL.txt          第一行 GitHub 公开链接（提交前用未登录窗口验证可打开）
requirements.txt        额外依赖（本作品除 numpy/pandas 外无强制依赖）
scripts/                分析管线（run_analysis.py + caselib/）
references/             按需加载的方法与排错说明
examples/               三个本地可跑的自测用例
tests/                  单元测试 + 端到端测试
```

平台运行方式（见题面 Runtime contract）：把本目录安装到 `/skills/weekly-skill`，对每个固定案例执行
`/input/case.json` → `/app/output/result.json`，预算 64 次模型请求 / 900 秒 / 单响应 16384 tokens；
本作品的目标是让"合格路径"只需要 1 次命令调用。
