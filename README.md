# 多步骤数据分析 Agent · 可复核分析管线

> 分类：科研数据分析 ｜ 赛题：`agent-6aefb2fd` ｜ ARMI:2611.000076v1 ｜ [详情页](https://play.bohrium.com/challenge/agent-6aefb2fd)
>
> 玻尔 AI 产品周赛 · 第四期 · 《多步骤数据分析 Agent》参赛作品
> 一句话：把「读表 → 清洗留痕 → 统计/建模 → 出图 → 写报告 → 按契约交付」压缩成**一条可复跑的命令**，
> 并把每个数字的来源、每个假设、每条限制都写进机器可读的证据里。

---

## 1. 它解决什么问题

科研人员给 Agent 的通常不是一道干净的编程题，而是一批原始表格加一句需求。现有做法常见的失败方式很一致：

| 失败方式 | 本作品的对策 |
|---|---|
| 任务边界不清（读哪张表、算哪一列） | `case.json` 的 `task_type/target/group` 优先，其次 `task.md` 点名的列，最后才是启发式；每次判定都写 `rationale` 与 `confidence` |
| 换一份同结构数据就跑不动 | 列名规范化 + 单位/百分号/缺失哨兵数值化 + 类型自适应设计矩阵 |
| 过程不可复核，只剩结论 | 每条清洗规则记录 `before/after` 行数；`evidence/manifest.json` 存输入与代码的 sha256 |
| 关键证据缺失（清洗了多少行、按什么规则筛的） | `evidence/cleaning_log.json` + `evidence/data_quality.json`（缺失率、重复、常量列、IQR 异常值围栏） |
| 失败后无法定位 | 退出码 0/2/1 语义化；`status=partial` 时逐字段给出 `not_provided` 的原因；`run.log` 含 selfcheck 结果 |
| 数字与图、报告不一致 | 报告只从 `stats.json` 渲染，不二次计算；端到端测试断言报告里出现的 R² 与 JSON 一致 |

## 2. 一条命令

```sh
python3 scripts/run_analysis.py --case /input/case.json --out /app/output
```

运行后会得到 `result.json`（按契约交付）、`report.md` / `report.html`（人读）、`figures/`、
`tables/`（清洗后主表 + 系数表等可单独打开的 CSV）、`data_dictionary.json`、`stats.json`、
`evidence/`、`run.log`。详见 [`SKILL.md`](SKILL.md) 与
[`references/contracts.md`](references/contracts.md)。

## 3. 本地三个自测用例（真实数据、真实数字）

用 UCI 公开数据集构造，和赛题的三类固定案例同构（回归 / 分类 / 分组比较+SQL）：

| 用例 | 数据 | 结果 | 关键证据 |
|---|---|---|---|
| `examples/case-a-concrete-regression` | Concrete Compressive Strength（1030×9） | R²=**0.8088**、adj R²=**0.8072**、RMSE=**7.118** MPa、5 折 CV R²=**0.8036** | 自动识别 `age_days` 右偏 → `log1p` 变换（CV RMSE 10.381→7.214，凭交叉验证采纳）；均值基线 RMSE 16.277 → 相对降低 **56.3%**；VIF 最高 7.45 |
| `examples/case-b-wine-classification` | Wine（178×14，3 类） | 5 折 CV 准确率=**0.9552**、macro-F1=**0.9563** | 多数类基线 0.3989；混淆矩阵来自交叉验证预测；每类 P/R/F1 全部给出 |
| `examples/case-c-iris-groups-sql` | Iris + SQLite（150 行，附 `query.sql`） | 单因素方差分析 F=**1176.84**（df=2,146），p<0.001，η²=**0.9416** | SQL 结果集 3 行；每组 Jarque-Bera 正态性检查；Bonferroni 两两比较 |

复跑：

```sh
python3 scripts/run_analysis.py --case examples/case-a-concrete-regression/case.json --out /tmp/out-a
python3 examples/case-c-iris-groups-sql/build_db.py          # 案例 C 的 SQLite 由文本 CSV 生成
python3 -m unittest discover -s tests                        # 25 个测试：参考值、清洗、契约、端到端、确定性、空输入、提交格式自检
python3 scripts/preflight_text.py                            # 提交前自检：全部 UTF-8 文本、文件数与体积上限
```

> 提交物只允许 UTF-8 文本（平台预检硬性要求），因此仓库里不放 `iris.db`：它由
> `examples/case-c-iris-groups-sql/build_db.py` 在运行时从 `iris.csv` 生成。`scripts/preflight_text.py`
> 会在本地复现平台这条预检，二进制文件、超限文件、符号链接都会直接报错。

## 4. 评分维度对照（为什么值得这个分）

| 维度（分值） | 本作品的落点 | 可验证证据 |
|---|---|---|
| **实际效果（40）** | 任务判定 + 正确的统计口径；分类/回归都给交叉验证；混淆矩阵与主指标同源 | `stats.json`、`tests/test_dist.py` 的参考值测试、`report.md` 第 4 节 |
| **使用增益（25）** | 合格路径 = 1 次命令（+2~3 次核对），而不是十几步手工分析；模型内自带"均值/多数类基线"对照 | 运行日志、`result.json.headline_numbers` 与 `baseline` 字段；`SKILL.md` 的预算表 |
| **创新增益（15）** | 变换搜索由交叉验证裁决（拒绝「凭直觉加变换」）；系数 95% 置信区间；类别关联卡方 + Cramér's V；多组 Kruskal-Wallis 交叉验证；契约点名的文件按名产出；零依赖统计核心（t/F/χ²/JB/回归推断/logistic/AUC 全部自实现，不依赖 scipy/sklearn）；契约字段自动映射；`partial` 语义化降级 | `scripts/caselib/dist.py`、`output.map_contract`、`tests/` |
| **可靠体验（10）** | 空输入 → `failed` 且说明原因；读不了的 JSON/坏列 → 记录而非崩溃；图形无 matplotlib 时降级为 SVG；确定性（同输入两次结果 JSON 完全一致） | `test_pipeline_is_deterministic`、`test_missing_data_still_writes_a_result`、`references/troubleshooting.md` |
| **生态贡献（10）** | `SKILL.md` + 3 篇按需加载的 references + 3 个可跑示例 + 25 个测试 + `requirements.txt` 最小依赖 | 本仓库目录结构 |

**没有主张的东西**（写在 `result.json.uncertainty.not_claimed`）：不推断输入之外的数据、不编造对照/白板分数、
数据字典是推断值（若有官方字段字典以官方为准）。

## 5. 目录结构

```
SKILL.md                技能入口：默认动作、预算分配、失败分支、禁止事项
README.md               本文件
GITHUB_URL.txt          提交前填写的公开链接
requirements.txt        依赖声明（除 numpy/pandas 无强制第三方库）
scripts/
  run_analysis.py       入口：--case /input/case.json --out /app/output
  caselib/core.py       读取、画像、清洗、数据字典、SQLite/SQL
  caselib/dist.py       t/F/χ²/JB、Welch、ANOVA、Mann-Whitney、Pearson/Spearman、AUC
  caselib/stats.py      任务判定、OLS+推断、logistic CV、分组比较、相关性、描述统计
  caselib/viz.py        图形（matplotlib 可用则 png+pdf，否则内置 SVG）
  caselib/output.py     契约映射、report.md/html、result.json、证据清单
  preflight_text.py     提交前自检：UTF-8 文本 / 50 文件 / 500KB / 2MB / 无符号链接
references/
  contracts.md          输入/输出契约与字段匹配规则
  methods.md            任务判定、清洗口径、每个统计量的前提与口径
  troubleshooting.md    退出码、坏输入、图形降级、预算
examples/               三个本地自测用例（含 case.json / task.md / 数据）
tests/                  22 个单元与端到端测试
```

## 6. 依赖与运行环境

- Python ≥ 3.10；`numpy`、`pandas` 必需（`openpyxl` 读 `.xlsx`、`xlrd` 读旧版 `.xls` 时按需）；
- **不依赖** scipy / sklearn / matplotlib：统计量自实现，图形在无 matplotlib 时降级为 SVG；
- 无网络访问，无随机外部状态：随机种子固定 20261122。

## 7. 限制（已知且不掩饰）

1. 只覆盖表格类科研数据；PDF 正文抽取、影像/时序专用格式不在范围内，遇到会 `failed` 并说明；
2. 分类使用一对多 logistic（线性决策边界），非线性关系需要更强模型时会在 `caveats` 标注；
3. 数据字典是从列名、类型、取值推断的，不是官方字段定义；
4. 图形在无 matplotlib 环境只有 SVG（浏览器可看，但不能直接进 PPT），已在 `figures[].format` 标明；
5. 契约字段匹配靠命名规则与同义词表，**结构化契约（JSON Schema 形式）不能百分百自动匹配**，未匹配会显式列出而不是猜测。

## 8. 维护与变更

见 [`docs/changelog.md`](docs/changelog.md)。新增能力时的硬约束：不引入重量级第三方统计库、不破坏
`result.json` 顶层结构、`python3 -m unittest discover -s tests` 必须全绿。
