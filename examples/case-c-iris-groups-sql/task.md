# 案例 C：鸢尾花测量值的组间比较（含 SQL）

数据以**文本 CSV** 提供（`iris.csv`，150 行）；SQLite 数据库不随包分发，先由脚本生成：

```sh
python3 examples/case-c-iris-groups-sql/build_db.py
```

生成 `iris.db`（表 `iris_measurements` 与 `species_counts`）后：

1. 读取表结构与字段语义，确认 `species` 为分组列、`petal_length_cm` 为待比较的测量值。
2. 执行随附的 `query.sql`，报告结果集。
3. 比较三个物种的花瓣长度差异：给出各组均值/中位数/离散度与检验结果。
4. 检查检验前提（正态性/方差齐性），说明为何选该检验。
5. 至少一张图支撑结论（分组箱线图或均值图）。
