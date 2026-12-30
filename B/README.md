# B 部分：社区检测、中心性分析与稳健性检验

## 目录

- `1_代码/1_社区检测.py`：按班级运行加权 Louvain；检验偏差的网络聚类和两类偏差的关系。
- `1_代码/2_问题二与自拟问题.py`：班级/社区差异、多种中心性比较、Bootstrap、偏差分类一致性及入度组分析。
- `2_分析结果/communities_B.csv`：B 的 Louvain 社区结果，字段为 `uid,community`，社区标签采用 `C班级-编号` 格式，供 A 的问题一脚本读取。
- `2_分析结果/community_summary_B.csv`：各班级社区数、模块度和参与检测的节点数。
- `2_分析结果/nodes_bias.csv`：节点偏差及中心性字段。
- `2_分析结果/centrality_correlation_B.csv`、`centrality_agreement_B.csv`、`overestimation_by_degree_B.csv`：统计结果表。
- `2_分析结果/fig_partB.png`：分析图表。

## 运行顺序

在仓库根目录执行：

```bash
python "A部分_数据处理与问题一/1_代码/1_数据处理.py"
python "B/1_代码/1_社区检测.py"
python "A部分_数据处理与问题一/1_代码/2_问题一分析.py"
python "B/1_代码/2_问题二与自拟问题.py"
```

## 口径说明

1. 社区检测按班级分别进行，使用无向加权图；互相提名的关系计权为 2，社区编号在班级内生成。
2. 偏差统一按“感知值－实际值”计算：小于等于 -0.5 为低估，大于等于 0.5 为高估，其余为准确，与 C 页面阈值一致。
3. Degree、Betweenness、Closeness、Eigenvector 用于与 C 页面相同的四指标对照；PageRank 作为 B 的补充离线分析。
4. Kruskal–Wallis 检验报告 epsilon-squared 效应量；性别比较使用 Mann–Whitney U，检验分布差异，不将其解释为均值检验。
5. Bootstrap 仅使用有限值，并报告有效重抽样次数；多指标相关使用 Holm 方法校正。
6. B 的 Louvain 结果写入 `B/2_分析结果/communities_B.csv`，并按 A 的既有接口写入 `A部分_数据处理与问题一/2_处理后数据/communities_B.csv`。不会覆盖 A 的 `nodes.csv`、`edges.csv` 或 `network.json`。
7. C 页面当前直接读取 A 的 `network.json` 中的 `community` 字段，并未读取 B 的 Louvain 文件。因此 C 当前社区筛选仍展示 A 数据中的社区标签；要让 C 页面展示 B 的 Louvain 划分，需要 C 侧另行接入，不能仅靠修改 B 完成。
