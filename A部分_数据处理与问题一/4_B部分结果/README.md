# 社区分析与统计检验结果

本目录保存社区结构、中心性关系、偏差特征及相关稳健性检验的统计结果。

## 文件说明

- `community_summary_B.csv`：各班级的社区数量、模块度及参与检测的节点数量。
- `centrality_correlation_B.csv`：多种中心性指标下，感知中心性与实际中心性的相关结果及多重检验校正结果。
- `centrality_agreement_B.csv`：不同中心性指标对应的偏差分类一致率。
- `overestimation_by_degree_B.csv`：按入度分组统计的同时高估情况。
- `nodes_bias.csv`：节点层面的偏差及中心性属性。
- `communities_B.csv`：班级内 Louvain 社区划分结果，统一数据文件另存于 `2_处理后数据/`。
- `fig_partB.png`：相关统计结果图。

## 分析方法

社区结构采用 Louvain 算法识别；群体差异根据变量分布选用 Kruskal–Wallis 检验或 Mann–Whitney U 检验，并报告相应效应量。中心性相关采用 Spearman 秩相关，并使用 Holm 方法进行多重检验校正。稳健性分析包括 Bootstrap 置信区间和网络置换检验。

偏差分类标准统一为：偏差值小于等于 -0.5 为低估，大于等于 0.5 为高估，其余为准确。

## 数据衔接

交互式可视化页面读取 `2_处理后数据/network.json` 和 `2_处理后数据/communities_B.csv`，社区筛选与分组展示均依据该社区划分结果。
