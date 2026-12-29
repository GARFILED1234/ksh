# B部分：深入网络分析与稳健性检查

## 目录

- `1_代码/`：分析脚本
  - `1_社区检测.py`：Louvain 社区检测、偏差网络聚类、偏差双重性，输出 communities_B.csv 和 nodes_bias.csv
  - `2_问题二与自拟问题.py`：问题二（班级/社区偏差差异）、稳健性检查（Bootstrap、论文对照）、自拟问题、图表
- `2_分析结果/`：输出文件
  - `communities_B.csv`：603 节点 Louvain 社区划分 → 给 A
  - `nodes_bias.csv`：465 人偏差字段 → 给 C 可视化
  - `fig_partB.png`：六合一分面图
- `report_partB.md`：完整分析报告（含发现2、交互路径、AI使用说明）

## 运行顺序

A/1_数据处理.py → B/1_社区检测.py → A/2_问题一分析.py → B/2_问题二与自拟问题.py

## 依赖

pandas numpy networkx python-louvain scipy matplotlib seaborn
