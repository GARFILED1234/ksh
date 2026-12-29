# B部分：深入网络分析与稳健性检查

## 目录

- `1_code/`：分析脚本
  - `1_社区检测.py`：Louvain 社区检测（random_state=42，Q=0.901，ARI=0.972）、偏差网络聚类（置换检验）、偏差双重性（卡方检验）
  - `2_问题二与自拟问题.py`：问题二（班级/社区偏差差异 + 效应量）、自拟问题1（分类一致性 + Bootstrap）、偏差-实际位置关系（置换检验控制数学耦合）、论文对照、图表
- `2_分析结果/`：输出文件
  - `communities_B.csv`：603 节点 Louvain 社区划分 → 给 A
  - `nodes_bias.csv`：465 人偏差字段 → 给 C 可视化
  - `fig_partB.png`：六合一分面图（300 dpi）
  - `output_1_community.txt`：脚本1终端输出
  - `output_2_question2.txt`：脚本2终端输出
- `report_partB.md`：完整分析报告

## 运行顺序

A/1_数据处理.py → B/1_社区检测.py → A/2_问题一分析.py → B/2_问题二与自拟问题.py

## 依赖

pandas numpy networkx python-louvain scipy scikit-learn matplotlib seaborn
