# B部分向队友交付清单

## 一、给A（数据处理+问题一+报告负责人）

### 交付文件
- `for_A_bias_data.csv`：465人 × 13列

### 字段说明
| 字段 | 含义 | 类型 |
|------|------|------|
| id | 学生编号 | int |
| class | 班级（1-12, 71） | float |
| female | 0=男, 1=女 | float |
| true_pop | 真实流行度（入度） | float |
| perc_pop | 感知流行度 | float |
| pop_bias | 流行度偏差（感知-真实） | float |
| pop_bias_abs | 偏差绝对值 | float |
| perc_cent | 感知中心性十分位（1-10） | float |
| betweenness_decile | 真实介数中心性十分位 | float |
| cent_bias_bw | 中心性偏差（感知-真实betweenness） | float |
| cent_bias_bw_abs | 中心性偏差绝对值 | float |
| louvain_comm | Louvain社区ID（0-13） | int |
| deg_group | 入度分组（0(孤立)/1-2(低)/3-4(中)/5+(高)） | category |

### A可以用这些字段做什么
- 直接与问题一的度/介数分析合并
- 用 `pop_bias` 做"谁高估/低估"的个体画像
- 用 `louvain_comm` 做细粒度社区分析
- 用 `deg_group` 做分组统计

### B需要A提供
- `indegree`/`outdegree` 最终清洗逻辑确认
- 问题一分析结果（高估/低估者的个体特征），用于B的发现2交叉验证
- 报告中的参考文献列表（B会引用PNAS论文和其他网络分析文献）

---

## 二、给C（可视化系统+问题三+PPT）

### 交付文件
- `for_C_communities.csv`：568节点社区划分
- `for_C_bias_viz.csv`：465人偏差+属性

### 字段说明（`for_C_communities.csv`）
| 字段 | 含义 |
|------|------|
| node_id | 节点ID，与graph_edges.csv的from/to对应 |
| louvain_community | Louvain社区ID（0-13） |

### 字段说明（`for_C_bias_viz.csv`）
| 字段 | 含义 | 可视化用途 |
|------|------|-----------|
| id | 学生编号 | 节点标识 |
| class | 班级 | 颜色编码/过滤 |
| louvain_comm | Louvain社区 | 社区过滤下拉框 |
| pop_bias | 流行度偏差 | **节点颜色**：红(+)/蓝(-)发散色阶 |
| cent_bias_bw | 中心性偏差 | 节点边框色 |
| true_pop | 真实入度 | 节点大小 |
| betweenness_decile | 介数中心性十分位 | 属性视图 |
| deg_group | 入度分组 | 分组过滤/颜色 |

### 视觉编码建议
1. **节点-链接图**：节点颜色→pop_bias（红高估/蓝低估），白色=准确
2. **矩阵视图**：单元格颜色→cent_bias_bw
3. **属性视图**：散点图（pop_bias vs true_pop）+ 柱状图（按class/louvain_comm聚合）
4. **社区过滤**：下拉框绑定louvain_comm字段
5. **指标切换**：切换betweenness/closeness/pagerank/eigen十分位（对应论文数据中的decile_*_class列）

### B需要C提供
- 可视化系统是否支持加载外部CSV作为节点属性
- Louvain社区ID的显示格式（数字还是自定义标签）
- 系统截图（至少3张），用于B的交互路径描述

---

## 三、B部分文件目录

| 文件 | 类型 | 说明 |
|------|------|------|
| `partB_final.py` | Python | 主要分析脚本 |
| `partB_extra.py` | Python | 补充分析（网络聚类+偏差双重性） |
| `fig_partB_final.png` | 图片 | 最终6合1图表 |
| `for_A_bias_data.csv` | CSV | 给A的数据 |
| `for_C_communities.csv` | CSV | 给C的社区划分 |
| `for_C_bias_viz.csv` | CSV | 给C的偏差数据 |
| `partB_report.md` | Markdown | 分析报告文字（待更新） |
| `graph_edges.csv` | 原始数据 | 边数据 |
| `node_level_data.csv` | 原始数据 | 节点数据 |

---

## 四、B部分核心发现（供队友参考）

### 发现2：中心性偏差具有网络聚类效应（自拟问题2）
- 朋友间中心性偏差比随机更相似（置换检验p=0.002）
- 但流行度偏差无此效应（p=1.0）
- 暗示中心性偏差可能通过社交网络传播

### 发现2b：偏差双重性在高度节点中解耦（自拟问题3）
- 整体上流行度偏差与中心性偏差弱正相关（rho=0.097, p=0.037）
- 但高度节点（入度5+）中仅1.9%同时对两者都高估
- 而在孤立节点中38.9%同高估
- 说明网络位置改变了偏差的结构关系
