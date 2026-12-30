# 最终提交目录说明

本目录整合 A、B、C 三部分内容，作为课程作业的统一提交入口。

## 目录结构

- `0_原始数据/`：原始数据及数据说明。
- `1_代码/`：A 数据处理、A 问题一分析、B 社区检测和 B 问题二/自拟问题脚本。
- `2_处理后数据/`：统一节点表、边表、班级表、网络 JSON、B 社区划分及核对记录。
- `3_问题一结果/`：A 部分问题一的表格和图。
- `4_B部分结果/`：B 部分统计表、社区摘要和图。
- `5_可视化/`：C 部分交互可视化入口 `index.html`。

## 首次运行顺序

在本目录（本 README 所在目录）打开终端，按顺序运行：

```bash
python "1_代码/1_数据处理.py"
python "1_代码/B_社区检测.py"
python "1_代码/2_问题一分析.py"
python "1_代码/B_问题二与自拟问题.py"
```

依赖：`pandas numpy networkx scipy statsmodels matplotlib scikit-learn python-louvain seaborn openpyxl`。

安装依赖：

```bash
pip install pandas numpy networkx scipy statsmodels matplotlib scikit-learn python-louvain seaborn openpyxl
```

## 查看可视化

数据脚本运行完成后，在本目录启动本地静态服务器：

```bash
python -m http.server 8000
```

浏览器打开 `http://localhost:8000/5_可视化/`。不要直接双击 HTML 文件，否则浏览器可能阻止读取本地 JSON/CSV。

## 数据与社区口径

- C 页面从本目录的 `2_处理后数据/network.json` 读取网络数据。
- C 页面从本目录的 `2_处理后数据/communities_B.csv` 读取 B 的 Louvain 社区标签，不再使用 C 目录内的旧副本。
- B 社区文件采用 `uid,community` 两列；社区标签格式为 `C班级-编号`。
- A 原有的 `community_tmp` 保留作对照，B 的最终社区结果独立写入 `community`，不会覆盖原始网络节点和边。
- C 的偏差分类阈值：小于等于 -0.5 为低估，大于等于 0.5 为高估，其余为准确。

## 提交前检查

1. 按上述顺序运行全部脚本，确认无报错。
2. 检查 `2_处理后数据/communities_B.csv` 已生成，且社区列为 `C班级-编号` 格式。
3. 检查 `4_B部分结果/` 已生成本次运行的统计表和图。
4. 用本地服务器打开可视化，切换班级、指标、关系类型和社区筛选，确认图表正常。
5. 报告中的统计数值必须来自本次运行输出，不要继续使用旧版日志数值。

原始 A 数据、原始 A 脚本和 A 的问题一结果均保留；B 代码在最终目录内有独立副本，仓库原 B 目录也保留。
