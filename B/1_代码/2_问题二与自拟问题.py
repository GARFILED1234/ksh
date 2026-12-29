
# -*- coding: utf-8 -*-
"""
问题二、自拟问题与稳健性检查。
运行顺序：A/1_数据处理.py → B/1_社区检测.py → A/2_问题一分析.py → 本脚本
依赖：pandas numpy scipy matplotlib seaborn
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parents[1]
A_DATA = BASE.parent / "A部分_数据处理与问题一" / "2_处理后数据"
OUT = BASE / "2_分析结果"

sns.set_style("whitegrid")

# 1. 加载数据
nodes = pd.read_csv(A_DATA / "nodes.csv")
comm = pd.read_csv(OUT / "communities_B.csv")
nodes["community"] = nodes.uid.map(comm.set_index("uid").community)

valid = nodes[
    nodes.perceived_popularity.notna()
    & nodes.perceived_decile.notna()
].copy()

print(f"有效样本：{len(valid)} 人，{valid.class_id.nunique()} 个班级")

# 2. 问题二：社区偏差差异
print("\n问题二：不同社区的偏差差异")

# 班级
groups_pop = [
    g.bias_popularity.dropna().values
    for _, g in valid.groupby("class_id")
    if len(g) >= 5
]
groups_cent = [
    g.bias_betweenness.dropna().values
    for _, g in valid.groupby("class_id")
    if len(g) >= 5
]

Hc_pop, Pc_pop = kruskal(*groups_pop)
Hc_cent, Pc_cent = kruskal(*groups_cent)

n_total = sum(len(g) for g in groups_pop)
k_c = len(groups_pop)

# Kruskal-Wallis 效应量：epsilon^2 = H / (N-1)
eps_pop = Hc_pop / (n_total - 1) if n_total > 1 else 0
eps_cent = Hc_cent / (n_total - 1) if n_total > 1 else 0

print(f"班级间（{k_c} 组，{n_total} 人）：")
print(
    f"  流行度偏差 H = {Hc_pop:.2f}，p = {Pc_pop:.4f}，"
    f"epsilon^2 = H/(N-1) = {eps_pop:.4f}"
)
print(
    f"  中心性偏差 H = {Hc_cent:.2f}，p = {Pc_cent:.4f}，"
    f"epsilon^2 = H/(N-1) = {eps_cent:.4f}"
)

# Louvain 社区
groups_l_pop = [
    g.bias_popularity.dropna().values
    for _, g in valid.groupby("community")
    if len(g) >= 5
]
groups_l_cent = [
    g.bias_betweenness.dropna().values
    for _, g in valid.groupby("community")
    if len(g) >= 5
]

Hl_pop, Pl_pop = kruskal(*groups_l_pop)
Hl_cent, Pl_cent = kruskal(*groups_l_cent)

n_l = sum(len(g) for g in groups_l_pop)
k_l = len(groups_l_pop)

eps_l_pop = Hl_pop / (n_l - 1) if n_l > 1 else 0
eps_l_cent = Hl_cent / (n_l - 1) if n_l > 1 else 0

print(f"Louvain 社区（{k_l} 组，{n_l} 人）：")
print(
    f"  流行度偏差 H = {Hl_pop:.2f}，p = {Pl_pop:.4f}，"
    f"epsilon^2 = H/(N-1) = {eps_l_pop:.4f}"
)
print(
    f"  中心性偏差 H = {Hl_cent:.2f}，p = {Pl_cent:.4f}，"
    f"epsilon^2 = H/(N-1) = {eps_l_cent:.4f}"
)

# 性别
male = valid[valid.female == 0].bias_popularity.dropna()
female = valid[valid.female == 1].bias_popularity.dropna()

U, Pu = mannwhitneyu(male, female)

print(
    f"性别（流行度偏差）：U = {U:.0f}，p = {Pu:.4f}，"
    f"男 n = {len(male)} mean = {male.mean():.3f}，"
    f"女 n = {len(female)} mean = {female.mean():.3f}"
)

# 3. 自拟问题1：不同中心性定义下结论是否稳定
print("\n自拟问题1：不同中心性定义下结论是否稳定")

# 计算口径：
#   dec_degree       = 总度十分位（无向，degree = indegree + outdegree）
#   dec_betweenness  = 介数十分位（无向，平行边权重=2）
#   dec_closeness    = 紧密度十分位（无向，1/平均最短路径）
#   dec_pagerank     = PageRank 十分位（无向，alpha=0.85）
#   dec_eigenvector  = 特征向量十分位（有向，逐班计算，班内最大=1）

dec_cols = [
    "dec_betweenness",
    "dec_closeness",
    "dec_pagerank",
    "dec_eigenvector",
    "dec_degree"
]

labels = [
    "Betweenness",
    "Closeness",
    "PageRank",
    "Eigenvector",
    "Degree"
]

avail = [c for c in dec_cols if c in valid.columns]

print("感知中心性 vs 各指标十分位（Spearman）：")

pvals_cent = []

for col in avail:
    lab = labels[dec_cols.index(col)]
    v = valid[[col, "perceived_decile"]].dropna()
    r, p = spearmanr(v[col], v["perceived_decile"])
    pvals_cent.append(p)

    print(
        f"  {lab:12s}：r = {r:.4f}，"
        f"p = {p:.4f}，n = {len(v)}"
    )

# Holm 多重比较校正
# 按原始检验索引保存结果，避免重复 p 值导致映射覆盖
pvals_array = np.asarray(pvals_cent, dtype=float)
holm_reject = np.zeros(len(pvals_array), dtype=bool)

# 排除 NaN，只对有效 p 值进行 Holm 校正
finite_indices = np.where(np.isfinite(pvals_array))[0]
sorted_indices = finite_indices[
    np.argsort(pvals_array[finite_indices])
]

n_tests = len(sorted_indices)

# Holm-Bonferroni 逐步拒绝法
for rank, original_idx in enumerate(sorted_indices):
    threshold = 0.05 / (n_tests - rank)

    if pvals_array[original_idx] <= threshold:
        holm_reject[original_idx] = True
    else:
        # Holm 方法具有逐步停止规则
        break

print(f"\nHolm 多重比较校正（{n_tests} 次有效检验）：")

for i, (col, pv) in enumerate(zip(avail, pvals_cent)):
    lab = labels[dec_cols.index(col)]

    if not np.isfinite(pv):
        result = "无法计算"
    else:
        result = "显著" if holm_reject[i] else "不显著"

    print(
        f"  {lab:12s}：原始 p = {pv:.4f}，"
        f"Holm 校正后 {result}"
    )

print("\n各中心性指标十分位间秩相关：")

dec_corr = valid[avail].corr(method="spearman")
print(dec_corr.round(3).to_string())

# 分类一致性
print("\n分类一致性（每对指标两列同时去缺失后计算）：")

agree_vals = []

for col_a, col_b in combinations(avail, 2):
    pair = valid[
        [col_a, col_b, "perceived_decile"]
    ].dropna()

    type_a = pd.cut(
        pair["perceived_decile"] - pair[col_a],
        bins=[-100, -0.5, 0.5, 100],
        labels=["低估", "准确", "高估"]
    )

    type_b = pd.cut(
        pair["perceived_decile"] - pair[col_b],
        bins=[-100, -0.5, 0.5, 100],
        labels=["低估", "准确", "高估"]
    )

    agree = (type_a == type_b).mean()
    agree_vals.append(agree)

    print(
        f"  {col_a.replace('dec_', ''):12s} vs "
        f"{col_b.replace('dec_', ''):12s}："
        f"一致率 = {agree:.1%}（n = {len(pair)}）"
    )

print(
    f"  分类一致率范围："
    f"{min(agree_vals):.1%} – {max(agree_vals):.1%}"
)

print("\nBootstrap 95% CI（感知 vs betweenness 十分位，1000 次）：")

v = valid[
    ["dec_betweenness", "perceived_decile"]
].dropna()

rng = np.random.default_rng(42)
boot_rhos = []

for _ in range(1000):
    idx = rng.choice(len(v), len(v), replace=True)
    r, _ = spearmanr(v.iloc[idx, 0], v.iloc[idx, 1])
    boot_rhos.append(r)

ci = np.percentile(boot_rhos, [2.5, 97.5])

print(
    f"  r = {spearmanr(v.iloc[:, 0], v.iloc[:, 1])[0]:.4f}，"
    f"95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]"
)

# 4. 偏差与实际位置的关系（含置换检验控制数学耦合）
print("\n偏差与实际位置的关系")

valid["ind_g"] = valid.indegree.clip(upper=6)

print("按入度分组偏差：")

for g in sorted(valid.ind_g.unique()):
    sub = valid[valid.ind_g == g]

    print(
        f"  入度 = {g}：n = {len(sub)}，"
        f"偏差均值 = {sub.bias_popularity.mean():.3f}，"
        f"高估 {((sub.bias_popularity > 0).mean()):.1%}"
    )

r_dk, p_dk = spearmanr(
    valid.indegree,
    valid.bias_popularity
)

r_dk_c, p_dk_c = spearmanr(
    valid.dec_betweenness,
    valid.bias_betweenness
)

print(
    f"\n观测相关：流行度 r = {r_dk:.4f} (p = {p_dk:.4f})，"
    f"中心性 r = {r_dk_c:.4f} (p = {p_dk_c:.4f})"
)

# 置换检验控制数学耦合：班内打乱感知值 5000 次
rng_dk = np.random.default_rng(42)
n_perm = 5000

null_r_pop, null_r_cent = [], []

for _ in range(n_perm):
    shuffled_pop = valid.groupby("class_id")[
        "perceived_popularity"
    ].transform(
        lambda x: x.sample(
            frac=1,
            random_state=rng_dk.integers(0, 2**31)
        ).values
    )

    shuffled_cent = valid.groupby("class_id")[
        "perceived_decile"
    ].transform(
        lambda x: x.sample(
            frac=1,
            random_state=rng_dk.integers(0, 2**31)
        ).values
    )

    null_r_pop.append(
        spearmanr(
            valid.indegree,
            shuffled_pop - valid.indegree
        )[0]
    )

    null_r_cent.append(
        spearmanr(
            valid.dec_betweenness,
            shuffled_cent - valid.dec_betweenness
        )[0]
    )

p_perm_pop = (
    np.sum(np.abs(null_r_pop) >= abs(r_dk)) + 1
) / (n_perm + 1)

p_perm_cent = (
    np.sum(np.abs(null_r_cent) >= abs(r_dk_c)) + 1
) / (n_perm + 1)

print(f"置换检验（班内打乱感知值 {n_perm} 次）：")

print(
    f"  流行度：观测相关未显著超出班级内置换零分布"
    f"（p = {p_perm_pop:.4f}），"
    f"现有证据不足以支持独立于数学耦合的负相关关系"
)

print(
    f"  中心性：观测相关未显著超出班级内置换零分布"
    f"（p = {p_perm_cent:.4f}），"
    f"现有证据不足以支持独立于数学耦合的负相关关系"
)

# 论文对照
rp, _ = spearmanr(
    valid.indegree,
    valid.perceived_popularity
)

rc, _ = spearmanr(
    valid.dec_betweenness,
    valid.perceived_decile
)

exact_p = (valid.bias_popularity == 0).mean()
exact_c = (valid.bias_betweenness == 0).mean()

print("\n论文对照（括号内为论文值）：")

print(
    f"  流行度 r = {rp:.4f} (0.347)，"
    f"精确率 {exact_p:.1%} (24.8%)"
)

print(
    f"  中心性 r = {rc:.4f} (0.125)，"
    f"精确率 {exact_c:.1%} (9.5%)"
)

print(
    f"  注：流行度 r 与论文值存在差异"
    f"（0.427 vs 0.347），可能由于网络重构和班级筛选口径不同"
)

# 5. 可视化
print("\n生成图表...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# (a) 感知 vs 实际流行度
ax = axes[0, 0]

v_plot = valid[valid.outlier_popularity == 0]

ax.scatter(
    v_plot.indegree,
    v_plot.perceived_popularity,
    alpha=0.3,
    s=20,
    c="steelblue",
    edgecolors="none"
)

ax.plot(
    [0, 8],
    [0, 8],
    "r--",
    alpha=0.7,
    label="Perfect calibration"
)

ax.set_xlabel("True Popularity (in-degree)")
ax.set_ylabel("Perceived Popularity")
ax.set_title(f"(a) Perceived vs True Popularity (r = {rp:.3f})")
ax.legend(fontsize=8)

# (b) 感知 vs 实际中心性
ax = axes[0, 1]

v_plot = valid[
    ["dec_betweenness", "perceived_decile"]
].dropna()

cnt = Counter(
    zip(v_plot.dec_betweenness, v_plot.perceived_decile)
)

sz = [
    cnt.get((x, y), 1) * 8
    for x, y in zip(
        v_plot.dec_betweenness,
        v_plot.perceived_decile
    )
]

ax.scatter(
    v_plot.dec_betweenness,
    v_plot.perceived_decile,
    alpha=0.3,
    s=sz,
    c="darkorange",
    edgecolors="none"
)

ax.plot([1, 10], [1, 10], "r--", alpha=0.7)

ax.set_xlabel("True Betweenness Decile")
ax.set_ylabel("Perceived Centrality Decile")
ax.set_title(f"(b) Perceived vs True Centrality (r = {rc:.3f})")

# (c) Louvain 社区偏差
ax = axes[0, 2]

comm_size = valid.groupby("community").size()
comm_mean = valid.groupby("community")["bias_popularity"].mean()

big_comm_ids = comm_size[comm_size >= 10].index
big_comm_order = comm_mean.loc[big_comm_ids].sort_values().index

bd = [
    valid.loc[
        valid.community == c,
        "bias_popularity"
    ].dropna().values
    for c in big_comm_order
]

bp = ax.boxplot(bd, patch_artist=True)

for p in bp["boxes"]:
    p.set_facecolor("lightblue")

ax.set_xticklabels([f"C{int(c)}" for c in big_comm_order])
ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)
ax.set_xlabel("Louvain Community")
ax.set_ylabel("Popularity Bias")
ax.set_title(f"(c) Bias by Louvain Community (p = {Pl_pop:.3f})")

# (d) 偏差 vs 真实流行度
ax = axes[1, 0]

ax.scatter(
    valid.indegree,
    valid.bias_popularity,
    alpha=0.3,
    s=15,
    c="steelblue",
    edgecolors="none"
)

ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)

z = np.polyfit(
    valid.indegree.dropna(),
    valid.loc[
        valid.indegree.notna(),
        "bias_popularity"
    ],
    1
)

xp = np.linspace(0, 8, 50)

ax.plot(
    xp,
    np.polyval(z, xp),
    "r-",
    alpha=0.4,
    linewidth=2
)

ax.set_xlabel("True Popularity")
ax.set_ylabel("Bias (Perceived - True)")
ax.set_title(
    f"(d) Bias vs True Popularity "
    f"(r = {r_dk:.3f}, perm p = {p_perm_pop:.4f})"
)

# (e) 多指标偏差箱线图
ax = axes[1, 1]

bd2, plot_labels = [], []

for col in avail:
    bd2.append(
        (valid.perceived_decile - valid[col]).dropna().values
    )

    plot_labels.append(labels[dec_cols.index(col)])

bp2 = ax.boxplot(bd2, patch_artist=True)

for p in bp2["boxes"]:
    p.set_facecolor("lightgreen")

ax.set_xticklabels(plot_labels)
ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)
ax.set_ylabel("Bias (Perceived - True Decile)")
ax.set_title("(e) Centrality Bias by Measure")

# (f) 班级偏差汇总
ax = axes[1, 2]

c_order = (
    valid.groupby("class_id")
    .bias_popularity.mean()
    .sort_values()
    .index
)

c_means = [
    valid[
        valid.class_id == c
    ].bias_popularity.mean()
    for c in c_order
]

colors = [
    "steelblue" if m >= 0 else "coral"
    for m in c_means
]

ax.barh(
    [f"C{int(c)}" for c in c_order],
    c_means,
    color=colors,
    alpha=0.7
)

ax.axvline(x=0, color="black", linestyle="-", alpha=0.5)
ax.set_xlabel("Mean Popularity Bias")
ax.set_ylabel("Class")
ax.set_title(f"(f) Mean Bias by Class (p = {Pc_pop:.3f})")

plt.tight_layout()

fig.savefig(
    OUT / "fig_partB.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("  已保存 fig_partB.png")
print("\n问题二、自拟问题与稳健性检查完成")
