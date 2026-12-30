# -*- coding: utf-8 -*-
"""问题二、多中心性比较及稳健性检查。"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal, mannwhitneyu, chi2_contingency
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns

BASE = Path(__file__).resolve().parents[1]
A_DATA = BASE / "2_处理后数据"
OUT = BASE / "4_B部分结果"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)
sns.set_style("whitegrid")
# 显式注册 Windows 中文字体文件，避免字体缓存/默认 Arial 导致中文缺字
font_candidates = [
    (Path("C:/Windows/Fonts/msyh.ttc"), "Microsoft YaHei"),
    (Path("C:/Windows/Fonts/simhei.ttf"), "SimHei"),
    (Path("C:/Windows/Fonts/simsun.ttc"), "SimSun"),
]
selected_font = None
for font_path, font_name in font_candidates:
    if font_path.exists():
        try:
            font_manager.fontManager.addfont(str(font_path))
            selected_font = font_manager.FontProperties(fname=str(font_path)).get_name()
            break
        except Exception:
            continue
if selected_font is None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    selected_font = next(
        (name for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
         if name in available_fonts),
        "DejaVu Sans"
    )
plt.rcParams["font.family"] = selected_font
plt.rcParams["font.sans-serif"] = [selected_font, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
print(f"绘图字体：{selected_font}")

# 1. 读取 A 数据和 B 的社区结果
nodes = pd.read_csv(A_DATA / "nodes.csv")
comm = pd.read_csv(OUT / "communities_B.csv")
if comm["uid"].duplicated().any():
    raise ValueError("communities_B.csv 中 uid 不唯一，拒绝进行可能扩增样本的合并")
nodes = nodes.merge(
    comm[["uid", "community"]].rename(columns={"community": "community_louvain"}),
    on="uid", how="left", validate="one_to_one"
)
nodes = nodes.replace([np.inf, -np.inf], np.nan)
participants = nodes[nodes["participant"] == 1].copy()
# 人气与中心性存在不同缺失模式，分别使用各自的有效样本，避免误删仅缺少人气感知的中心性样本。
valid_pop = participants[participants["perceived_popularity"].notna()].copy()
valid_cent = participants[participants["perceived_decile"].notna()].copy()
valid_both = participants.dropna(subset=["bias_popularity", "bias_betweenness"]).copy()
valid_both = valid_both[np.isfinite(valid_both[["bias_popularity", "bias_betweenness"]]).all(axis=1)].copy()
print(f"有效参与者：人气 {len(valid_pop)} 人；中心性 {len(valid_cent)} 人；两类偏差共同有效 {len(valid_both)} 人；班级数：{participants.class_id.nunique()}")

# 2. Kruskal-Wallis 组间检验和效应量
def holm_adjust(p_values):
    """Holm-Bonferroni 校正；保留输入顺序，非有限 p 值返回 NaN。"""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, original in enumerate(order):
        running = max(running, (m - rank) * p[original])
        adjusted[original] = min(1.0, running)
    return adjusted

def kw_test(data, group_col, value_col, min_n=5):
    groups = [
        g[value_col].dropna().to_numpy(dtype=float)
        for _, g in data.groupby(group_col, dropna=True)
        if g[value_col].notna().sum() >= min_n
    ]
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g) >= min_n]
    if len(groups) < 2 or sum(map(len, groups)) <= len(groups):
        return None
    try:
        h, p = kruskal(*groups)
    except ValueError:
        return None
    n, k = sum(map(len, groups)), len(groups)
    # Kruskal-Wallis epsilon squared
    eps = max(0.0, (h - k + 1) / (n - k)) if n > k else np.nan
    return {"组数": k, "样本量": n, "H": h, "p": p, "epsilon_squared": eps}

print("\n问题二：不同班级及 Louvain 社区的偏差差异")
print("注：Kruskal-Wallis 仅纳入组内有效样本量至少 5 人的组；四项检验统一进行 Holm 校正。")
kw_rows = []
for group_col, group_name in [("class_id", "班级"), ("community_louvain", "Louvain 社区")]:
    for value_col, value_name in [
        ("bias_popularity", "流行度偏差"),
        ("bias_betweenness", "介数偏差")
    ]:
        analysis_data = valid_pop if value_col == "bias_popularity" else valid_cent
        result = kw_test(analysis_data, group_col, value_col)
        if result is None:
            print(f"{group_name}—{value_name}：有效分组不足，未执行检验")
        else:
            kw_rows.append({"分组维度": group_name, "偏差指标": value_name, **result})
if kw_rows:
    kw_table = pd.DataFrame(kw_rows)
    kw_table["p_Holm"] = holm_adjust(kw_table["p"].to_numpy())
    kw_table.to_csv(OUT / "kruskal_results_B.csv", index=False, encoding="utf-8-sig")
    print("Kruskal-Wallis 检验（p_Holm 对四项组间检验统一校正）：")
    print(kw_table.to_string(index=False))

# 性别：Mann-Whitney U 检验比较分布，不解释为均值检验
print("\n性别差异（流行度偏差）")
male = valid_pop.loc[valid_pop.female == 0, "bias_popularity"].dropna()
female = valid_pop.loc[valid_pop.female == 1, "bias_popularity"].dropna()
if len(male) and len(female):
    u, p = mannwhitneyu(male, female, alternative="two-sided")
    print(f"U={u:.1f}, p={p:.4f}; 男 n={len(male)}, 中位数={male.median():.3f}, 均值={male.mean():.3f}; "
          f"女 n={len(female)}, 中位数={female.median():.3f}, 均值={female.mean():.3f}")

# 3. 多种中心性指标下，感知—实际关系是否稳定
metrics = [
    ("degree", "度"),
    ("betweenness", "介数"),
    ("closeness", "接近"),
    ("eigenvector", "特征向量"),
    ("pagerank", "PageRank")
]
corr_rows = []
for metric, label in metrics:
    dec_col = f"dec_{metric}"
    if dec_col not in valid_cent or "perceived_decile" not in valid_cent:
        continue
    pair = valid_cent[[dec_col, "perceived_decile"]].dropna()
    if len(pair) < 3 or pair[dec_col].nunique() < 2 or pair.perceived_decile.nunique() < 2:
        r, p = np.nan, np.nan
    else:
        r, p = spearmanr(pair[dec_col], pair.perceived_decile)
    corr_rows.append({"指标": label, "字段": metric, "n": len(pair), "Spearman_r": r, "p": p})
    print(f"{label}：r={r:.4f}, p={p:.4f}, n={len(pair)}")
corr = pd.DataFrame(corr_rows)
corr.to_csv(OUT / "centrality_correlation_B.csv", index=False, encoding="utf-8-sig")

# 多重比较：中心性指标相关检验使用上方定义的 Holm 校正函数
if not corr.empty:
    corr["p_Holm"] = holm_adjust(corr.p.to_numpy())
    corr.to_csv(OUT / "centrality_correlation_B.csv", index=False, encoding="utf-8-sig")
    print("\nHolm 校正：")
    print(corr[["指标", "p", "p_Holm"]].to_string(index=False))

# 不同中心性指标的偏差类别一致性，阈值与 C 页面一致
def bias_label(x):
    return np.select([x <= -0.5, x >= 0.5], ["低估", "高估"], default="准确")

agree_rows = []
bias_metrics = [(m, label) for m, label in metrics if f"bias_{m}" in valid_cent]
for (m1, l1), (m2, l2) in combinations(bias_metrics, 2):
    pair = valid_cent[[f"bias_{m1}", f"bias_{m2}"]].dropna()
    if pair.empty:
        continue
    a = bias_label(pair[f"bias_{m1}"].to_numpy())
    b = bias_label(pair[f"bias_{m2}"].to_numpy())
    agree = float(np.mean(a == b))
    agree_rows.append({"指标一": l1, "指标二": l2, "共同样本量": len(pair), "分类一致率": agree})
agree = pd.DataFrame(agree_rows)
agree.to_csv(OUT / "centrality_agreement_B.csv", index=False, encoding="utf-8-sig")
print("\n中心性偏差分类一致性：")
if not agree.empty:
    print(agree.to_string(index=False))

# Bootstrap：个体层面重抽样，未处理班级和网络依赖，区间仅作探索性参考
print("\nBootstrap：感知中心性与介数十分位的 Spearman 相关")
boot_data = valid_cent[["dec_betweenness", "perceived_decile"]].dropna()
boot_data = boot_data[np.isfinite(boot_data).all(axis=1)]
if len(boot_data) >= 3:
    observed, _ = spearmanr(boot_data.iloc[:, 0], boot_data.iloc[:, 1])
    boot = []
    for _ in range(1000):
        idx = RNG.integers(0, len(boot_data), len(boot_data))
        sample = boot_data.iloc[idx]
        if sample.iloc[:, 0].nunique() < 2 or sample.iloc[:, 1].nunique() < 2:
            continue
        r, _ = spearmanr(sample.iloc[:, 0], sample.iloc[:, 1])
        if np.isfinite(r):
            boot.append(r)
    if boot:
        ci = np.quantile(boot, [0.025, 0.975])
        print(f"r={observed:.4f}, 95% CI=[{ci[0]:.4f}, {ci[1]:.4f}], 有效重抽样={len(boot)}/1000")
    else:
        print("有效重抽样不足，无法计算置信区间")

# 4. 两类偏差是否一致，以及入度组的同时高估比例
dual = valid_both[["bias_popularity", "bias_betweenness"]].dropna()
dual = dual[np.isfinite(dual).all(axis=1)]
if len(dual):
    r_dual, p_dual = spearmanr(dual.bias_popularity, dual.bias_betweenness)
    pop_type = bias_label(dual.bias_popularity.to_numpy())
    cent_type = bias_label(dual.bias_betweenness.to_numpy())
    print(f"\n流行度偏差与介数偏差：r={r_dual:.4f}, p={p_dual:.4f}")
    print(f"分类一致率={(pop_type == cent_type).mean():.1%}，共同高估={np.sum((pop_type=='高估') & (cent_type=='高估'))}，"
          f"共同低估={np.sum((pop_type=='低估') & (cent_type=='低估'))}")

# 同时高估仅使用两项偏差均有效的共同样本，避免将缺失值误判为“未同时高估”
dual_valid = valid_both.copy()
dual_valid["入度组"] = pd.cut(
    dual_valid.indegree, bins=[-0.5, 0.5, 2.5, 4.5, np.inf],
    labels=["0（无入度）", "1—2（低）", "3—4（中）", "5+（高）"]
)
dual_valid["同时高估"] = (
    (dual_valid.bias_popularity >= 0.5) & (dual_valid.bias_betweenness >= 0.5)
)
ct = pd.crosstab(dual_valid["入度组"], dual_valid["同时高估"]).reindex(
    ["0（无入度）", "1—2（低）", "3—4（中）", "5+（高）"], fill_value=0
)
# 输出保留所有预设组别；检验时剔除全零行列，避免空组导致卡方检验报错
ct.to_csv(OUT / "overestimation_by_degree_B.csv", encoding="utf-8-sig")
print(f"\n不同入度组的同时高估比例（两项偏差共同有效样本 N={len(dual_valid)}）：")
for group, row in ct.iterrows():
    n_group = int(row.sum())
    count = int(row.get(True, 0))
    print(f"{group}：n={n_group}, 同时高估={count}, 比例={count/n_group:.1%}" if n_group else f"{group}：无样本")
ct_test = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
if ct_test.shape[0] >= 2 and ct_test.shape[1] >= 2:
    chi2, p, _, expected = chi2_contingency(ct_test.to_numpy())
    if (expected < 5).any():
        print(f"卡方检验仅作近似参考：chi2={chi2:.3f}, p={p:.4g}；存在期望频数小于5的单元格，需谨慎解释")
    else:
        print(f"卡方检验：chi2={chi2:.3f}, p={p:.4g}")
else:
    print("列联表有效行列不足，未执行卡方检验")

# 5. 可视化：中心性相关与偏差分布
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
if not corr.empty:
    axes[0].bar(corr["指标"], corr["Spearman_r"])
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Spearman 相关系数")
    axes[0].set_title("感知中心性与实际中心性")
    axes[0].tick_params(axis="x", rotation=25)
plot_cols = [f"bias_{m}" for m, _ in metrics if f"bias_{m}" in valid_cent]
plot_labels = [label for m, label in metrics if f"bias_{m}" in valid_cent]
if plot_cols:
    sns.boxplot(data=valid_cent[plot_cols], ax=axes[1])
    axes[1].set_xticks(range(len(plot_labels)), labels=plot_labels, rotation=25)
    axes[1].set_ylabel("感知值－实际值")
    axes[1].set_title("不同中心性指标的偏差分布")
plt.tight_layout()
fig.savefig(OUT / "fig_partB.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 6. 导出 C 页面可用的节点属性；C 当前直接读取 A 的 network.json
export_cols = [
    "uid", "class_id", "participant", "community", "community_louvain", "indegree", "degree",
    "perceived_decile", "bias_popularity",
    "dec_degree", "bias_degree", "dec_betweenness", "bias_betweenness",
    "dec_closeness", "bias_closeness", "dec_eigenvector", "bias_eigenvector",
    "dec_pagerank"
]
export_cols = [c for c in export_cols if c in valid_pop.columns]
valid_pop[export_cols].to_csv(OUT / "nodes_bias.csv", index=False, encoding="utf-8-sig")
print(f"\n已导出 nodes_bias.csv（{len(valid_pop)} 行）及分析表格、图表。")
