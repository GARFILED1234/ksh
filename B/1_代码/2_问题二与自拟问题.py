# -*- coding: utf-8 -*-
"""
Question 2, robustness checks, and self-proposed questions:
between-class/community bias differences, centrality measure robustness,
bootstrap, Dunning-Kruger effect, replication check, visualization.
Run order: A/1_data_processing.py -> B/1_community_detection.py -> A/2_question1.py -> this script
Dependencies: pandas numpy scipy matplotlib seaborn

Output: fig_partB.png  (6-panel figure, 300 dpi)
"""
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

BASE = Path(__file__).resolve().parents[1]
A_DATA = BASE.parent / "A部分_数据处理与问题一" / "2_处理后数据"
OUT = BASE / "2_分析结果"

# ---- font ----
font_path = "C:\\Windows\\Fonts\\msyh.ttc"
fm.fontManager.addfont(font_path)
prop = fm.FontProperties(fname=font_path)
plt.rcParams["font.family"] = prop.get_name()
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

# ============================================================
# 1. Load data
# ============================================================
nodes = pd.read_csv(A_DATA / "nodes.csv")
comm = pd.read_csv(OUT / "communities_B.csv")
nodes["community"] = nodes.uid.map(comm.set_index("uid").community)

valid = nodes[nodes.perceived_popularity.notna() & nodes.perceived_decile.notna()].copy()
print(f"Valid sample: {len(valid)} participants, {valid.class_id.nunique()} classes")

# ============================================================
# 2. Question 2: bias differences across communities
# ============================================================
print("\n" + "=" * 60)
print("Question 2: Bias differences across communities")
print("=" * 60)

# by class
groups_pop = [g.bias_popularity.dropna().values
              for _, g in valid.groupby("class_id") if len(g) >= 5]
groups_cent = [g.bias_betweenness.dropna().values
               for _, g in valid.groupby("class_id") if len(g) >= 5]
Hc_pop, Pc_pop = kruskal(*groups_pop)
Hc_cent, Pc_cent = kruskal(*groups_cent)
print(f"By class: popularity bias H = {Hc_pop:.2f}, p = {Pc_pop:.4f}")
print(f"          centrality bias H = {Hc_cent:.2f}, p = {Pc_cent:.4f}")

# by Louvain community
groups_l_pop = [g.bias_popularity.dropna().values
                for _, g in valid.groupby("community") if len(g) >= 5]
groups_l_cent = [g.bias_betweenness.dropna().values
                 for _, g in valid.groupby("community") if len(g) >= 5]
Hl_pop, Pl_pop = kruskal(*groups_l_pop)
Hl_cent, Pl_cent = kruskal(*groups_l_cent)
print(f"By Louvain: popularity bias H = {Hl_pop:.2f}, p = {Pl_pop:.4f}")
print(f"            centrality bias H = {Hl_cent:.2f}, p = {Pl_cent:.4f}")

# gender
male = valid[valid.female == 0].bias_popularity.dropna()
female = valid[valid.female == 1].bias_popularity.dropna()
U, Pu = mannwhitneyu(male, female)
print(f"Gender (popularity bias): U = {U:.0f}, p = {Pu:.4f}, "
      f"male mean = {male.mean():.3f}, female mean = {female.mean():.3f}")

# ============================================================
# 3. Self-proposed 1: centrality measure robustness
# ============================================================
print("\n" + "=" * 60)
print("Self-proposed 1: Robustness across centrality measures")
print("=" * 60)

dec_cols = ["dec_betweenness", "dec_closeness", "dec_pagerank", "dec_eigenvector"]
labels = ["Betweenness", "Closeness", "PageRank", "Eigenvector"]

print("Perceived centrality vs each true decile (Spearman):")
for col, lab in zip(dec_cols, labels):
    v = valid[[col, "perceived_decile"]].dropna()
    r, p = spearmanr(v[col], v["perceived_decile"])
    print(f"  {lab:12s}: r = {r:.4f}, p = {p:.4f}, n = {len(v)}")

# cross-measure bias correlation
bias_df = pd.DataFrame({
    col.replace("dec_", "bias_"): valid.perceived_decile - valid[col]
    for col in dec_cols
})
bias_corr = bias_df.corr(method="spearman")
mean_cross = bias_corr.values[np.triu_indices_from(bias_corr.values, 1)].mean()
print(f"\nMean cross-measure bias correlation: {mean_cross:.3f}")

print("Over-/under-estimation by measure:")
for col, lab in zip(dec_cols, labels):
    bias = valid.perceived_decile - valid[col]
    print(f"  {lab:12s}: over {(bias > 0).mean():.1%}, "
          f"under {(bias < 0).mean():.1%}, mean {bias.mean():.3f}")

# Bootstrap
print("\nBootstrap 95% CI (perceived vs betweenness decile, 1000 reps):")
v = valid[["dec_betweenness", "perceived_decile"]].dropna()
rng = np.random.default_rng(42)
boot_rhos = []
for _ in range(1000):
    idx = rng.choice(len(v), len(v), replace=True)
    r, _ = spearmanr(v.iloc[idx, 0], v.iloc[idx, 1])
    boot_rhos.append(r)
ci = np.percentile(boot_rhos, [2.5, 97.5])
print(f"  r = {spearmanr(v.iloc[:, 0], v.iloc[:, 1])[0]:.4f}, "
      f"95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]")

# ============================================================
# 4. Dunning-Kruger and replication check
# ============================================================
print("\n" + "=" * 60)
print("Dunning-Kruger effect & replication check")
print("=" * 60)

valid["ind_g"] = valid.indegree.clip(upper=6)
print("Bias by in-degree group:")
for g in sorted(valid.ind_g.unique()):
    sub = valid[valid.ind_g == g]
    print(f"  in-degree = {g}: n = {len(sub)}, mean bias = {sub.bias_popularity.mean():.3f}, "
          f"over-estimate {((sub.bias_popularity > 0).mean()):.1%}")

r_dk, p_dk = spearmanr(valid.indegree, valid.bias_popularity)
r_dk_c, p_dk_c = spearmanr(valid.dec_betweenness, valid.bias_betweenness)
print(f"\nDunning-Kruger: popularity r = {r_dk:.4f} (p = {p_dk:.4f}), "
      f"centrality r = {r_dk_c:.4f} (p = {p_dk_c:.4f})")

# replication
rp, _ = spearmanr(valid.indegree, valid.perceived_popularity)
rc, _ = spearmanr(valid.dec_betweenness, valid.perceived_decile)
exact_p = (valid.bias_popularity == 0).mean()
exact_c = (valid.bias_betweenness == 0).mean()
print(f"Replication (paper values in parens):")
print(f"  popularity r = {rp:.4f} (0.347), exact {exact_p:.1%} (24.8%)")
print(f"  centrality r = {rc:.4f} (0.125), exact {exact_c:.1%} (9.5%)")

# ============================================================
# 5. Visualization
# ============================================================
print("\nGenerating figure...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# (a) Perceived vs true popularity
ax = axes[0, 0]
v = valid[valid.outlier_popularity == 0]
ax.scatter(v.indegree, v.perceived_popularity, alpha=0.3, s=20,
           c="steelblue", edgecolors="none")
ax.plot([0, 8], [0, 8], "r--", alpha=0.7, label="Perfect calibration")
ax.set_xlabel("True Popularity (in-degree)")
ax.set_ylabel("Perceived Popularity")
ax.set_title(f"(a) Perceived vs True Popularity (r = {rp:.3f})")
ax.legend(fontsize=8)

# (b) Perceived vs true centrality
ax = axes[0, 1]
v = valid[["dec_betweenness", "perceived_decile"]].dropna()
cnt = Counter(zip(v.dec_betweenness, v.perceived_decile))
sz = [cnt.get((x, y), 1) * 8 for x, y in zip(v.dec_betweenness, v.perceived_decile)]
ax.scatter(v.dec_betweenness, v.perceived_decile, alpha=0.3, s=sz,
           c="darkorange", edgecolors="none")
ax.plot([1, 10], [1, 10], "r--", alpha=0.7)
ax.set_xlabel("True Betweenness Decile")
ax.set_ylabel("Perceived Centrality Decile")
ax.set_title(f"(b) Perceived vs True Centrality (r = {rc:.3f})")

# (c) Louvain community bias
ax = axes[0, 2]
comm_means = valid.groupby("community").bias_popularity.mean().sort_values()
big_comms = comm_means.index[valid.groupby("community").size() >= 10]
bd = [valid[valid.community == c].bias_popularity.dropna().values for c in big_comms]
bp = ax.boxplot(bd, patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor("lightblue")
ax.set_xticklabels([f"C{int(c)}" for c in big_comms])
ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)
ax.set_xlabel("Louvain Community")
ax.set_ylabel("Popularity Bias")
ax.set_title(f"(c) Bias by Louvain Community (p = {Pl_pop:.3f})")

# (d) Dunning-Kruger
ax = axes[1, 0]
ax.scatter(valid.indegree, valid.bias_popularity, alpha=0.3, s=15,
           c="steelblue", edgecolors="none")
ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)
z = np.polyfit(valid.indegree.dropna(),
               valid.loc[valid.indegree.notna(), "bias_popularity"], 1)
xp = np.linspace(0, 8, 50)
ax.plot(xp, np.polyval(z, xp), "r-", alpha=0.4, linewidth=2)
ax.set_xlabel("True Popularity")
ax.set_ylabel("Bias (Perceived - True)")
ax.set_title(f"(d) Dunning-Kruger Effect (r = {r_dk:.3f}, p < 0.001)")

# (e) Multi-measure bias boxplot
ax = axes[1, 1]
bd2 = []
for col in dec_cols:
    bd2.append((valid.perceived_decile - valid[col]).dropna().values)
bp2 = ax.boxplot(bd2, patch_artist=True)
for p in bp2["boxes"]:
    p.set_facecolor("lightgreen")
ax.set_xticklabels(labels)
ax.axhline(y=0, color="r", linestyle="--", alpha=0.5)
ax.set_ylabel("Bias (Perceived - True Decile)")
ax.set_title(f"(e) Centrality Bias by Measure (mean corr = {mean_cross:.2f})")

# (f) Class-level bias summary
ax = axes[1, 2]
c_order = valid.groupby("class_id").bias_popularity.mean().sort_values().index
c_means = [valid[valid.class_id == c].bias_popularity.mean() for c in c_order]
colors = ["steelblue" if m >= 0 else "coral" for m in c_means]
ax.barh([f"C{int(c)}" for c in c_order], c_means, color=colors, alpha=0.7)
ax.axvline(x=0, color="black", linestyle="-", alpha=0.5)
ax.set_xlabel("Mean Popularity Bias")
ax.set_ylabel("Class")
ax.set_title(f"(f) Mean Bias by Class (p = {Pc_pop:.3f})")

plt.tight_layout()
fig.savefig(OUT / "fig_partB.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print(f"  Saved fig_partB.png")

print("\n" + "=" * 60)
print("Analysis complete")
print("=" * 60)
