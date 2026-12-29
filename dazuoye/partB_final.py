"""
B部分：深入网络分析（最终版）
—— 网络构建、多种中心性、Louvain社区检测
—— 问题二、自拟问题、稳健性检查
"""
import pandas as pd
import numpy as np
import networkx as nx
import community as community_louvain
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from collections import Counter

# ---- 中文字体（直接指定ttf路径）----
font_path = 'C:\\Windows\\Fonts\\msyh.ttc'
fm.fontManager.addfont(font_path)
prop = fm.FontProperties(fname=font_path)
plt.rcParams['font.family'] = prop.get_name()
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

print("=" * 60)
print("B部分：深入网络分析（最终版）")
print("=" * 60)

# ============================================================
# 1. 加载数据 & 构建网络
# ============================================================
print("\n[1/6] 加载数据...")

edges = pd.read_csv(r"D:\可视化\dazuoye\graph_edges.csv")
node_df = pd.read_csv(r"D:\可视化\dazuoye\node_level_data.csv")
df = pd.read_csv(r"C:\Users\30484\Downloads\pnas.2420334122.sd01.csv", sep=";")

print(f"  边: {len(edges)}条, 节点: {len(node_df)}个")

# 构建有向图
G = nx.DiGraph()
for _, row in edges.iterrows():
    G.add_edge(int(row.iloc[0]), int(row.iloc[1]))
G_undirected = G.to_undirected()
print(f"  网络: {G.number_of_nodes()}节点, {G.number_of_edges()}条边")

# ============================================================
# 2. 计算中心性
# ============================================================
print("\n[2/6] 计算中心性...")

betweenness = nx.betweenness_centrality(G)
try:
    eigen = nx.eigenvector_centrality(G, max_iter=500)
except:
    eigen = nx.eigenvector_centrality_numpy(G)
pagerank = nx.pagerank(G)
closeness = nx.closeness_centrality(G)

# ============================================================
# 3. Louvain社区检测
# ============================================================
print("\n[3/6] Louvain社区检测...")

partition = community_louvain.best_partition(G_undirected)
n_communities = len(set(partition.values()))
sizes = Counter(partition.values())
print(f"  检测到 {n_communities} 个社区, 规模 min={min(sizes.values())}, max={max(sizes.values())}")

# 构建分析数据集
mask = df['popularity'].notna() & df['decile_centrality'].notna()
ana = df[mask].copy()

ana['true_pop'] = ana['indegree']
ana['perc_pop'] = ana['popularity']
ana['perc_cent'] = ana['decile_centrality']
ana['pop_bias'] = ana['perc_pop'] - ana['true_pop']
ana['pop_bias_abs'] = ana['pop_bias'].abs()
ana['cent_bias_bw'] = ana['perc_cent'] - ana['betweenness_decile']
ana['cent_bias_bw_abs'] = ana['cent_bias_bw'].abs()

ana['louvain_comm'] = ana['id'].map(partition)
ana['my_betweenness'] = ana['id'].map(betweenness)
ana['my_eigen'] = ana['id'].map(eigen)
ana['my_pagerank'] = ana['id'].map(pagerank)
ana['my_closeness'] = ana['id'].map(closeness)

print(f"  有效样本: {len(ana)}人")

# 验证自算 vs 论文
print("\n  自算vs论文预计算值(Spearman):")
for name, my_col, paper_col in [
    ('betweenness', 'my_betweenness', 'betweenness_decile'),
    ('eigen', 'my_eigen', 'eigen_decile'),
    ('pagerank', 'my_pagerank', 'pagerank_decile'),
    ('closeness', 'my_closeness', 'closeness_decile'),
]:
    valid = ana[[my_col, paper_col]].dropna()
    if len(valid) > 10:
        r, p = stats.spearmanr(valid[my_col], valid[paper_col])
        print(f"    {name:12s}: rho={r:.4f}, p={p:.4f}")

# ============================================================
# 4. 问题二：社区偏差差异
# ============================================================
print("\n[4/6] 问题二：社区偏差差异")

# Louvain社区
comm_bias = ana.groupby('louvain_comm').agg(
    n=('pop_bias','count'), pop_bias=('pop_bias','mean'),
    cent_bias=('cent_bias_bw','mean')
).round(3)
print("\n  Louvain社区(规模>=10):")
print(comm_bias[comm_bias['n']>=10].to_string())

groups_l = [g['pop_bias'].dropna().values for _,g in ana.groupby('louvain_comm') if len(g)>=5]
H_l, P_l = stats.kruskal(*groups_l)
print(f"  Kruskal-Wallis(Louvain): 流行度H={H_l:.3f} p={P_l:.4f}")

# 班级(作为社区对比)
groups_c = [g['pop_bias'].dropna().values for _,g in ana.groupby('class') if len(g)>=5]
H_c, P_c = stats.kruskal(*groups_c)
print(f"  Kruskal-Wallis(班级):   流行度H={H_c:.3f} p={P_c:.4f}")

# 性别
male = ana[ana['female']==0]['pop_bias'].dropna()
female = ana[ana['female']==1]['pop_bias'].dropna()
U, Pu = stats.mannwhitneyu(male, female)
print(f"  性别: U={U:.1f} p={Pu:.4f} (男n={len(male)} mean={male.mean():.3f}, 女n={len(female)} mean={female.mean():.3f})")

# ============================================================
# 5. 自拟问题 + 稳健性
# ============================================================
print("\n[5/6] 自拟问题 + 稳健性检查")

ctypes = ['betweenness','closeness','pagerank','eigen']
ct_labels = {'betweenness':'Betweenness','closeness':'Closeness','pagerank':'PageRank','eigen':'Eigenvector'}

# 感知-实际相关
print("\n  感知中心性 vs 各指标十分位:")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        v = ana[[col,'perc_cent']].dropna()
        r,p = stats.spearmanr(v[col], v['perc_cent'])
        print(f"    {ct_labels[ct]:12s}: rho={r:.4f}, p={p:.4f}")

# 偏差跨指标相关
bias_df = pd.DataFrame({
    f'{ct}_bias': ana['perc_cent'] - ana[f'{ct}_decile']
    for ct in ctypes if f'{ct}_decile' in ana.columns
})
bias_corr = bias_df.corr(method='spearman')
mean_cross = bias_corr.values[np.triu_indices_from(bias_corr.values,1)].mean()
print(f"\n  偏差跨指标平均相关: {mean_cross:.3f}")
print(bias_corr.round(3).to_string())

# 高估/低估
print("\n  各指标高估/低估比例:")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bias = ana['perc_cent'] - ana[col]
        print(f"    {ct_labels[ct]:12s}: 高估={(bias>0).mean()*100:.1f}% "
              f"低估={(bias<0).mean()*100:.1f}% 均值={bias.mean():.3f}")

# Bootstrap
print("\n  Bootstrap 95%CI (感知vs betweenness, 1000次):")
v = ana[['betweenness_decile','perc_cent']].dropna()
boot_rhos = []
np.random.seed(42)
for _ in range(1000):
    idx = np.random.choice(len(v), len(v), replace=True)
    r,_ = stats.spearmanr(v.iloc[idx,0], v.iloc[idx,1])
    boot_rhos.append(r)
ci = np.percentile(boot_rhos, [2.5, 97.5])
print(f"    rho={stats.spearmanr(v.iloc[:,0],v.iloc[:,1])[0]:.4f}, 95%CI=[{ci[0]:.4f}, {ci[1]:.4f}]")

# Dunning-Kruger
r_dk, p_dk = stats.spearmanr(ana['true_pop'], ana['pop_bias'])
r_dk_c, p_dk_c = stats.spearmanr(ana['betweenness_decile'].dropna(),
                                  ana.loc[ana['betweenness_decile'].notna(),'cent_bias_bw'])
print(f"\n  Dunning-Kruger: 流行度rho={r_dk:.4f}(p={p_dk:.4f}), 中心性rho={r_dk_c:.4f}(p={p_dk_c:.4f})")

# 与论文对照
rp, pp = stats.spearmanr(ana['true_pop'].dropna(), ana.loc[ana['true_pop'].notna(),'perc_pop'])
rc, pc = stats.spearmanr(ana['betweenness_decile'].dropna(),
                          ana.loc[ana['betweenness_decile'].notna(),'perc_cent'])
print(f"\n  论文对照: 流行度rho={rp:.4f}(论文0.347), 精确率={(ana['pop_bias']==0).mean()*100:.1f}%(论文24.8%)")
print(f"            中心性rho={rc:.4f}(论文0.125), 精确率={(ana['cent_bias_bw']==0).mean()*100:.1f}%")

# ============================================================
# 6. 可视化
# ============================================================
print("\n[6/6] 生成图表...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# (a) 感知 vs 实际流行度
ax = axes[0,0]
v = ana[['true_pop','perc_pop']].dropna()
ax.scatter(v['true_pop'], v['perc_pop'], alpha=0.3, s=20, c='steelblue', edgecolors='none')
ax.plot([0,10],[0,10],'r--',alpha=0.7,label='Perfect calibration')
ax.set_xlabel('True Popularity (in-degree)'); ax.set_ylabel('Perceived Popularity')
ax.set_title(f'(a) Perceived vs True Popularity (r={rp:.3f})'); ax.legend(fontsize=8)

# (b) 感知 vs 实际中心性
ax = axes[0,1]
v = ana[['betweenness_decile','perc_cent']].dropna()
cnt = Counter(zip(v['betweenness_decile'],v['perc_cent']))
sz = [cnt.get((x,y),1)*8 for x,y in zip(v['betweenness_decile'],v['perc_cent'])]
ax.scatter(v['betweenness_decile'],v['perc_cent'], alpha=0.3, s=sz, c='darkorange', edgecolors='none')
ax.plot([1,10],[1,10],'r--',alpha=0.7)
ax.set_xlabel('True Betweenness Decile'); ax.set_ylabel('Perceived Centrality Decile')
ax.set_title(f'(b) Perceived vs True Centrality (r={rc:.3f})')

# (c) Louvain社区偏差
ax = axes[0,2]
big = comm_bias[comm_bias['n']>=10].sort_values('pop_bias').index
bd = [ana[ana['louvain_comm']==c]['pop_bias'].dropna().values for c in big]
bp = ax.boxplot(bd, patch_artist=True)
for p in bp['boxes']: p.set_facecolor('lightblue')
ax.set_xticklabels([f'C{c}' for c in big])
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
ax.set_xlabel('Louvain Community'); ax.set_ylabel('Popularity Bias')
ax.set_title(f'(c) Bias by Louvain Community (p={P_l:.3f})')

# (d) Dunning-Kruger
ax = axes[1,0]
ax.scatter(ana['true_pop'], ana['pop_bias'], alpha=0.3, s=15, c='steelblue', edgecolors='none')
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
z = np.polyfit(ana['true_pop'].dropna(), ana.loc[ana['true_pop'].notna(),'pop_bias'], 1)
xp = np.linspace(0,10,50)
ax.plot(xp, np.polyval(z,xp), 'r-', alpha=0.4, linewidth=2)
ax.set_xlabel('True Popularity'); ax.set_ylabel('Bias')
ax.set_title(f'(d) Dunning-Kruger Effect (r={r_dk:.3f}, p<0.001)')

# (e) 多指标偏差
ax = axes[1,1]
bd2, lbs2 = [], []
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bd2.append((ana['perc_cent']-ana[col]).dropna().values)
        lbs2.append(ct_labels[ct])
bp2 = ax.boxplot(bd2, patch_artist=True)
for p in bp2['boxes']: p.set_facecolor('lightgreen')
ax.set_xticklabels(lbs2)
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
ax.set_ylabel('Bias (Perceived - True Decile)')
ax.set_title(f'(e) Centrality Bias by Measure (mean corr={mean_cross:.2f})')

# (f) 班级偏差汇总
ax = axes[1,2]
c_order = ana.groupby('class')['pop_bias'].mean().sort_values().index
c_means = [ana[ana['class']==c]['pop_bias'].mean() for c in c_order]
colors = ['steelblue' if m>=0 else 'coral' for m in c_means]
ax.barh([f'C{int(c)}' for c in c_order], c_means, color=colors, alpha=0.7)
ax.axvline(x=0,color='black',linestyle='-',alpha=0.5)
ax.set_xlabel('Mean Popularity Bias'); ax.set_ylabel('Class')
ax.set_title(f'(f) Mean Bias by Class (p={P_c:.3f})')

plt.tight_layout()
fig.savefig(r'D:\可视化\dazuoye\fig_partB_final.png', dpi=150, bbox_inches='tight')
plt.close()
print("  已保存: fig_partB_final.png")

print("\n" + "=" * 60)
print("B部分分析全部完成!")
print("=" * 60)
