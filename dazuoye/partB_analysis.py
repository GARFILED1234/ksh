"""
B部分：深入网络分析
—— 社区检测、问题二、自拟问题(中心性稳健性)、可视化
"""
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ---- 中文字体 ----
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ============================================================
# 1. 加载与清洗
# ============================================================
print("=" * 60)
print("B部分：深入网络分析")
print("=" * 60)

df = pd.read_csv(r"C:\Users\30484\Downloads\pnas.2420334122.sd01.csv", sep=";")

mask = df['popularity'].notna() & df['decile_centrality'].notna()
ana = df[mask].copy()

ana['true_pop'] = ana['indegree']                     # 实际入度
ana['perc_pop'] = ana['popularity']                   # 感知流行度
ana['perc_cent'] = ana['decile_centrality']           # 感知中心性十分位(1-10)
ana['true_cent_decile'] = ana['real_decile_centralidad'] / 10.0  # 真实十分位

ana['pop_bias'] = ana['perc_pop'] - ana['true_pop']             # 流行度偏差
ana['pop_bias_abs'] = ana['pop_bias'].abs()
ana['cent_bias_bw'] = ana['perc_cent'] - ana['betweenness_decile']  # 中心性偏差(betweenness)
ana['cent_bias_bw_abs'] = ana['cent_bias_bw'].abs()

print(f"有效样本: {len(ana)}人, {ana['class'].nunique()}个班级")
print(f"流行度偏差: mean={ana['pop_bias'].mean():.3f}, std={ana['pop_bias'].std():.3f}")
print(f"中心性偏差(betweenness): mean={ana['cent_bias_bw'].mean():.3f}, std={ana['cent_bias_bw'].std():.3f}")
print(f"高估流行度: {(ana['pop_bias']>0).sum()}人({(ana['pop_bias']>0).mean()*100:.1f}%)")
print(f"低估流行度: {(ana['pop_bias']<0).sum()}人({(ana['pop_bias']<0).mean()*100:.1f}%)")
print(f"精确估计:   {(ana['pop_bias']==0).sum()}人({(ana['pop_bias']==0).mean()*100:.1f}%)")

# ============================================================
# 2. 偏差与实际网络位置的关系
# ============================================================
print("\n" + "=" * 60)
print("2. 偏差与实际网络位置")
print("=" * 60)

ana['deg_group'] = pd.cut(ana['true_pop'],
    bins=[-0.5, 0.5, 2.5, 4.5, 10.5],
    labels=['0(孤立)', '1-2(低)', '3-4(中)', '5+(高)'])

deg_bias = ana.groupby('deg_group', observed=False).agg(
    n=('pop_bias','count'), pop_bias=('pop_bias','mean'),
    abs_pop_bias=('pop_bias_abs','mean'), cent_bias=('cent_bias_bw','mean')
).round(3)
print(deg_bias.to_string())

r_pb, p_pb = stats.spearmanr(ana['true_pop'], ana['pop_bias'])
print(f"\n真实流行度 vs 流行度偏差: rho={r_pb:.4f}, p={p_pb:.4f}")

r_cb, p_cb = stats.spearmanr(ana['betweenness_decile'].dropna(),
                              ana.loc[ana['betweenness_decile'].notna(),'cent_bias_bw'])
print(f"真实betweenness vs 中心性偏差: rho={r_cb:.4f}, p={p_cb:.4f}")

rp, pp = stats.spearmanr(ana['true_pop'].dropna(), ana.loc[ana['true_pop'].notna(),'perc_pop'])
rc, pc = stats.spearmanr(ana['betweenness_decile'].dropna(),
                          ana.loc[ana['betweenness_decile'].notna(),'perc_cent'])
print(f"感知vs实际: 流行度rho={rp:.4f}(p={pp:.4f}), 中心性rho={rc:.4f}(p={pc:.4f})")

# ============================================================
# 3. 问题二：班级间偏差差异
# ============================================================
print("\n" + "=" * 60)
print("3. 问题二：班级间偏差差异")
print("=" * 60)

class_bias = ana.groupby('class').agg(
    n=('pop_bias','count'), pop_bias=('pop_bias','mean'),
    std_pop=('pop_bias','std'), cent_bias=('cent_bias_bw','mean'),
    std_cent=('cent_bias_bw','std'), over_pct=('pop_bias',lambda x:(x>0).mean()*100)
).round(3)
print(class_bias.to_string())

groups_pop = [g['pop_bias'].dropna().values for _,g in ana.groupby('class') if len(g)>=5]
groups_cent = [g['cent_bias_bw'].dropna().values for _,g in ana.groupby('class') if len(g)>=5]
Hp, Pp = stats.kruskal(*groups_pop)
Hc, Pc = stats.kruskal(*groups_cent)
print(f"\nKruskal-Wallis: 流行度 H={Hp:.3f} p={Pp:.4f}, 中心性 H={Hc:.3f} p={Pc:.4f}")

# 性别差异
male = ana[ana['female']==0]['pop_bias'].dropna()
female = ana[ana['female']==1]['pop_bias'].dropna()
U, Pu = stats.mannwhitneyu(male, female)
male_c = ana[ana['female']==0]['cent_bias_bw'].dropna()
female_c = ana[ana['female']==1]['cent_bias_bw'].dropna()
Uc, Puc = stats.mannwhitneyu(male_c, female_c)
print(f"\n性别: 流行度偏差 U={U:.1f} p={Pu:.4f} (男{len(male)}人 mean={male.mean():.3f}, 女{len(female)}人 mean={female.mean():.3f})")
print(f"      中心性偏差 U={Uc:.1f} p={Puc:.4f} (男 mean={male_c.mean():.3f}, 女 mean={female_c.mean():.3f})")

# ============================================================
# 4. 自拟问题：中心性指标稳健性
# ============================================================
print("\n" + "=" * 60)
print("4. 自拟问题：不同中心性指标下结论稳定性")
print("=" * 60)

ctypes = ['betweenness','closeness','pagerank','eigen']

print("\n感知中心性 vs 各中心性十分位(Spearman):")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        v = ana[[col,'perc_cent']].dropna()
        r,p = stats.spearmanr(v[col], v['perc_cent'])
        print(f"  {ct:12s}: rho={r:.4f}, p={p:.4f}, n={len(v)}")

print("\n各指标十分位间秩相关:")
dec_cols = [f'{ct}_decile' for ct in ctypes]
print(ana[dec_cols].corr(method='spearman').round(3).to_string())

print("\n各指标下偏差(感知-真实十分位)分布:")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bias = ana['perc_cent'] - ana[col]
        print(f"  {ct:12s}: 高估={(bias>0).mean()*100:.1f}% 低估={(bias<0).mean()*100:.1f}% 准确={(bias==0).mean()*100:.1f}% 均值={bias.mean():.2f}")

print("\n各指标偏差间相关(结论是否随指标变化):")
bias_df = pd.DataFrame({
    f'{ct}_bias': ana['perc_cent'] - ana[f'{ct}_decile']
    for ct in ctypes if f'{ct}_decile' in ana.columns
})
print(bias_df.corr(method='spearman').round(3).to_string())

# ============================================================
# 5. 可视化 (6张子图)
# ============================================================
print("\n--- 生成图表 ---")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# (a) 感知vs实际流行度
ax = axes[0,0]
v = ana[['true_pop','perc_pop']].dropna()
ax.scatter(v['true_pop'], v['perc_pop'], alpha=0.35, s=20, c='steelblue', edgecolors='none')
ax.plot([0,10],[0,10],'r--',alpha=0.7, label='完美对应')
ax.set_xlabel('True Popularity (in-degree)'); ax.set_ylabel('Perceived Popularity')
ax.set_title('(a) Perceived vs True Popularity'); ax.legend(fontsize=8)

# (b) 感知vs实际中心性(betweenness)
ax = axes[0,1]
v = ana[['betweenness_decile','perc_cent']].dropna()
cnt = Counter(zip(v['betweenness_decile'],v['perc_cent']))
sz = [cnt.get((x,y),1)*8 for x,y in zip(v['betweenness_decile'],v['perc_cent'])]
ax.scatter(v['betweenness_decile'],v['perc_cent'], alpha=0.35, s=sz, c='darkorange', edgecolors='none')
ax.plot([1,10],[1,10],'r--',alpha=0.7)
ax.set_xlabel('True Betweenness Decile'); ax.set_ylabel('Perceived Centrality Decile')
ax.set_title('(b) Perceived vs True Centrality (Betweenness)')

# (c) 各班级流行度偏差
ax = axes[0,2]
order = class_bias.sort_values('pop_bias').index
bd = [ana[ana['class']==c]['pop_bias'].dropna().values for c in order]
bp = ax.boxplot(bd, patch_artist=True)
for p in bp['boxes']: p.set_facecolor('lightblue')
ax.set_xticklabels([f'C{int(c)}' for c in order])
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
ax.set_xlabel('Class'); ax.set_ylabel('Popularity Bias')
ax.set_title('(c) Popularity Bias by Class')

# (d) 偏差 vs 真实流行度
ax = axes[1,0]
ax.scatter(ana['true_pop'], ana['pop_bias'], alpha=0.3, s=15, c='steelblue', edgecolors='none')
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
z = np.polyfit(ana['true_pop'].dropna(), ana.loc[ana['true_pop'].notna(),'pop_bias'], 1)
xp = np.linspace(0,10,50)
ax.plot(xp, np.polyval(z,xp), 'r-', alpha=0.4, linewidth=2)
ax.set_xlabel('True Popularity (in-degree)'); ax.set_ylabel('Bias (Perceived - True)')
ax.set_title('(d) Popularity Bias vs True In-degree')

# (e) 不同中心性指标偏差箱线图
ax = axes[1,1]
bd2, lbs = [], []
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bd2.append((ana['perc_cent']-ana[col]).dropna().values)
        lbs.append(ct)
bp2 = ax.boxplot(bd2, patch_artist=True)
for p in bp2['boxes']: p.set_facecolor('lightgreen')
ax.set_xticklabels(lbs)
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
ax.set_ylabel('Bias (Perceived - True Decile)')
ax.set_title('(e) Centrality Bias by Measure')

# (f) 性别差异
ax = axes[1,2]
gd = [ana[ana['female']==0]['pop_bias'].dropna().values,
      ana[ana['female']==1]['pop_bias'].dropna().values]
bp = ax.boxplot(gd, patch_artist=True)
for p,c in zip(bp['boxes'], ['lightblue','lightpink']): p.set_facecolor(c)
ax.set_xticklabels(['Male','Female'])
ax.axhline(y=0,color='r',linestyle='--',alpha=0.5)
ax.set_ylabel('Popularity Bias'); ax.set_title('(f) Popularity Bias by Gender')

plt.tight_layout()
fig.savefig(r'D:\可视化\dazuoye\fig_bias_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: fig_bias_analysis.png")

print("\n" + "=" * 60)
print("分析完成")
print("=" * 60)
