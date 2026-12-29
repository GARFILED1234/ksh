"""
B部分：深入网络分析
—— 社区检测(班级)、问题二、自拟问题(中心性稳健性)、可视化
"""
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from collections import Counter

# ---- 中文字体设置 ----
# Windows 常用中文字体
for fname in ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname]
        break
    except:
        continue
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("B部分：深入网络分析")
print("=" * 60)

# ============================================================
# 1. 加载与清洗
# ============================================================
df = pd.read_csv(r"C:\Users\30484\Downloads\pnas.2420334122.sd01.csv", sep=";")

mask = df['popularity'].notna() & df['decile_centrality'].notna()
ana = df[mask].copy()

# 基础变量
ana['true_pop'] = ana['indegree']                     # 实际入度
ana['perc_pop'] = ana['popularity']                   # 感知流行度
ana['perc_cent'] = ana['decile_centrality']           # 感知中心性十分位(1-10)

# 真实中心性十分位 = real_decile_centralidad / 10
ana['true_cent_decile'] = ana['real_decile_centralidad'] / 10.0

# 流行度偏差
ana['pop_bias'] = ana['perc_pop'] - ana['true_pop']
ana['pop_bias_abs'] = ana['pop_bias'].abs()

# 中心性偏差：感知 vs betweenness_decile（论文使用的主要指标）
ana['cent_bias_bw'] = ana['perc_cent'] - ana['betweenness_decile']
ana['cent_bias_bw_abs'] = ana['cent_bias_bw'].abs()

print(f"\n有效样本: {len(ana)}人, {ana['class'].nunique()}个班级")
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
    n=('pop_bias','count'), mean_bias=('pop_bias','mean'),
    mean_abs=('pop_bias_abs','mean'), cent_bias_bw=('cent_bias_bw','mean')
).round(3)
print(deg_bias.to_string())

r_pb, p_pb = stats.spearmanr(ana['true_pop'], ana['pop_bias'])
print(f"\n真实流行度 vs 流行度偏差: Spearman rho={r_pb:.4f}, p={p_pb:.4f}")

r_cb, p_cb = stats.spearmanr(ana['betweenness_decile'].dropna(),
                              ana.loc[ana['betweenness_decile'].notna(),'cent_bias_bw'])
print(f"真实betweenness vs 中心性偏差: Spearman rho={r_cb:.4f}, p={p_cb:.4f}")

# 感知-实际相关性
rp, pp = stats.spearmanr(ana['true_pop'].dropna(), ana.loc[ana['true_pop'].notna(),'perc_pop'])
rc, pc = stats.spearmanr(ana['betweenness_decile'].dropna(),
                          ana.loc[ana['betweenness_decile'].notna(),'perc_cent'])
print(f"\n感知vs实际: 流行度rho={rp:.4f}(p={pp:.4f}), 中心性(bw)rho={rc:.4f}(p={pc:.4f})")

# ============================================================
# 3. 问题二：不同社区(班级)偏差差异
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
print(f"\nKruskal-Wallis: 流行度偏差 H={Hp:.3f} p={Pp:.4f}, 中心性偏差 H={Hc:.3f} p={Pc:.4f}")

# 性别差异
male = ana[ana['female']==0]['pop_bias'].dropna()
female = ana[ana['female']==1]['pop_bias'].dropna()
U, Pu = stats.mannwhitneyu(male, female)
print(f"\n性别(Mann-Whitney): 流行度偏差 U={U:.1f} p={Pu:.4f}")
print(f"  男: mean={male.mean():.3f}(n={len(male)}), 女: mean={female.mean():.3f}(n={len(female)})")

male_c = ana[ana['female']==0]['cent_bias_bw'].dropna()
female_c = ana[ana['female']==1]['cent_bias_bw'].dropna()
Uc, Puc = stats.mannwhitneyu(male_c, female_c)
print(f"  男: cent_bias_bw mean={male_c.mean():.3f}, 女: cent_bias_bw mean={female_c.mean():.3f}, U={Uc:.1f} p={Puc:.4f}")

# ============================================================
# 4. 自拟问题：不同中心性指标稳健性
# ============================================================
print("\n" + "=" * 60)
print("4. 自拟问题：中心性指标稳健性")
print("=" * 60)

ctypes = ['betweenness','closeness','pagerank','eigen']
print("\n感知中心性 vs 各中心性指标十分位(Spearman相关):")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        v = ana[[col,'perc_cent']].dropna()
        r,p = stats.spearmanr(v[col], v['perc_cent'])
        print(f"  {ct:12s}: rho={r:.4f}, p={p:.4f}, n={len(v)}")

print("\n各中心性指标间十分位秩相关:")
dec_cols = [f'{ct}_decile' for ct in ctypes]
print(ana[dec_cols].corr(method='spearman').round(3).to_string())

print("\n各指标下高估/低估比例(感知vs各指标):")
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bias = ana['perc_cent'] - ana[col]
        print(f"  {ct:12s}: 高估={(bias>0).mean()*100:.1f}% 低估={(bias<0).mean()*100:.1f}% 准确={(bias==0).mean()*100:.1f}%")

# 各指标偏差间的一致性
print("\n各指标偏差间相关性(说明结论是否稳定):")
bias_cols = {}
for ct in ctypes:
    col = f'{ct}_decile'
    if col in ana.columns:
        bias_cols[f'{ct}_bias'] = ana['perc_cent'] - ana[col]
bias_df = pd.DataFrame(bias_cols)
print(bias_df.corr(method='spearman').round(3).to_string())

# ============================================================
# 5. 可视化
# ============================================================
print("\n--- 生成图表 ---")
sns.set_style("whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# (a) 感知vs实际流行度
ax = axes[0,0]
v = ana[['true_pop','perc_pop']].dropna()
ax.scatter(v['true_pop'], v['perc_pop'], alpha=0.35, s=20, c='steelblue', edgecolors='none')
ax.plot([0,10],[0,10],'r--',alpha=0.7, label='完美对应')
ax.set_xlabel('True Popularity (in-degree)'); ax.set_ylabel('Perceived Popularity')
ax.set_title('(a) Perceived vs True Popularity'); ax.legend()

# (b) 感知vs实际中心性十分位 (betweenness)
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

# (e) 不同中心性指标偏差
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

# (f) 性别差异(流行度偏差)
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
