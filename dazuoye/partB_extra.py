"""
B部分补充：自拟问题2（偏差的网络聚类） + 自拟问题3（偏差双重性）
+ 导出队友数据
"""
import pandas as pd
import numpy as np
import networkx as nx
import community as community_louvain
from scipy import stats
from collections import Counter

print("=" * 60)
print("B部分补充分析：自拟问题2 & 3 + 队友数据导出")
print("=" * 60)

# ============================================================
# 1. 加载与准备
# ============================================================
edges = pd.read_csv(r"D:\可视化\dazuoye\graph_edges.csv")
df = pd.read_csv(r"C:\Users\30484\Downloads\pnas.2420334122.sd01.csv", sep=";")

G = nx.DiGraph()
for _, row in edges.iterrows():
    G.add_edge(int(row.iloc[0]), int(row.iloc[1]))
G_u = G.to_undirected()

partition = community_louvain.best_partition(G_u)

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

ana['deg_group'] = pd.cut(ana['true_pop'],
    bins=[-0.5, 0.5, 2.5, 4.5, 10.5],
    labels=['0(孤立)', '1-2(低)', '3-4(中)', '5+(高)'])

print(f"有效样本: {len(ana)}")

# ============================================================
# 自拟问题2：偏差的网络聚类
# ============================================================
print("\n" + "=" * 60)
print("自拟问题2：偏差是否在网络中聚类？")
print("=" * 60)

node_ids = sorted(set(ana['id'].dropna().astype(int)) & set(G_u.nodes()))
n_nodes = len(node_ids)
id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

adj = np.zeros((n_nodes, n_nodes))
for u, v in G_u.edges():
    if u in id_to_idx and v in id_to_idx:
        adj[id_to_idx[u], id_to_idx[v]] = 1
        adj[id_to_idx[v], id_to_idx[u]] = 1

bias_pop = np.array([ana[ana['id']==nid]['pop_bias'].values[0]
                      if len(ana[ana['id']==nid])>0 else np.nan for nid in node_ids])
bias_cent = np.array([ana[ana['id']==nid]['cent_bias_bw'].values[0]
                       if len(ana[ana['id']==nid])>0 else np.nan for nid in node_ids])

valid_mask = ~np.isnan(bias_pop) & ~np.isnan(bias_cent)
adj_v = adj[valid_mask][:, valid_mask]
bias_pop_v = bias_pop[valid_mask]
bias_cent_v = bias_cent[valid_mask]
node_ids_v = [node_ids[i] for i in range(n_nodes) if valid_mask[i]]
print(f"  有效网络节点: {len(node_ids_v)}")

# 朋友间偏差差异
diffs_pop = [abs(bias_pop_v[i]-bias_pop_v[j]) for i in range(len(node_ids_v))
             for j in range(i+1, len(node_ids_v)) if adj_v[i,j]==1]
diffs_cent = [abs(bias_cent_v[i]-bias_cent_v[j]) for i in range(len(node_ids_v))
              for j in range(i+1, len(node_ids_v)) if adj_v[i,j]==1]

np.random.seed(42)
rand_diffs_pop, rand_diffs_cent = [], []
for _ in range(500):
    rp = np.random.permutation(bias_pop_v)
    rc = np.random.permutation(bias_cent_v)
    rd_pop = [abs(rp[i]-rp[j]) for i in range(len(node_ids_v))
              for j in range(i+1, len(node_ids_v)) if adj_v[i,j]==1]
    rd_cent = [abs(rc[i]-rc[j]) for i in range(len(node_ids_v))
               for j in range(i+1, len(node_ids_v)) if adj_v[i,j]==1]
    rand_diffs_pop.append(np.mean(rd_pop))
    rand_diffs_cent.append(np.mean(rd_cent))

obs_mean_pop = np.mean(diffs_pop)
obs_mean_cent = np.mean(diffs_cent)
p_rand_pop = np.mean(np.array(rand_diffs_pop) <= obs_mean_pop)
p_rand_cent = np.mean(np.array(rand_diffs_cent) <= obs_mean_cent)

print(f"\n  朋友间流行度偏差差异: mean={obs_mean_pop:.3f}")
print(f"  随机期望: mean={np.mean(rand_diffs_pop):.3f}, p(观测<=随机)={p_rand_pop:.4f}")
print(f"  {'>>> 显著! 朋友间流行度偏差更相似' if p_rand_pop<0.05 else '>>> 不显著'}")

print(f"\n  朋友间中心性偏差差异: mean={obs_mean_cent:.3f}")
print(f"  随机期望: mean={np.mean(rand_diffs_cent):.3f}, p(观测<=随机)={p_rand_cent:.4f}")
print(f"  {'>>> 显著! 朋友间中心性偏差更相似' if p_rand_cent<0.05 else '>>> 不显著'}")

# 邻居相关
own_pop, nb_pop, own_cent, nb_cent = [], [], [], []
for i in range(len(node_ids_v)):
    neighbors = np.where(adj_v[i]==1)[0]
    if len(neighbors)>0:
        own_pop.append(bias_pop_v[i]); nb_pop.append(np.mean(bias_pop_v[neighbors]))
        own_cent.append(bias_cent_v[i]); nb_cent.append(np.mean(bias_cent_v[neighbors]))

r_nb_pop, p_nb_pop = stats.spearmanr(own_pop, nb_pop)
r_nb_cent, p_nb_cent = stats.spearmanr(own_cent, nb_cent)
print(f"\n  自身偏差 vs 邻居平均偏差:")
print(f"    流行度: rho={r_nb_pop:.4f}, p={p_nb_pop:.4f}")
print(f"    中心性: rho={r_nb_cent:.4f}, p={p_nb_cent:.4f}")

# ============================================================
# 自拟问题3：偏差双重性
# ============================================================
print("\n" + "=" * 60)
print("自拟问题3：流行度偏差与中心性偏差的个体一致性")
print("=" * 60)

r_dual, p_dual = stats.spearmanr(ana['pop_bias'].dropna(),
                                  ana.loc[ana['pop_bias'].notna(),'cent_bias_bw'])
print(f"\n  流行度偏差 vs 中心性偏差: rho={r_dual:.4f}, p={p_dual:.4f}")

ana['pop_type'] = pd.cut(ana['pop_bias'],
    bins=[-100, -0.5, 0.5, 100], labels=['低估','准确','高估'])
ana['cent_type'] = pd.cut(ana['cent_bias_bw'],
    bins=[-100, -0.5, 0.5, 100], labels=['低估','准确','高估'])

ct = pd.crosstab(ana['pop_type'], ana['cent_type'])
print("\n  交叉表(流行度偏差 x 中心性偏差):")
print(ct.to_string())
consistent = (np.diag(ct.values).sum() / ct.values.sum()) * 100
print(f"  一致率(对角): {consistent:.1f}%")

both_over = (ana['pop_type']=='高估') & (ana['cent_type']=='高估')
both_under = (ana['pop_type']=='低估') & (ana['cent_type']=='低估')
print(f"  同高估: {both_over.sum()}人({both_over.mean()*100:.1f}%), "
      f"同低估: {both_under.sum()}人({both_under.mean()*100:.1f}%)")

print("\n  按入度分组双重偏差:")
for grp in ['0(孤立)','1-2(低)','3-4(中)','5+(高)']:
    sub = ana[ana['deg_group']==grp]
    r, p = stats.spearmanr(sub['pop_bias'].dropna(),
                           sub.loc[sub['pop_bias'].notna(),'cent_bias_bw'])
    bo = ((sub['pop_type']=='高估') & (sub['cent_type']=='高估')).mean()*100
    print(f"    {grp}: n={len(sub)}, rho={r:.3f}(p={p:.3f}), 同高估={bo:.1f}%")

print("\n  按性别:")
for g, label in [(0,'男'), (1,'女')]:
    sub = ana[ana['female']==g]
    r, p = stats.spearmanr(sub['pop_bias'].dropna(),
                           sub.loc[sub['pop_bias'].notna(),'cent_bias_bw'])
    print(f"    {label}: n={len(sub)}, rho={r:.3f}(p={p:.3f})")

# ============================================================
# 导出队友数据
# ============================================================
print("\n" + "=" * 60)
print("导出队友数据")
print("=" * 60)

export_a = ana[['id','class','female','true_pop','perc_pop','pop_bias','pop_bias_abs',
                 'perc_cent','betweenness_decile','cent_bias_bw','cent_bias_bw_abs',
                 'louvain_comm','deg_group']].copy()
export_a.to_csv(r'D:\可视化\dazuoye\for_A_bias_data.csv', index=False, encoding='utf-8-sig')
print(f"  for_A_bias_data.csv: {len(export_a)}行, {len(export_a.columns)}列")

export_c = ana[['id','class','louvain_comm','pop_bias','cent_bias_bw',
                 'true_pop','betweenness_decile','deg_group']].copy()
node_comm = pd.DataFrame({
    'node_id': list(partition.keys()),
    'louvain_community': list(partition.values())
})
node_comm.to_csv(r'D:\可视化\dazuoye\for_C_communities.csv', index=False, encoding='utf-8-sig')
export_c.to_csv(r'D:\可视化\dazuoye\for_C_bias_viz.csv', index=False, encoding='utf-8-sig')
print(f"  for_C_communities.csv: {len(node_comm)}节点")
print(f"  for_C_bias_viz.csv: {len(export_c)}行")

print("\n  给C的视觉编码建议:")
print("    节点颜色: pop_bias 红(+)/蓝(-) 发散色阶")
print("    节点大小: cent_bias_bw_abs 偏差绝对值")
print("    社区过滤: louvain_community 下拉框")
print("    指标切换: betweenness/closeness/pagerank/eigen")

print("\n" + "=" * 60)
print("补充分析 + 导出完成")
print("=" * 60)
