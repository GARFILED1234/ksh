# -*- coding: utf-8 -*-
"""
社区检测与补充分析：Louvain 社区检测、偏差网络聚类检验、偏差双重性分析。
运行顺序：A 部分的 1_数据处理.py → 本脚本 → A 部分的 2_问题一分析.py → B 部分的 2_问题二与自拟问题.py
依赖：pandas numpy networkx python-louvain scipy matplotlib

输出：
  communities_B.csv      Louvain 社区划分（uid + community），供 A 使用
  nodes_bias.csv         偏差与社区字段，供 C 可视化
"""
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import community as community_louvain
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]            # B/
A_DATA = BASE.parent / r"A部分_数据处理与问题一" / "2_处理后数据"
OUT = BASE / "2_分析结果"

# ============================================================
# 1. 加载 A 处理好的网络数据
# ============================================================
nodes = pd.read_csv(A_DATA / "nodes.csv")
edges = pd.read_csv(A_DATA / "edges.csv")
print(f"加载 A 处理后数据：{len(nodes)} 个节点，{len(edges)} 条边")

G = nx.DiGraph()
G.add_nodes_from(nodes.uid)
G.add_edges_from(zip(edges.source, edges.target))
UG = G.to_undirected()

# ============================================================
# 2. Louvain 社区检测
# ============================================================
print("\n[社区检测] Louvain 算法")
partition = community_louvain.best_partition(UG)
n_comm = len(set(partition.values()))
sizes = pd.Series(partition).value_counts()
print(f"  检测到 {n_comm} 个社区，规模 {sizes.min()}–{sizes.max()}，中位数 {int(sizes.median())}")

nodes["community"] = nodes.uid.map(partition).astype("Int64")

comm_out = nodes[["uid", "community"]].dropna(subset=["community"])
comm_out["community"] = comm_out["community"].astype(int)
comm_out.to_csv(OUT / "communities_B.csv", index=False, encoding="utf-8-sig")
print(f"  已导出 {len(comm_out)} 个节点到 communities_B.csv")

# ============================================================
# 3. 偏差字段
# ============================================================
valid = nodes[nodes.perceived_popularity.notna() & nodes.perceived_decile.notna()].copy()
print(f"\n[偏差样本] {len(valid)} 人有感知数据")

valid["deg_group"] = pd.cut(valid.indegree,
    bins=[-0.5, 0.5, 2.5, 4.5, 10.5],
    labels=["0(孤立)", "1-2(低)", "3-4(中)", "5+(高)"])

# ============================================================
# 4. 自拟问题2：偏差的网络聚类（置换检验）
# ============================================================
print("\n[自拟问题2] 偏差是否在网络中聚类")
rng = np.random.default_rng(42)

valid_uids = set(valid.uid)
sub_nodes = sorted(valid_uids & set(UG.nodes()))
n_sub = len(sub_nodes)
uid_to_idx = {u: i for i, u in enumerate(sub_nodes)}

adj = np.zeros((n_sub, n_sub), dtype=np.int8)
for u, v in UG.edges():
    if u in uid_to_idx and v in uid_to_idx:
        i, j = uid_to_idx[u], uid_to_idx[v]
        adj[i, j] = adj[j, i] = 1

bias_map = valid.set_index("uid")
bias_pop = np.array([bias_map.loc[u, "bias_popularity"] if u in bias_map.index else np.nan
                     for u in sub_nodes])
bias_cent = np.array([bias_map.loc[u, "bias_betweenness"] if u in bias_map.index else np.nan
                      for u in sub_nodes])
mask = ~np.isnan(bias_pop) & ~np.isnan(bias_cent)
adj_v, bp_v, bc_v = adj[mask][:, mask], bias_pop[mask], bias_cent[mask]
print(f"  有效网络节点：{mask.sum()}")

def edge_diffs(adj_mat, vals):
    n = len(vals)
    diffs = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj_mat[i, j]:
                diffs.append(abs(float(vals[i]) - float(vals[j])))
    return np.mean(diffs)

obs_pop = edge_diffs(adj_v, bp_v)
obs_cent = edge_diffs(adj_v, bc_v)

rand_pop, rand_cent = [], []
for _ in range(500):
    rp = rng.permutation(bp_v)
    rc = rng.permutation(bc_v)
    rand_pop.append(edge_diffs(adj_v, rp))
    rand_cent.append(edge_diffs(adj_v, rc))

p_pop = np.mean(np.array(rand_pop) <= obs_pop)
p_cent = np.mean(np.array(rand_cent) <= obs_cent)

print(f"  流行度偏差：朋友间差异 {obs_pop:.3f}，随机期望 {np.mean(rand_pop):.3f}，p = {p_pop:.4f}"
      + ("  *" if p_pop < 0.05 else ""))
print(f"  中心性偏差：朋友间差异 {obs_cent:.3f}，随机期望 {np.mean(rand_cent):.3f}，p = {p_cent:.4f}"
      + ("  *" if p_cent < 0.05 else ""))

own_p, nb_p, own_c, nb_c = [], [], [], []
for i in range(len(bp_v)):
    nbrs = np.where(adj_v[i])[0]
    if len(nbrs) > 0:
        own_p.append(bp_v[i]); nb_p.append(np.mean(bp_v[nbrs]))
        own_c.append(bc_v[i]); nb_c.append(np.mean(bc_v[nbrs]))

r_nb_p, _ = spearmanr(own_p, nb_p)
r_nb_c, _ = spearmanr(own_c, nb_c)
print(f"  自身偏差与邻居平均偏差：流行度 r = {r_nb_p:.3f}，中心性 r = {r_nb_c:.3f}")

# ============================================================
# 5. 自拟问题3：偏差双重性
# ============================================================
print("\n[自拟问题3] 偏差双重性")

r_dual, p_dual = spearmanr(valid.bias_popularity, valid.bias_betweenness)
print(f"  流行度偏差 vs 中心性偏差：r = {r_dual:.4f}，p = {p_dual:.4f}")

valid["pop_type"] = pd.cut(valid.bias_popularity, bins=[-100, -0.5, 0.5, 100],
                           labels=["低估", "准确", "高估"])
valid["cent_type"] = pd.cut(valid.bias_betweenness, bins=[-100, -0.5, 0.5, 100],
                            labels=["低估", "准确", "高估"])
ct = pd.crosstab(valid.pop_type, valid.cent_type)
consistent = np.diag(ct.values).sum() / ct.values.sum()
both_over = ((valid.pop_type == "高估") & (valid.cent_type == "高估")).sum()
both_under = ((valid.pop_type == "低估") & (valid.cent_type == "低估")).sum()
print(f"  交叉表一致率：{consistent:.1%}，同高估 {both_over} 人，同低估 {both_under} 人")

print("  按入度分组：")
for grp in ["0(孤立)", "1-2(低)", "3-4(中)", "5+(高)"]:
    sub = valid[valid.deg_group == grp]
    bo = ((sub.pop_type == "高估") & (sub.cent_type == "高估")).mean()
    print(f"    {grp}：n = {len(sub)}，同高估 = {bo:.1%}")

# ============================================================
# 6. 导出可视化数据
# ============================================================
print("\n[导出] 可视化数据")
viz = valid[["uid", "class_id", "community", "indegree",
             "bias_popularity", "bias_betweenness",
             "dec_betweenness", "deg_group"]].copy()
viz.to_csv(OUT / "nodes_bias.csv", index=False, encoding="utf-8-sig")
print(f"  已导出 {len(viz)} 行到 nodes_bias.csv")

print("\n" + "=" * 60)
print("社区检测与补充分析完成")
print("=" * 60)
