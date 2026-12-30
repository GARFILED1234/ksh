
# -*- coding: utf-8 -*-
"""
Louvain 社区检测、偏差网络聚类检验、偏差双重性分析。
运行顺序：1_数据处理.py → 本脚本 → 2_问题一分析.py → B_问题二与自拟问题.py
依赖：pandas numpy networkx python-louvain scipy scikit-learn
"""
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import community as community_louvain
from scipy.stats import spearmanr, chi2_contingency
from sklearn.metrics import adjusted_rand_score

BASE = Path(__file__).resolve().parents[1]
A_DATA = BASE / "2_处理后数据"
OUT = BASE / "4_B部分结果"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)

# 1. 加载数据
nodes = pd.read_csv(A_DATA / "nodes.csv")
edges = pd.read_csv(A_DATA / "edges.csv")
print(f"加载处理后数据：{len(nodes)} 个节点，{len(edges)} 条边")

# 2. 按班级分别进行 Louvain 社区检测
# 与其他分析程序的班级内网络口径一致；互相提名按两条边计权
G = nx.DiGraph()
G.add_nodes_from(nodes.uid)
G.add_edges_from(zip(edges.source, edges.target))
UG = nx.Graph()
UG.add_nodes_from(nodes.uid)
for u, v in zip(edges.source, edges.target):
    if UG.has_edge(u, v):
        UG[u][v]["weight"] += 1
    else:
        UG.add_edge(u, v, weight=1)

partition = {}
ari_scores = []
modularity_rows = []
for class_id, group in nodes.groupby("class_id"):
    members = list(group.uid)
    sub = UG.subgraph(members).copy()
    active = sub.subgraph([u for u in sub if sub.degree(u) > 0]).copy()
    if active.number_of_nodes() == 0:
        continue
    part = community_louvain.best_partition(active, weight="weight", random_state=42)
    # 社区编号在班级内从 1 开始，采用统一标签格式
    remap = {old: i for i, old in enumerate(
        sorted(set(part.values()), key=lambda x: min(u for u in part if part[u] == x)), 1
    )}
    partition.update({u: f"C{int(class_id)}-{remap[c]}" for u, c in part.items()})
    q = community_louvain.modularity(part, active, weight="weight")
    modularity_rows.append({"class_id": class_id, "社区数": len(remap), "模块度": q,
                            "参与社区节点数": active.number_of_nodes()})

    # 多随机种子 ARI，检查同一班级内划分稳定性
    base_labels = [part[u] for u in sorted(active.nodes())]
    for seed in range(10):
        other = community_louvain.best_partition(active, weight="weight", random_state=seed)
        ari_scores.append(adjusted_rand_score(
            base_labels, [other[u] for u in sorted(active.nodes())]
        ))

nodes["community"] = nodes.uid.map(partition)
comm_out = nodes[["uid", "community"]].copy()
comm_out.to_csv(OUT / "communities_B.csv", index=False, encoding="utf-8-sig")
# A 的问题一脚本会读取此文件；不改 A 原始 nodes/network 文件
comm_out.to_csv(A_DATA / "communities_B.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(modularity_rows).to_csv(
    OUT / "community_summary_B.csv", index=False, encoding="utf-8-sig"
)
print(f"  社区划分：{len(partition)} 个非孤立节点，{len(modularity_rows)} 个班级")
if ari_scores:
    print(f"  多随机种子 ARI 均值={np.mean(ari_scores):.4f}，"
          f"范围=[{np.min(ari_scores):.4f}, {np.max(ari_scores):.4f}]")

# 3. 偏差字段
valid = nodes[nodes.perceived_popularity.notna() & nodes.perceived_decile.notna()].copy()
valid = valid.replace([np.inf, -np.inf], np.nan)
print(f"\n[偏差样本] {len(valid)} 人有感知数据")

valid["deg_group"] = pd.cut(
    valid.indegree,
    bins=[-0.5, 0.5, 2.5, 4.5, np.inf],
    labels=["0(无入度)", "1-2(低)", "3-4(中)", "5+(高)"]
)

# 4. 自拟问题2：偏差的网络聚类（置换检验）
print("\n[自拟问题2] 偏差是否在网络中聚类")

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
bias_pop = np.array([
    bias_map.loc[u, "bias_popularity"] if u in bias_map.index else np.nan
    for u in sub_nodes
])
bias_cent = np.array([
    bias_map.loc[u, "bias_betweenness"] if u in bias_map.index else np.nan
    for u in sub_nodes
])

mask = np.isfinite(bias_pop) & np.isfinite(bias_cent)
adj_v, bp_v, bc_v = adj[mask][:, mask], bias_pop[mask], bias_cent[mask]
print(f"  有效网络节点：{mask.sum()}")


edge_i, edge_j = np.where(np.triu(adj_v, 1) > 0)
def edge_diffs(vals):
    if len(edge_i) == 0:
        return np.nan
    return float(np.mean(np.abs(vals[edge_i] - vals[edge_j])))

obs_pop = edge_diffs(bp_v)
obs_cent = edge_diffs(bc_v)

# 全局置换检验 500 次
rand_pop, rand_cent = [], []
for _ in range(500):
    rand_pop.append(edge_diffs(RNG.permutation(bp_v)))
    rand_cent.append(edge_diffs(RNG.permutation(bc_v)))

p_pop = (np.sum(np.asarray(rand_pop) <= obs_pop) + 1) / 501
p_cent = (np.sum(np.asarray(rand_cent) <= obs_cent) + 1) / 501

print(f"  全局置换（未控制班级差异，仅作参照）：流行度 p = {p_pop:.4f}；中心性 p = {p_cent:.4f}")

# 主要稳健性检验：在班级内置换，保持各班偏差分布不变，避免班级间均值差异造成混杂
print("  班级内置换检验（流行度与中心性）...")
rand_pop_within, rand_cent_within = [], []
for _ in range(500):
    rp, rc = bp_v.copy(), bc_v.copy()
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]
        if len(idx) > 1:
            rp[idx] = RNG.permutation(rp[idx])
            rc[idx] = RNG.permutation(rc[idx])
    rand_pop_within.append(edge_diffs(rp))
    rand_cent_within.append(edge_diffs(rc))
p_pop_within = (np.sum(np.asarray(rand_pop_within) <= obs_pop) + 1) / 501
p_cent_within = (np.sum(np.asarray(rand_cent_within) <= obs_cent) + 1) / 501
print(f"    流行度偏差：观测差异={obs_pop:.3f}，班内随机期望={np.mean(rand_pop_within):.3f}，p={p_pop_within:.4f}")
print(f"    中心性偏差：观测差异={obs_cent:.3f}，班内随机期望={np.mean(rand_cent_within):.3f}，p={p_cent_within:.4f}")

# 保留原中心性班内置换核对，便于检查计算口径
print("  中心性班级内置换核对...")
class_ids = [
    bias_map.loc[u, "class_id"] if u in bias_map.index else np.nan
    for u in sub_nodes
]
class_ids = np.array(class_ids)[mask]
class_ids = np.asarray(class_ids)
class_ids = np.where(pd.isna(class_ids), -1, class_ids)

rand_cent_within = []
for _ in range(500):
    rc = bc_v.copy()
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]
        if len(idx) > 1:
            rc[idx] = RNG.permutation(rc[idx])
    rand_cent_within.append(edge_diffs(rc))

p_cent_within = (np.sum(np.array(rand_cent_within) <= obs_cent) + 1) / (500 + 1)
print(f"    中心性偏差（班级内置换）：p = {p_cent_within:.4f}")

# 邻居相关
own_p, nb_p, own_c, nb_c = [], [], [], []
for i in range(len(bp_v)):
    nbrs = np.where(adj_v[i])[0]
    if len(nbrs) > 0:
        own_p.append(bp_v[i])
        nb_p.append(np.mean(bp_v[nbrs]))
        own_c.append(bc_v[i])
        nb_c.append(np.mean(bc_v[nbrs]))

def safe_spearman(x, y):
    if len(x) < 3 or len(y) < 3 or pd.Series(x).nunique() < 2 or pd.Series(y).nunique() < 2:
        return np.nan, np.nan
    return spearmanr(x, y)

r_nb_p, p_nb_p = safe_spearman(own_p, nb_p)
r_nb_c, p_nb_c = safe_spearman(own_c, nb_c)
print(f"  自身偏差与邻居平均偏差（探索性描述，常规 p 值未校正网络依赖）：流行度 r = {r_nb_p:.3f} (p = {p_nb_p:.4f})，"
      f"中心性 r = {r_nb_c:.3f} (p = {p_nb_c:.4f})")

# 5. 自拟问题3：偏差双重性
print("\n[自拟问题3] 偏差双重性")

# 两类偏差均须为有限值；缺失值不能被默认归入“准确”类别
dual_valid = valid.dropna(subset=["bias_popularity", "bias_betweenness"]).copy()
dual_valid = dual_valid[np.isfinite(dual_valid[["bias_popularity", "bias_betweenness"]]).all(axis=1)].copy()
if len(dual_valid) >= 3 and dual_valid.bias_popularity.nunique() > 1 and dual_valid.bias_betweenness.nunique() > 1:
    r_dual, p_dual = spearmanr(dual_valid.bias_popularity, dual_valid.bias_betweenness)
    print(f"  流行度偏差 vs 中心性偏差：r = {r_dual:.4f}，p = {p_dual:.4f}，共同有效样本 N={len(dual_valid)}")
else:
    print(f"  两类偏差共同有效样本不足或变量恒定（N={len(dual_valid)}），未计算 Spearman 相关")

def bias_type(values):
    return pd.Series(np.select(
        [values <= -0.5, values >= 0.5],
        ["低估", "高估"], default="准确"
    ), index=values.index, dtype="object")

dual_valid["pop_type"] = bias_type(dual_valid.bias_popularity)
dual_valid["cent_type"] = bias_type(dual_valid.bias_betweenness)

ct = pd.crosstab(dual_valid.pop_type, dual_valid.cent_type).reindex(
    index=["低估", "准确", "高估"], columns=["低估", "准确", "高估"], fill_value=0
)
consistent = np.diag(ct.to_numpy()).sum() / ct.to_numpy().sum() if ct.to_numpy().sum() else np.nan
both_over = ((dual_valid.pop_type == "高估") & (dual_valid.cent_type == "高估")).sum()
both_under = ((dual_valid.pop_type == "低估") & (dual_valid.cent_type == "低估")).sum()

print(f"  交叉表一致率：{consistent:.1%}，同高估 {both_over} 人，同低估 {both_under} 人")

# 组间比例差异卡方检验，仅纳入两项偏差共同有效的样本
print("  按入度分组（含卡方检验）：")
contingency_data = []

for grp in ["0(无入度)", "1-2(低)", "3-4(中)", "5+(高)"]:
    sub = dual_valid[dual_valid.deg_group == grp]
    bo = ((sub.pop_type == "高估") & (sub.cent_type == "高估")).sum()
    not_bo = len(sub) - bo
    contingency_data.append([bo, not_bo])
    rate = bo / len(sub) if len(sub) else np.nan
    print(f"    {grp}：n = {len(sub)}，同高估 = {bo} 人 ({rate:.1%})")

contingency_data = np.asarray(contingency_data)
contingency_data = contingency_data[contingency_data.sum(axis=1) > 0]
if len(contingency_data) >= 2 and np.all(contingency_data.sum(axis=0) > 0):
    chi2, p_chi, _, expected = chi2_contingency(contingency_data)
    p_str = "< 0.001" if p_chi < 0.001 else f"= {p_chi:.4f}"
    if (expected < 5).any():
        print(f"  卡方检验仅作近似参考（存在期望频数小于5的单元格）：chi2 = {chi2:.2f}，p {p_str}")
    else:
        print(f"  卡方检验（组间同高估比例差异）：chi2 = {chi2:.2f}，p {p_str}")
else:
    print("  有效列联表不足，跳过卡方检验")

# 6. 导出
print("\n[导出] 可视化数据")
viz_cols = [
    "uid", "class_id", "community", "indegree", "degree",
    "perceived_decile", "bias_popularity",
    "dec_degree", "bias_degree",
    "dec_betweenness", "bias_betweenness",
    "dec_closeness", "bias_closeness",
    "dec_eigenvector", "bias_eigenvector",
    "dec_pagerank", "deg_group"
]
viz = valid[[c for c in viz_cols if c in valid.columns]].copy()

viz.to_csv(OUT / "nodes_bias.csv", index=False, encoding="utf-8-sig")
print(f"  已导出 {len(viz)} 行到 nodes_bias.csv")

print("\n社区检测与补充分析完成")
