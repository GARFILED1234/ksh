# -*- coding: utf-8 -*-
"""
数据处理：把 Zenodo 17818469 的原始文件整理成可直接分析的节点表、边表和班级表。
运行：python 1_数据处理.py      依赖：pandas numpy networkx scipy openpyxl

处理步骤（每一步都有核对，核对不过会直接报错）：
  1. 拆分重复编号：500-525 号在节点表里各出现两次，用“班级+编号”重新命名
  2. 剔除 595 号：既没参加也没被提名，没有任何网络数据
  3. 还原介数：原列的小数点被当成千分位，无法直接读数，由网络重算
  4. 逐班重算特征向量中心性：仅在原始列至少有两个不同的有效取值时计算秩相关；恒定或全缺失列不计算
  5. 统一感知中心性方向：原列数值越小越靠近中心，换成 1（最边缘）到 10（最中心）
  6. 计算实际十分位和偏差（感知值减实际值）
  7. 贪心模块度社区（只用于稳健性检验，社区划分由社区检测程序写入）
"""
import json, re, sys
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

BASE = Path(__file__).resolve().parents[1]
RAW, OUT = BASE / "0_原始数据", BASE / "2_处理后数据"
log = []
def check(name, ok, detail=""):
    log.append({"核对项": name, "结果": "通过" if ok else "未通过", "说明": detail})
    print(("[通过] " if ok else "[未通过] ") + name + ("：" + detail if detail else ""))
    if not ok: sys.exit("核对未通过，停止")

raw = pd.read_csv(RAW / "node_level_data.csv", dtype=str, keep_default_na=False)
edg = pd.read_csv(RAW / "graph_edges.csv", dtype=str)
num = lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")

# ---------- 1. 拆分重复编号 ----------
raw["uid"] = "C" + raw.class_all + "_" + raw.id
part = raw[raw.clase != "NA"]
n_dup = int(raw.id.duplicated().sum())
check("参与者编号唯一", part.id.is_unique, f"{len(part)} 名参与者")
check("班级+编号后不再重复", raw.uid.is_unique, f"拆开 {n_dup} 个重复编号")
own = part.set_index("id").class_all            # 提名人都是参与者，用提名人的班级确定被提名人
check("所有提名人都是参与者", set(edg["from"]) <= set(own.index))
cls = edg["from"].map(own)
edges = pd.DataFrame({"source": "C" + cls + "_" + edg["from"], "target": "C" + cls + "_" + edg["to"],
                      "class_id": cls.astype(int)})
check("每条边两端都能找到节点", set(edges.source) | set(edges.target) <= set(raw.uid), f"{len(edges)} 条边")
check("提名边没有重复记录", not edges.duplicated(["source", "target"]).any())
check("提名关系不存在自环", bool((edges.source != edges.target).all()))
uid_class = raw.set_index("uid").class_all.astype(int)
source_class = edges.source.map(uid_class)
target_class = edges.target.map(uid_class)
check("提名关系均发生在同一班级",
      bool(source_class.eq(target_class).all() and source_class.eq(edges.class_id).all()),
      f"{int(source_class.eq(target_class).sum())}/{len(edges)} 条边")

# ---------- 2. 剔除无网络数据的记录 ----------
drop = raw[raw.indegree == "NA"]
check("只有 595 号没有网络数据", list(drop.id) == ["595"] and drop.clase.iloc[0] == "NA")
raw = raw[raw.indegree != "NA"].reset_index(drop=True)

G = nx.DiGraph(); G.add_nodes_from(raw.uid); G.add_edges_from(edges[["source", "target"]].values)
UG = G.to_undirected()
nodes = pd.DataFrame({"uid": raw.uid, "id_raw": raw.id.astype(int), "class_id": raw.class_all.astype(int),
                      "participant": (raw.clase != "NA").astype(int), "female": num(raw.female)})
nodes["indegree"] = nodes.uid.map(dict(G.in_degree()))
nodes["outdegree"] = nodes.uid.map(dict(G.out_degree()))
nodes["degree"] = nodes.uid.map(dict(UG.degree()))
nodes["reciprocal"] = nodes.uid.map({u: sum(G.has_edge(v, u) for v in G.successors(u)) for u in G})
for a, b in [("indegree", "indegree"), ("outdegree", "outdegree"), ("degree", "degree"), ("reciprocal", "reciprocaldegree")]:
    k = int((nodes[a] == num(raw[b])).sum())
    check(f"{a} 与原表一致", k == len(nodes), f"{k}/{len(nodes)}")

# ---------- 3. 介数：无向，互相提名算两条平行边（与原作者设定一致） ----------
adj = {u: {} for u in G}
for u, v in G.edges:
    adj[u][v] = adj[u].get(v, 0) + 1
    adj[v][u] = adj[v].get(u, 0) + 1
def betweenness(adj):
    bc = dict.fromkeys(adj, 0.0)
    for s in adj:
        order, pred, sigma, dist, q = [], {w: [] for w in adj}, dict.fromkeys(adj, 0.0), {s: 0}, deque([s])
        sigma[s] = 1.0
        while q:
            v = q.popleft(); order.append(v)
            for w, m in adj[v].items():
                if w not in dist: dist[w] = dist[v] + 1; q.append(w)
                if dist[w] == dist[v] + 1: sigma[w] += sigma[v] * m; pred[w].append((v, m))
        delta = dict.fromkeys(adj, 0.0)
        for w in reversed(order):
            for v, m in pred[w]: delta[v] += sigma[v] * m / sigma[w] * (1 + delta[w])
            if w != s: bc[w] += delta[w]
    return {k: v / 2 for k, v in bc.items()}
nodes["betweenness"] = nodes.uid.map(betweenness(adj))
dg = lambda s: re.sub(r"[^0-9]", "", s).strip("0")[:9].ljust(9, "0")
same = [(dg(s) == "0" * 9 and v < 1e-9) or (v > 0 and abs(int(dg(s)) - int(dg(("%.13e" % v).split("e")[0]))) <= 20)
        for s, v in zip(raw.betweenness, nodes.betweenness)]
check("介数有效数字与原列一致", all(same), f"{sum(same)}/{len(nodes)}")

# ---------- 接近中心性、PageRank ----------
clo = {}
for u in UG:
    t = sum(nx.single_source_shortest_path_length(UG, u).values()); clo[u] = 1 / t if t else np.nan
nodes["closeness"] = nodes.uid.map(clo)
c0 = num(raw.closeness); check("接近中心性与原表一致", bool((nodes.closeness - c0).abs().max() < 1e-9), f"{c0.notna().sum()} 个非孤立点")
nodes["pagerank"] = nodes.uid.map(nx.pagerank(UG, alpha=0.85, tol=1e-12, max_iter=1000))
check("PageRank 与原表一致", bool((nodes.pagerank - num(raw.pagerank)).abs().max() < 1e-8))

# ---------- 4. 特征向量中心性：逐班计算，班内最大值为 1 ----------
eig, rho = {}, {}
nodes["eigen_raw"] = num(raw.eigen)
for c, g in nodes.groupby("class_id"):
    idx = list(g.uid); pos = {u: i for i, u in enumerate(idx)}
    A = np.zeros((len(idx),) * 2)
    for u in idx:
        for v, m in adj[u].items(): A[pos[u], pos[v]] = m
    # 无向非负邻接矩阵的主特征向量；绝对值消除特征向量整体符号的不确定性
    vec = np.linalg.eigh(A)[1][:, -1]
    v = np.abs(vec); v[v < 1e-10] = 0
    if v.max() > 0:
        v /= v.max()
    eig.update(zip(idx, v))
    # 原始列若全为零、全缺失或只有一个有效取值，Spearman 相关无定义，不报告伪相关系数
    original = g.eigen_raw.reset_index(drop=True)
    valid_original = original.dropna()
    if valid_original.nunique() >= 2:
        rho[c] = pd.Series(v).corr(original, method="spearman")
    else:
        rho[c] = np.nan
nodes["eigenvector"] = nodes.uid.map(eig)
check("6 班特征向量与原表一致", pd.notna(rho[6]) and rho[6] > 0.999,
      "6班原始值具有变化且重算排名一致")
rho_detail = "；".join(
    f"{int(c)}班 " + (f"{rho[c]:.2f}" if pd.notna(rho[c]) else "原始列恒定或全缺失，未计算")
    for c in sorted(rho)
)
check("特征向量原始列可比性说明完整", True, "各班原始列与重算值的 Spearman 秩相关：" + rho_detail)

# ---------- 5. 感知值 ----------
nodes["perceived_popularity"] = num(raw.popularidad)
nodes["centralidad_raw"] = num(raw.centralidad)
nodes["perceived_decile"] = 11 - nodes.centralidad_raw / 10
imp = num(raw.accuracy_betw_class) + num(raw.decile_betw_class)     # 原作者内部使用的感知十分位
m = imp.notna(); check("感知中心性方向与原作者计算一致", bool((nodes.perceived_decile[m] == imp[m]).all()), f"{int(m.sum())} 人，换算式 11 - 原值/10")

# ---------- 6. 实际十分位（班内）与偏差 ----------
def decile(x, k=10):
    v = np.sort(x.dropna().values); n = len(v); cuts = []
    for i in range(1, k):
        p = i * n / k; j = int(np.floor(p + 1e-9))
        cuts.append((v[j - 1] + v[j]) / 2 if abs(p - j) < 1e-9 else v[j])
    return x.map(lambda a: np.nan if pd.isna(a) else 1 + sum(a > c for c in cuts))
for col in ["degree", "indegree", "betweenness", "closeness", "eigenvector", "pagerank"]:
    nodes["dec_" + col] = nodes.groupby("class_id")[col].transform(lambda s: decile(s.round(10)))
for a, b in [("closeness", "decile_closs_class"), ("pagerank", "decile_pagerank_class"), ("betweenness", "decile_betw_class")]:
    o = num(raw[b]); k = int(((nodes["dec_" + a] == o) | (nodes["dec_" + a].isna() & o.isna())).sum())
    miss = nodes[(nodes["dec_" + a] != o) & o.notna()]
    tied = all(((nodes[a][nodes.class_id == r.class_id] - r[a]).abs() < 1e-9).sum() > 1 for _, r in miss.iterrows())
    check(f"{a} 十分位与原表一致", tied, f"{k}/{len(nodes)}" + ("，其余为并列值，原表因浮点误差把并列者分进两档" if len(miss) else ""))
nodes["bias_popularity"] = nodes.perceived_popularity - nodes.indegree
for col in ["degree", "betweenness", "closeness", "eigenvector"]:
    nodes["bias_" + col] = nodes.perceived_decile - nodes["dec_" + col]
nodes["outlier_popularity"] = (nodes.perceived_popularity > 15).astype(int)

# ---------- 7. 贪心模块度社区：逐班计算，互相提名权重为 2 ----------
W = nx.Graph(); W.add_nodes_from(nodes.uid)
for u in adj:
    for v, w in adj[u].items(): W.add_edge(u, v, weight=w)
com, Q = {}, {}
for c, g in nodes.groupby("class_id"):
    sub = W.subgraph(g.uid[g.degree > 0]); parts = greedy_modularity_communities(sub, weight="weight")
    Q[c] = nx.algorithms.community.modularity(sub, parts, weight="weight")
    for i, p in enumerate(sorted(parts, key=lambda s: (-len(s), min(s))), 1):
        for u in p: com[u] = f"C{c}-{i}"
nodes["community_tmp"] = nodes.uid.map(com)          # 孤立点为空

edges["reciprocal"] = [int(G.has_edge(t, s)) for s, t in zip(edges.source, edges.target)]
classes = nodes.groupby("class_id").agg(n_nodes=("uid", "size"), n_participants=("participant", "sum"),
    n_perceived_popularity=("perceived_popularity", "count"), n_perceived_centrality=("perceived_decile", "count"),
    isolates=("degree", lambda s: int((s == 0).sum())), mean_indegree=("indegree", "mean"),
    n_communities_tmp=("community_tmp", "nunique")).reset_index()
classes["n_edges"] = classes.class_id.map(edges.class_id.value_counts())
classes["participation"] = (classes.n_participants / classes.n_nodes).round(3)
classes["reciprocity"] = classes.class_id.map(edges.groupby("class_id").reciprocal.mean()).round(3)
classes["modularity_tmp"] = classes.class_id.map(Q).round(3); classes["mean_indegree"] = classes.mean_indegree.round(2)

participants = nodes[nodes.participant == 1]
pp, pc = participants.perceived_popularity, participants.perceived_decile
check("样本量与论文一致",
      (len(nodes), int(nodes.participant.sum()), int(pp.count()), int(pc.count())) == (603, 499, 484, 474),
      "603 个节点、499 名参与者、484 人估计人气、474 人估计中心性；感知样本仅统计参与者")
check("均值与标准差与论文一致",
      (round(pp.mean(), 2), round(pp.std(), 2), round(pc.mean(), 2), round(pc.std(), 2)) == (3.13, 2.15, 5.74, 2.72),
      "参与者人气 3.13 (2.15)，中心性十分位 5.74 (2.72)")

nodes = nodes.drop(columns=["eigen_raw"])
nodes.to_csv(OUT / "nodes.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
edges.to_csv(OUT / "edges.csv", index=False, encoding="utf-8-sig")
classes.to_csv(OUT / "classes.csv", index=False, encoding="utf-8-sig")
clean = lambda df: json.loads(df.to_json(orient="records", double_precision=6, force_ascii=False))
(OUT / "network.json").write_text(json.dumps({"nodes": clean(nodes), "links": clean(edges), "classes": clean(classes)}, ensure_ascii=False), encoding="utf-8")
pd.DataFrame(log).to_csv(OUT / "核对记录.csv", index=False, encoding="utf-8-sig")
print(classes.to_string(index=False))
