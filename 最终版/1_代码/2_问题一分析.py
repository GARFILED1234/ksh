# -*- coding: utf-8 -*-
"""
问题一：哪些人高估或低估了自己？偏差和实际网络位置（度、介数、所在社区）有什么关系？
运行顺序：1_数据处理.py → B_社区检测.py → 本脚本 → B_问题二与自拟问题.py      依赖：pandas numpy scipy statsmodels networkx matplotlib

判断“偏差与实际位置有关”时要小心：偏差 = 感知 - 实际，只要实际值高，偏差就容易为负，
哪怕所有人都在瞎猜。所以这里用置换检验作对照：在班内随机打乱感知值，模拟“对自己的位置一无所知”。

社区使用 B 的最终结果 communities_B.csv；文件不存在时退回贪心模块度。
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

BASE = Path(__file__).resolve().parents[1]; D, R = BASE / "2_处理后数据", BASE / "3_问题一结果"
rng = np.random.default_rng(2026); N = 5000
n = pd.read_csv(D / "nodes.csv"); e = pd.read_csv(D / "edges.csv"); cls = pd.read_csv(D / "classes.csv").set_index("class_id")
f_b = D / "communities_B.csv"
if f_b.exists(): n["community"] = n.uid.map(pd.read_csv(f_b).set_index("uid").community); src = "Louvain 社区划分"
else: n["community"] = n.community_tmp; src = "备用社区标签（贪心模块度）"
print("社区来源：", src); out = {}

und = pd.concat([e[["source", "target"]].set_axis(["u", "v"], axis=1), e[["target", "source"]].set_axis(["u", "v"], axis=1)]).drop_duplicates()
def cross(label):   # 是否有跨社区联系；仅比较两端社区标签均有效的边
    m = n.set_index("uid")[label]
    # und 由正反向边拼接而来，原索引可能重复；重置索引后按显式源节点分组，
    # 避免 pandas 在重复索引上进行 Series 对齐时产生歧义。
    edge_frame = und[["u", "v"]].reset_index(drop=True)
    left, right = edge_frame.u.map(m), edge_frame.v.map(m)
    valid_edge = left.notna() & right.notna()
    edge_cross = pd.DataFrame({
        "source": edge_frame.loc[valid_edge, "u"].to_numpy(),
        "is_cross": (left[valid_edge] != right[valid_edge]).to_numpy()
    }).groupby("source", sort=False)["is_cross"].any()
    return n.uid.map(edge_cross).astype(float)
n["bridge"] = cross("community"); n["bridge_gr"] = cross("community_tmp")
# 感知数据分析仅纳入真实参与者；非参与者即使存在意外填充值也不得进入样本。
P = n[(n.participant == 1) & n.perceived_popularity.notna()].reset_index(drop=True)
K = n[(n.participant == 1) & n.perceived_decile.notna()].reset_index(drop=True)

def shuffle(d, col):          # 班内打乱，返回 N x len(d)
    M = np.empty((N, len(d))); v = d[col].values
    for ix in d.groupby("class_id").indices.values(): M[:, ix] = v[ix][np.argsort(rng.random((N, len(ix))), 1)]
    return M
center = lambda x, g: x - pd.Series(x).groupby(g).transform("mean").values
pv = lambda z, s, side: (1 + {"two": (np.abs(z - z.mean()) >= abs(s - z.mean())).sum(), "less": (z <= s).sum(), "more": (z >= s).sum()}[side]) / (len(z) + 1)

# ---------- 1. 总体准确度，与“瞎猜”对照 ----------
rows = []
for name, d, per, act in [("人气（入度）", P, "perceived_popularity", "indegree"), ("中心性（介数十分位）", K, "perceived_decile", "dec_betweenness"),
                          ("中心性（度十分位）", K, "perceived_decile", "dec_degree"), ("中心性（特征向量十分位）", K, "perceived_decile", "dec_eigenvector")]:
    x, y = d[act].values.astype(float), d[per].values.astype(float); M = shuffle(d, per); b = y - x
    xc = center(x, d.class_id.values); slope = lambda Y: (Y @ xc) / (xc @ xc)
    s, zs = slope(y), slope(M); ex, zex = (b == 0).mean(), (M == x).mean(1); mae, zm = np.abs(b).mean(), np.abs(M - x).mean(1)
    rows.append({"感知对象": name, "人数": len(d), "高估": (b > 0).mean(), "准确": ex, "低估": (b < 0).mean(), "平均偏差": b.mean(),
        "随机猜的准确率": zex.mean(), "准确率p": pv(zex, ex, "more"), "平均绝对误差": mae, "随机猜的误差": zm.mean(), "误差p": pv(zm, mae, "less"),
        "实际值每高1，感知值高": s, "该斜率p": pv(zs, s, "two"), "秩相关": spearmanr(x, y)[0]})
T1 = pd.DataFrame(rows).round(8); T1.to_csv(R / "表1_总体准确度.csv", index=False, encoding="utf-8-sig"); print(T1.T.to_string())

# ---------- 2. 按实际位置分组 ----------
def band(d, per, grp):
    M = shuffle(d, per); r = []
    for g, ix in d.groupby(grp).indices.items():
        z = M[:, ix].mean(1); y = d[per].values[ix]; r.append([g, len(ix), y.mean(), z.mean(), np.quantile(z, .025), np.quantile(z, .975)])
    return pd.DataFrame(r, columns=["实际", "人数", "感知均值", "随机猜均值", "随机猜下限", "随机猜上限"])
P["ind_g"] = P.indegree.clip(upper=6)
B1, B2 = band(P, "perceived_popularity", "ind_g"), band(K, "perceived_decile", "dec_betweenness")
B1["偏差均值"] = P.groupby("ind_g").bias_popularity.mean().values; B2["偏差均值"] = K.groupby("dec_betweenness").bias_betweenness.mean().values
B1["高估比例"] = P.groupby("ind_g").bias_popularity.apply(lambda s: (s > 0).mean()).values; B1["低估比例"] = P.groupby("ind_g").bias_popularity.apply(lambda s: (s < 0).mean()).values
B1.round(3).to_csv(R / "表2a_按入度分组.csv", index=False, encoding="utf-8-sig"); B2.round(3).to_csv(R / "表2b_按介数十分位分组.csv", index=False, encoding="utf-8-sig")
print(B1.round(2).to_string(), "\n", B2.round(2).to_string())

# ---------- 3. 回归：哪些网络特征影响自我感知（班级固定效应） ----------
# 班级数仅11个，常规聚类稳健标准误的小聚类数推断可能偏乐观；同时报告 HC3 作为敏感性参考。
rows = []
for name, d, y in [("感知人气", P, "perceived_popularity"), ("感知人气（剔除填 25 的 1 人）", P[P.outlier_popularity == 0], "perceived_popularity"), ("感知中心性", K, "perceived_decile")]:
    d = d.assign(log_betw=np.log1p(d.betweenness)); xs = ["indegree", "outdegree", "log_betw", "female"]
    m0 = smf.ols(y + "~" + "+".join(xs) + "+C(class_id)", d); m1, m2 = m0.fit(cov_type="cluster", cov_kwds={"groups": d.class_id}), m0.fit(cov_type="HC3")
    for x in xs: rows.append({"因变量": name, "人数": int(m1.nobs), "班级数": int(d.class_id.nunique()), "R2": m1.rsquared, "自变量": x, "系数": m1.params[x], "p_班级聚类": m1.pvalues[x], "p_HC3": m2.pvalues[x], "推断说明": "仅11个班级，聚类稳健p值需谨慎解释；HC3作为敏感性参考"})
T3 = pd.DataFrame(rows).round(8); T3.to_csv(R / "表3_回归.csv", index=False, encoding="utf-8-sig"); print(T3.to_string())

# ---------- 4. 社区 ----------
def eta(d, y):                    # 班内社区之间差异占比，与随机打乱比较
    d = d[d.community.notna()].copy()
    d = d[d.community.map(d.community.value_counts()) >= 3].reset_index(drop=True)
    if len(d) < 3 or d.community.nunique() < 2:
        return {"变量": y, "人数": len(d), "社区数": int(d.community.nunique()),
                "社区解释比例": np.nan, "随机期望": np.nan, "p": np.nan}
    g = pd.factorize(d.community)[0]; k = np.bincount(g); Z = np.eye(k.size)[g]
    r = center(d[y].values.astype(float), d.class_id.values); d = d.assign(_r=r)
    denom = float(r @ r)
    if not np.isfinite(denom) or denom <= 0:
        return {"变量": y, "人数": len(d), "社区数": k.size,
                "社区解释比例": np.nan, "随机期望": np.nan, "p": np.nan}
    f = lambda M: ((M @ Z) ** 2 / k).sum(1) / denom
    s, z = f(r[None])[0], f(shuffle(d, "_r"))
    return {"变量": y, "人数": len(d), "社区数": k.size, "社区解释比例": s, "随机期望": z.mean(), "p": pv(z, s, "more")}
print("社区差异检验仅纳入社区样本量至少 3 人的组；表中报告实际纳入人数和社区数。")
T4 = pd.DataFrame([eta(P, "indegree"), eta(P, "bias_popularity"), eta(K, "dec_betweenness"), eta(K, "bias_betweenness")]).round(8)
T4.to_csv(R / "表4_社区差异.csv", index=False, encoding="utf-8-sig"); print(T4.to_string())

def gap(d, flag, y):              # 有跨社区联系的人 减 只在社区内的人（班内比较）
    d = d[d[flag].notna()].reset_index(drop=True)
    if len(d) < 3:
        return np.nan, np.nan, len(d)
    xc = center(d[flag].values, d.class_id.values)
    denom = float(xc @ xc)
    if not np.isfinite(denom) or denom <= 0:
        return np.nan, np.nan, len(d)
    f = lambda M: (M @ xc) / denom
    s, z = f(d[y].values.astype(float)), f(shuffle(d, y))
    return s, pv(z, s, "two"), len(d)
W = nx.Graph(); W.add_nodes_from(sorted(set(und.u))); W.add_edges_from(sorted(map(tuple, np.sort(und[["u", "v"]].values.astype(str), axis=1))))
def summary(name, d, fl):
    d = d[d[fl].notna()].copy()
    a, pa, m = gap(d, fl, "dec_betweenness")
    b, pb, _ = gap(d, fl, "perceived_decile")
    q = d.groupby(fl)[["dec_betweenness", "perceived_decile"]].mean().reindex([0.0, 1.0])
    counts = d[fl].value_counts()
    return {"检验": name, "人数": m, "跨社区人数": int(counts.get(1.0, 0)),
            "实际_社区内": q.loc[0.0, "dec_betweenness"], "实际_跨社区": q.loc[1.0, "dec_betweenness"],
            "感知_社区内": q.loc[0.0, "perceived_decile"], "感知_跨社区": q.loc[1.0, "perceived_decile"],
            "实际差（班内）": a, "实际差p": pa, "感知差（班内）": b, "感知差p": pb}
hi = K.class_id.map(cls.participation) >= 0.8
# 标签传播本身有随机性，固定种子重复 100 次，取中位数
ids = {u: i for i, u in enumerate(W)}; WI = nx.Graph(); WI.add_nodes_from(range(len(ids))); WI.add_edges_from((ids[u], ids[v]) for u, v in W.edges); N, runs = 1000, []
for sd in range(100):
    lab = {u: i for i, c in enumerate(nx.algorithms.community.asyn_lpa_communities(WI, seed=sd)) for u in c}
    n["community_lp"] = n.uid.map(lambda u: lab.get(ids.get(u, -1))); n["bridge_lp"] = cross("community_lp"); K["bridge_lp"] = K.uid.map(n.set_index("uid").bridge_lp)
    runs.append(summary("", K, "bridge_lp"))
N = 5000; LP = pd.DataFrame(runs).drop(columns="检验"); LP.round(8).to_csv(R / "表5附_标签传播100次.csv", index=False, encoding="utf-8-sig")
rg = lambda c: f"{LP[c].min():.2f} 到 {LP[c].max():.2f}"
print("标签传播 100 次：实际差", rg("实际差（班内）"), "，感知差", rg("感知差（班内）"), "，感知差 p<0.05 的次数", int((LP["感知差p"] < .05).sum()))
rows = [summary("主结果（Louvain）", K, "bridge"), summary("换成贪心模块度算法", K, "bridge_gr"), {"检验": "换成标签传播算法（100 次取中位数）", **LP.median().to_dict()}, summary("只看参与率 80% 以上的班", K[hi], "bridge")]
T5 = pd.DataFrame(rows).round(8); T5.to_csv(R / "表5_跨社区联系.csv", index=False, encoding="utf-8-sig"); print(T5.T.to_string())

# ---------- 5. 稳健性：未参与者不能提名别人，可能压低实际入度 ----------
cb = P.groupby("class_id").bias_popularity.mean(); print("班级平均人气偏差与参与率的秩相关", spearmanr(cb, cls.participation[cb.index]))
q = P[P.class_id.map(cls.participation) >= 0.8]; print("参与率>=80%的班", len(q), "高估/准确/低估", [(q.bias_popularity > 0).mean().round(3), (q.bias_popularity == 0).mean().round(3), (q.bias_popularity < 0).mean().round(3)])
hid, ill = K[(K.dec_betweenness >= 9) & (K.perceived_decile <= 3)], K[(K.dec_betweenness <= 2) & (K.perceived_decile >= 8)]
print("实际前20%却自评后30%:", len(hid), "/", (K.dec_betweenness >= 9).sum(), " 实际后20%却自评前30%:", len(ill), "/", (K.dec_betweenness <= 2).sum())
keep = ["uid", "class_id", "female", "indegree", "perceived_popularity", "bias_popularity", "dec_betweenness", "perceived_decile", "bias_betweenness", "bridge", "community"]
pd.concat([hid.assign(类型="实际居中却自评边缘"), ill.assign(类型="实际边缘却自评居中")])[["类型"] + keep].sort_values(["类型", "bias_betweenness"]).to_csv(R / "典型个案清单.csv", index=False, encoding="utf-8-sig")

# ================= 图 =================
plt.rcParams.update({"font.family": ["Microsoft YaHei"], "axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.linewidth": .8,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0})
BLUE, RED, MID, GRID, INK2 = "#257de0", "#ec4647", "#c9c9c9", "#e7e7e7", "#666666"
def save(fig, name): fig.savefig(R / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 2.1))
for i, r in enumerate([T1.iloc[0], T1.iloc[1]]):
    L = 0
    for k, c, tc in [("低估", BLUE, "white"), ("准确", MID, "#191919"), ("高估", RED, "white")]:
        ax.barh(1 - i, r[k], left=L, color=c, height=.5, edgecolor="white", linewidth=2, label=k if i == 0 else None); ax.text(L + r[k] / 2, 1 - i, f"{r[k]:.1%}", ha="center", va="center", color=tc); L += r[k]
    ax.text(1.02, 1 - i, f"随机猜的准确率 {r['随机猜的准确率']:.1%}", va="center", color=INK2)
ax.set_yticks([1, 0]); ax.set_yticklabels([f"人气（{len(P)} 人）", f"中心性（{len(K)} 人）"], color="#191919"); ax.set_xlim(0, 1); ax.set_xticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1, handleheight=1); save(fig, "图2_高估低估比例.png")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
for ax, d, B, per, act, xl, yl, hi_ in [(axs[0], P[P.outlier_popularity == 0], B1, "perceived_popularity", "ind_g", "实际人气：被几位同学提名", "自己估计的人气", 6), (axs[1], K, B2, "perceived_decile", "dec_betweenness", "实际中心性：介数在班内的十分位", "自己估计的十分位", 10)]:
    lo = 0 if act == "ind_g" else 1; c = d.groupby([act, per]).size().reset_index(name="k")
    ax.scatter(c[act], c[per], s=c.k * (6 if lo == 0 else 9), color="#cce3fd", linewidth=0, zorder=1)
    ax.fill_between(B["实际"], B["随机猜下限"], B["随机猜上限"], color="#9c9c9c", alpha=.35, linewidth=0, zorder=2, label="随机猜的 95% 范围")
    ax.plot([lo, hi_], [lo, hi_], color=INK2, ls=(0, (4, 3)), lw=1.2, zorder=3, label="完全准确")
    ax.plot(B["实际"], B["感知均值"], color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=4, label="实测平均值")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); ax.set_xticks(B["实际"])
axs[0].set_xticklabels(["0", "1", "2", "3", "4", "5", "6 及以上"]); axs[1].set_yticks(range(1, 11)); axs[0].set_title("人气：估计值随实际值上升", loc="left", fontsize=11); axs[1].set_title("中心性：估计值只随实际值微弱变化", loc="left", fontsize=11)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.04)); fig.tight_layout(rect=(0, 0, 1, .97)); save(fig, "图3_感知与实际.png")

fig, ax = plt.subplots(figsize=(7.2, 2.3)); t = T5.iloc[0]
for y, lab, a, b, k in [(1, "只在社区内有联系", t["实际_社区内"], t["感知_社区内"], int(t["人数"] - t["跨社区人数"])), (0, "有跨社区联系", t["实际_跨社区"], t["感知_跨社区"], int(t["跨社区人数"]))]:
    ax.plot([a, b], [y, y], color=MID, lw=2.5, zorder=1); ax.scatter(a, y, s=95, color="#191919", edgecolor="white", linewidth=1.5, zorder=2, label="实际" if y else None); ax.scatter(b, y, s=95, color=BLUE, edgecolor="white", linewidth=1.5, zorder=2, label="自己估计" if y else None)
    for v, o in [(a, b), (b, a)]: ax.text(v + (.17 if v > o else -.17), y, f"{v + 1e-9:.1f}", ha="left" if v > o else "right", va="center")
ax.set_yticks([1, 0]); ax.set_yticklabels([f"只在社区内有联系（{int(t['人数'] - t['跨社区人数'])} 人）", f"有跨社区联系（{int(t['跨社区人数'])} 人）"], color="#191919"); ax.set_ylim(-.5, 1.5); ax.set_xlim(1, 10); ax.set_xticks(range(1, 11)); ax.set_xlabel("中心性十分位（10 为最中心）"); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0)); save(fig, "图4_跨社区联系.png")

C0 = 6; g = n[n.class_id == C0].reset_index(drop=True); H = nx.Graph(); H.add_nodes_from(g.uid); H.add_edges_from((u, v) for u, v in W.edges if u in H and v in H); pos = nx.kamada_kawai_layout(H); div = LinearSegmentedColormap.from_list("d", [BLUE, "#efefef", RED])
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.9))
for ax, col, lim, ti, sf in [(axs[0], "bias_popularity", 5, "人气偏差（人数）", " 以上"), (axs[1], "bias_betweenness", 9, "中心性偏差（十分位）", "")]:
    for u, v in H.edges: ax.plot(*zip(pos[u], pos[v]), color="#d9d9d9", lw=.7, zorder=1)
    xy = np.array([pos[u] for u in g.uid]); s = 30 + 260 * (g.betweenness / g.betweenness.max()) ** .7; m = g[col].notna()
    sc = ax.scatter(*xy[m].T, s=s[m], c=g[col][m], cmap=div, norm=TwoSlopeNorm(0, -lim, lim), edgecolor="#8a8a8a", linewidth=.6, zorder=2); ax.scatter(*xy[~m].T, s=s[~m], facecolor="white", edgecolor="#8a8a8a", linewidth=1, linestyle="--", zorder=2)
    ax.set_title(ti, loc="left", fontsize=11); ax.axis("off"); cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=.6, aspect=28, pad=.02); cb.outline.set_visible(False); cb.set_ticks([-lim, 0, lim]); cb.set_ticklabels([f"低估 {lim}{sf}", "准确", f"高估 {lim}{sf}"])
fig.tight_layout(); save(fig, "图1_偏差编码示例_6班.png")
