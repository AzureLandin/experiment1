# -*- coding: utf-8 -*-
"""
模块 1：子问题 1.1（A 区现有 20 个平台管辖范围分配）

实验内容：
  * Baseline：最短路径就近分配（图上 Voronoi 划分）；
  * 核心拓展：3 分钟硬约束 + 无飞地连通（SCF）硬约束下的双口径工作量均衡 MILP；
    口径 A = L1 总绝对偏差，口径 B = 极差 Range，各自对 alpha in [0,1] 扫描 11 组解。

运行：python src/exp_q1_1.py
"""
import csv
import json
import os
import time

import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

import data_loader as dl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results", "q1")
T0 = 3.0


def setup(d):
    """构建每个节点的合法平台候选集 P(j) 与每个平台的候选节点集 V(i)。"""
    D, idx, A, P0 = d["D_A"], d["idx"], d["A_nodes"], d["P0"]
    crime = d["crime"]
    R = sum(crime[n] for n in A)
    meanW = R / len(P0)

    timeout = {}
    Pj = {}
    for j in A:
        near_i = min(P0, key=lambda i: D[idx[j], idx[i]])
        near_d = D[idx[j], idx[near_i]]
        if near_d <= T0:
            Pj[j] = [i for i in P0 if D[idx[j], idx[i]] <= T0 + 1e-9]
        else:
            Pj[j] = [near_i]
            timeout.setdefault(near_i, []).append(j)

    Vi = {}
    for i in P0:
        Vi[i] = sorted(
            [k for k in A if D[idx[k], idx[i]] <= T0 + 1e-9] + timeout.get(i, [])
        )
    return {"Pj": Pj, "Vi": Vi, "timeout": timeout, "R": R, "meanW": meanW}


# --------------------------------------------------------------------------
# 指标计算
# --------------------------------------------------------------------------
def metrics(d, assign):
    """给定 assign: {节点j: 平台i}，计算全部实验指标。"""
    D, idx, A, P0, G = d["D_A"], d["idx"], d["A_nodes"], d["P0"], d["G_A"]
    crime = d["crime"]
    t = {j: D[idx[assign[j]], idx[j]] for j in A}
    covered = [j for j in A if t[j] <= T0 + 1e-9]
    late = sorted(A, key=lambda j: -t[j])
    late = [(j, assign[j], round(t[j], 4)) for j in late if t[j] > T0 + 1e-9]

    # 路段最不利点覆盖（按里程）
    total_len = 0.0
    covered_len = 0.0
    bad_edges = []
    for u, v in G.edges():
        w = G[u][v]["weight"]
        total_len += w
        pu, pv = assign[u], assign[v]
        te = (D[idx[pu], idx[u]] + D[idx[pv], idx[v]] + w) / 2.0
        if te <= T0 + 1e-9:
            covered_len += w
        else:
            bad_edges.append((u, v, round(te, 4)))

    W = {i: sum(crime[j] for j in A if assign[j] == i) for i in P0}
    cnt = {i: sum(1 for j in A if assign[j] == i) for i in P0}
    wv = np.array([W[i] for i in P0])
    conn = {}
    for i in P0:
        nodes = [j for j in A if assign[j] == i]
        conn[i] = nx.is_connected(G.subgraph(nodes))
    R = sum(crime[j] for j in A)
    return {
        "n_covered": len(covered),
        "coverage_pct": 100.0 * len(covered) / len(A),
        "late_nodes": late,
        "n_late": len(late),
        "Dmax": max(t.values()),
        "mean_time": float(np.mean([t[j] for j in A])),
        "weighted_time": sum(crime[j] * t[j] for j in A) / R,
        "edge_coverage_pct": 100.0 * covered_len / total_len,
        "n_bad_edges": len(bad_edges),
        "bad_edges": bad_edges,
        "W": W,
        "cnt": cnt,
        "W_std": float(np.std(wv)),
        "W_range": float(wv.max() - wv.min()),
        "W_cv": float(np.std(wv) / np.mean(wv)),
        "W_min": float(wv.min()),
        "W_max": float(wv.max()),
        "L1_dev": float(np.sum(np.abs(wv - wv.mean()))),
        "n_connected": sum(conn.values()),
        "conn": conn,
    }


def baseline(d, ctx):
    """就近分配；距离并列时按当前工作量较小者打破平局。"""
    D, idx, A, P0, crime = d["D_A"], d["idx"], d["A_nodes"], d["P0"], d["crime"]
    assign = {}
    load = {i: 0.0 for i in P0}
    ties = 0
    for j in A:
        cand = ctx["Pj"][j]
        best = min(D[idx[j], idx[i]] for i in cand)
        tied = [i for i in cand if abs(D[idx[j], idx[i]] - best) < 1e-9]
        if len(tied) > 1:
            ties += 1
        chosen = min(tied, key=lambda i: (load[i], i))
        assign[j] = chosen
        load[chosen] += crime[j]
    return assign, ties


# --------------------------------------------------------------------------
# 均衡 MILP
# --------------------------------------------------------------------------
def solve_balance(d, ctx, mode="L1", alpha=0.5, time_limit=120):
    """返回 (assign, status_dict)。mode ∈ {'L1','Range'}。"""
    D, idx, A, P0, G = d["D_A"], d["idx"], d["A_nodes"], d["P0"], d["G_A"]
    crime = d["crime"]
    Pj, Vi, R, meanW = ctx["Pj"], ctx["Vi"], ctx["R"], ctx["meanW"]
    assert mode in ("L1", "Range")

    lb, ub, integ = [], [], []
    def addvar(l, u, t):
        k = len(lb); lb.append(l); ub.append(u); integ.append(t); return k

    xvar = {}
    for j in A:
        for i in Pj[j]:
            xvar[(i, j)] = addvar(0, 1, 1)
    if mode == "L1":
        balvar = {i: addvar(0, np.inf, 0) for i in P0}  # u_i
    else:
        balvar = {"wmin": addvar(0, np.inf, 0), "wmax": addvar(0, np.inf, 0)}
    fvar = {}
    for i in P0:
        for u, v in G.subgraph(Vi[i]).edges():
            fvar[(i, u, v)] = addvar(0, len(Vi[i]) - 1, 0)
            fvar[(i, v, u)] = addvar(0, len(Vi[i]) - 1, 0)
    n = len(lb)

    rows, cols, vals, clb, cub = [], [], [], [], []
    def add(co, l, u):
        r = len(clb)
        for k, v in co.items():
            if abs(v) > 1e-15:
                rows.append(r); cols.append(k); vals.append(v)
        clb.append(l); cub.append(u)

    # 唯一归属
    for j in A:
        add({xvar[(i, j)]: 1 for i in Pj[j]}, 1, 1)
    # 平台自辖
    for i in P0:
        lb[xvar[(i, i)]] = ub[xvar[(i, i)]] = 1

    def wcoef(i, sign):
        return {xvar[(i, j)]: sign * crime[j] for j in Vi[i] if (i, j) in xvar}

    # 均衡约束
    if mode == "L1":
        for i in P0:
            co = wcoef(i, 1); co[balvar[i]] = -1
            add(co, -np.inf, meanW)                       # W_i - mean - u_i <= 0
            co = wcoef(i, -1); co[balvar[i]] = -1
            add(co, -np.inf, -meanW)                      # mean - W_i - u_i <= 0
    else:
        for i in P0:
            co = wcoef(i, 1); co[balvar["wmax"]] = -1
            add(co, -np.inf, 0)                           # W_i <= Wmax
            co = wcoef(i, -1); co[balvar["wmin"]] = 1
            add(co, -np.inf, 0)                           # Wmin <= W_i

    # 无飞地连通：单商品流 SCF
    for i in P0:
        Vis = set(Vi[i])
        N = {j: [u for u in G.neighbors(j) if u in Vis] for j in Vi[i]}
        for j in Vi[i]:
            if j == i:
                continue
            co = {}
            for u in N[j]:
                k = fvar[(i, u, j)]; co[k] = co.get(k, 0) + 1
            for v in N[j]:
                k = fvar[(i, j, v)]; co[k] = co.get(k, 0) - 1
            if (i, j) in xvar:
                co[xvar[(i, j)]] = co.get(xvar[(i, j)], 0) - 1
            add(co, 0, 0)                                 # inflow - outflow = x_ij
            co = {fvar[(i, u, j)]: 1 for u in N[j]}
            if (i, j) in xvar:
                co[xvar[(i, j)]] = -(len(Vi[i]) - 1)
            add(co, -np.inf, 0)                            # inflow <= (|V|-1) x_ij
        co = {}
        for v in N[i]:
            k = fvar[(i, i, v)]; co[k] = co.get(k, 0) + 1
        for u in N[i]:
            k = fvar[(i, u, i)]; co[k] = co.get(k, 0) - 1
        for j in Vi[i]:
            if j != i and (i, j) in xvar:
                co[xvar[(i, j)]] = co.get(xvar[(i, j)], 0) - 1
        add(co, 0, 0)                                      # 源点供出全部需求

    Am = coo_matrix((vals, (rows, cols)), shape=(len(clb), n)).tocsr()

    # 目标：归一化 均衡 + 发案率加权响应时间
    c = np.zeros(n)
    tie = 1e-6 if (mode == "Range" and alpha >= 1.0 - 1e-9) else 0.0
    for (i, j), k in xvar.items():
        c[k] = ((1 - alpha) + tie) * crime[j] * D[idx[j], idx[i]] / (R * T0)
    if mode == "L1":
        for i in P0:
            c[balvar[i]] = alpha / R
    else:
        c[balvar["wmax"]] = alpha / meanW
        c[balvar["wmin"]] = -alpha / meanW

    t0 = time.time()
    res = milp(
        c=c, integrality=np.array(integ),
        bounds=Bounds(np.array(lb), np.array(ub)),
        constraints=LinearConstraint(Am, np.array(clb), np.array(cub)),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-7},
    )
    status = {
        "status_code": int(res.status),
        "status": res.message,
        "optimal": bool(res.status == 0),
        "gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
        "runtime_s": round(time.time() - t0, 3),
        "nvars": n, "nconstraints": len(clb),
    }
    if res.x is None:
        return None, status
    assign = {}
    for j in A:
        cand = Pj[j]
        assign[j] = max(cand, key=lambda i: res.x[xvar[(i, j)]])
    return assign, status


# --------------------------------------------------------------------------
# 输出辅助
# --------------------------------------------------------------------------
def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def row_metrics(m, st):
    return [
        m["n_covered"], round(m["coverage_pct"], 4), m["n_late"],
        round(m["Dmax"], 4), round(m["mean_time"], 4), round(m["weighted_time"], 4),
        round(m["edge_coverage_pct"], 4), m["n_bad_edges"],
        round(m["W_min"], 4), round(m["W_max"], 4), round(m["W_range"], 4),
        round(m["W_std"], 4), round(m["W_cv"], 4), round(m["L1_dev"], 4),
        m["n_connected"], st["optimal"], round(st["gap"], 6), st["runtime_s"],
    ]

MET_HEADER = [
    "n_covered_3min", "coverage_pct", "n_late_nodes", "Dmax_min", "mean_time_min",
    "weighted_time_min", "edge_coverage_pct", "n_bad_edges",
    "W_min", "W_max", "W_range", "W_std", "W_cv", "L1_dev",
    "n_connected_regions", "optimal", "mip_gap", "runtime_s",
]


def main():
    d = dl.load(); dl.validate(d)
    ctx = setup(d)
    D, idx, A, P0, G = d["D_A"], d["idx"], d["A_nodes"], d["P0"], d["G_A"]
    crime = d["crime"]

    # ---- Baseline ----
    assign0, ties = baseline(d, ctx)
    m0 = metrics(d, assign0)
    print(f"[Baseline] coverage={m0['coverage_pct']:.2f}%  Dmax={m0['Dmax']:.3f}  "
          f"W_std={m0['W_std']:.3f}  edge_cov={m0['edge_coverage_pct']:.2f}%  ties={ties}")
    rows = []
    for i in P0:
        nodes = sorted(j for j in A if assign0[j] == i)
        ds = [D[idx[j], idx[i]] for j in nodes]
        rows.append([f"A{i}", i, len(nodes), " ".join(map(str, nodes)),
                     round(sum(crime[j] for j in nodes), 4),
                     round(max(ds), 4) if ds else 0, round(float(np.mean(ds)), 4) if ds else 0,
                     int(m0["conn"][i])])
    write_csv(os.path.join(RESULTS, "q1_1_baseline_assignment.csv"),
              ["platform", "node", "n_nodes", "nodes", "workload", "max_dist_km", "mean_dist_km", "connected"],
              rows)

    # ---- 双口径 alpha 扫描 ----
    alphas = [round(0.1 * k, 1) for k in range(11)]
    solutions = {}
    for mode, fname in [("L1", "q1_1_ext_pareto_L1.csv"), ("Range", "q1_1_ext_pareto_Range.csv")]:
        prows = []
        for a in alphas:
            assign, st = solve_balance(d, ctx, mode=mode, alpha=a)
            if assign is None:
                print(f"[{mode}] alpha={a} FAILED: {st['status']}")
                continue
            m = metrics(d, assign)
            prows.append([a] + row_metrics(m, st))
            print(f"[{mode}] alpha={a:.1f} L1dev={m['L1_dev']:.2f} range={m['W_range']:.2f} "
                  f"std={m['W_std']:.3f} Tw={m['weighted_time']:.4f} "
                  f"Dmax={m['Dmax']:.3f} conn={m['n_connected']} gap={st['gap']:.2e} t={st['runtime_s']}s")
            solutions[(mode, a)] = assign
        write_csv(os.path.join(RESULTS, fname), ["alpha"] + MET_HEADER, prows)

    # ---- 折中解比较 (alpha = 0.5) ----
    a_mid = 0.5
    sols = {
        "Baseline": assign0,
        "L1_balanced": solutions[("L1", a_mid)],
        "Range_balanced": solutions[("Range", a_mid)],
    }
    rows = []
    for i in P0:
        rec = [f"A{i}", i]
        for name, asg in sols.items():
            nodes = sorted(j for j in A if asg[j] == i)
            ds = [D[idx[j], idx[i]] for j in nodes]
            rec += [len(nodes), round(sum(crime[j] for j in nodes), 4),
                    round(max(ds), 4) if ds else 0,
                    round(float(np.mean(ds)), 4) if ds else 0,
                    " ".join(map(str, nodes))]
        rows.append(rec)
    header = ["platform", "node"]
    for name in sols:
        header += [f"{name}_n", f"{name}_workload", f"{name}_maxdist", f"{name}_meandist", f"{name}_nodes"]
    write_csv(os.path.join(RESULTS, "q1_1_recommended_comparison.csv"), header, rows)

    # 汇总指标 + 推荐方案节点分配（供可视化使用）
    summary = {"baseline": metrics(d, assign0), "ties_in_baseline": ties}
    for mode in ("L1", "Range"):
        for a in alphas:
            key = f"{mode}_{a:.1f}"
            summary[key] = metrics(d, solutions[(mode, a)])
    with open(os.path.join(RESULTS, "q1_1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    with open(os.path.join(RESULTS, "q1_1_solutions.json"), "w", encoding="utf-8") as f:
        json.dump({k: {str(j): int(i) for j, i in v.items()} for k, v in sols.items()},
                  f, ensure_ascii=False, indent=2)

    print("[q1.1] saved CSVs and JSON to", RESULTS)
    return sols


if __name__ == "__main__":
    main()
