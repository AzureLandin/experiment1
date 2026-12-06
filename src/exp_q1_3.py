# -*- coding: utf-8 -*-
"""
模块 3：子问题 1.3（A 区新增 2~5 个平台个数与选址优化）

实验内容：
  * Baseline 1：最小全覆盖平台数 m_min（集合覆盖）；
  * Baseline 2：p-中心选址（对 m=2..5 最小化最大最近到达时间）；
  * 核心拓展：选址-分配联合多目标 MILP（m=2..5 × 3 组权重）；
  * 数量决策：m=0,2,3,4,5 全指标对比 + 全封锁附加收益检验。

运行：python src/exp_q1_3.py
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
import exp_q1_1 as e11
import exp_q1_2 as e12

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results", "q1")
T0 = 3.0


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# --------------------------------------------------------------------------
# Baseline 1：最小全覆盖平台数
# --------------------------------------------------------------------------
def min_cover(d):
    D, idx, A, P0 = d["D_A"], d["idx"], d["A_nodes"], d["P0"]
    Cnodes = [j for j in A if min(D[idx[j], idx[i]] for i in P0) > T0]
    rows, cols, vals = [], [], []
    for k, j in enumerate(Cnodes):
        for i in range(21, 93):
            if D[idx[j], idx[i]] <= T0 + 1e-9:
                rows.append(k); cols.append(i - 21); vals.append(1)
    M = coo_matrix((vals, (rows, cols)), shape=(len(Cnodes), 72)).tocsr()
    res = milp(c=np.ones(72), integrality=np.ones(72), bounds=Bounds(0, 1),
               constraints=LinearConstraint(M, 1, np.inf),
               options={"mip_rel_gap": 1e-9})
    sites = [i + 21 for i, v in enumerate(res.x) if v > 0.5]
    return {"m_min": int(round(res.fun)), "sites": sites, "uncovered": Cnodes,
            "optimal": bool(res.status == 0)}


# --------------------------------------------------------------------------
# Baseline 2：p-中心（二分搜索候选半径 + 精确集合覆盖可行性）
# --------------------------------------------------------------------------
def _cover_feasible(d, radius, m, want_sites=False):
    D, idx, A, P0 = d["D_A"], d["idx"], d["A_nodes"], d["P0"]
    need = [j for j in A if min(D[idx[j], idx[i]] for i in P0) > radius + 1e-9]
    rows, cols, vals = [], [], []
    for k, j in enumerate(need):
        for i in range(21, 93):
            if D[idx[j], idx[i]] <= radius + 1e-9:
                rows.append(k); cols.append(i - 21); vals.append(1)
    M = coo_matrix((vals, (rows, cols)), shape=(max(len(need), 1), 72)).tocsr()
    lb, ub = np.zeros(72), np.ones(72)
    clb = np.ones(len(need)) if need else np.array([])
    cub = np.full(len(need), np.inf) if need else np.array([])
    cons = [LinearConstraint(M, clb, cub), LinearConstraint(np.ones((1, 72)), m, m)] if len(need) else [
        LinearConstraint(np.ones((1, 72)), m, m)]
    res = milp(c=np.zeros(72), integrality=np.ones(72), bounds=Bounds(lb, ub),
               constraints=cons, options={"time_limit": 30, "mip_rel_gap": 1e-9})
    ok = bool(res.status == 0)
    sites = [i + 21 for i, v in enumerate(res.x) if v > 0.5] if ok and want_sites else []
    return ok, sites


def pcenter(d, m):
    candidates = sorted(set(round(float(v), 9) for v in d["D_A"].ravel()))
    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        ok, _ = _cover_feasible(d, candidates[mid], m)
        if ok: hi = mid
        else: lo = mid + 1
    T = candidates[lo]
    ok, sites = _cover_feasible(d, T, m, want_sites=True)
    return {"m": m, "Dmax": T, "sites": sites, "optimal": ok}


# --------------------------------------------------------------------------
# 指标（支持任意平台集合）
# --------------------------------------------------------------------------
def metrics_m(d, assign, active):
    D, idx, A, G = d["D_A"], d["idx"], d["A_nodes"], d["G_A"]
    crime = d["crime"]
    R = sum(crime[j] for j in A)
    t = {j: D[idx[assign[j]], idx[j]] for j in A}
    cov = sum(1 for j in A if t[j] <= T0 + 1e-9)
    total_len = sum(G[u][v]["weight"] for u, v in G.edges())
    covered_len = sum(G[u][v]["weight"] for u, v in G.edges()
                      if (D[idx[assign[u]], idx[u]] + D[idx[assign[v]], idx[v]] + G[u][v]["weight"]) / 2 <= T0 + 1e-9)
    W = {i: sum(crime[j] for j in A if assign[j] == i) for i in active}
    wv = np.array([W[i] for i in active])
    conn = sum(1 for i in active if nx.is_connected(G.subgraph([j for j in A if assign[j] == i])))
    return {
        "n_covered": cov, "coverage_pct": 100.0 * cov / len(A),
        "Dmax": max(t.values()),
        "weighted_time": sum(crime[j] * t[j] for j in A) / R,
        "edge_coverage_pct": 100.0 * covered_len / total_len,
        "W": {str(i): W[i] for i in active},
        "W_min": float(wv.min()), "W_max": float(wv.max()),
        "W_range": float(wv.max() - wv.min()),
        "W_std": float(np.std(wv)), "W_cv": float(np.std(wv) / np.mean(wv)),
        "L1_dev": float(np.sum(np.abs(wv - wv.mean()))),
        "n_platforms": len(active), "n_connected": conn,
    }


# --------------------------------------------------------------------------
# 核心拓展：选址-分配联合多目标 MILP
# --------------------------------------------------------------------------
def joint(d, m, beta, pcenter_T, mc, time_limit=180, l1_ref=None, tw_ref=None):
    """
    v2 联合选址-分配 MILP：

    1) 节点级分配半径：
       - m >= m_min（全覆盖情景）：所有节点 radius = T0 = 3.0 min，
         不再把 m=4,5 锁死在 p-中心极值 2.708/2.385，释放均衡调剂空间；
       - m <  m_min（部分覆盖情景）：1.1 原 86 个 3 分钟达标节点 radius = 3.0，
         锁住不让其退化；仅 6 个原超时节点 radius = p-中心最优 Dmax。
    2) 对全部 20+m 个已建平台施加单商品流（SCF）无飞地连通硬约束，
       与 1.1 建模严谨度完全一致。
    """
    D, idx, A, P0, G = d["D_A"], d["idx"], d["A_nodes"], d["P0"], d["G_A"]
    crime = d["crime"]
    R = sum(crime[j] for j in A)
    meanW = R / (20 + m)
    if l1_ref is None or tw_ref is None:
        with open(os.path.join(RESULTS, "q1_1_summary.json"), encoding="utf-8") as f:
            b = json.load(f)["baseline"]
        l1_ref = b["L1_dev"] if l1_ref is None else l1_ref
        tw_ref = b["weighted_time"] if tw_ref is None else tw_ref

    covered0 = {j for j in A if min(D[idx[j], idx[i]] for i in P0) <= T0 + 1e-9}
    radius = {}
    for j in A:
        if m >= mc["m_min"] or j in covered0:
            radius[j] = T0
        else:
            radius[j] = max(T0, pcenter_T)
    cand_all = list(range(21, 93))

    def addvar(l, u, t):
        k = len(lb); lb.append(l); ub.append(u); integ.append(t); return k

    lb, ub, integ = [], [], []
    zvar = {i: addvar(0, 1, 1) for i in cand_all}
    xvar = {}
    for j in A:
        for i in P0 + cand_all:
            if D[idx[j], idx[i]] <= radius[j] + 1e-9:
                xvar[(i, j)] = addvar(0, 1, 1)
    uvar = {i: addvar(0, np.inf, 0) for i in P0 + cand_all}
    Vi = {i: sorted(j for j in A if (i, j) in xvar) for i in P0 + cand_all}
    fvar = {}
    for i in P0 + cand_all:
        if len(Vi[i]) < 2:
            continue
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

    add({zvar[i]: 1 for i in cand_all}, m, m)
    for j in A:
        add({xvar[(i, j)]: 1 for i in P0 + cand_all if (i, j) in xvar}, 1, 1)
    for (i, j), k in xvar.items():
        if i >= 21:
            add({k: 1, zvar[i]: -1}, -np.inf, 0)                  # x_ij <= z_i
    # 平台自辖：现有平台必辖自身；候选平台若被选中则必辖自身
    for i in P0:
        lb[xvar[(i, i)]] = ub[xvar[(i, i)]] = 1
    for i in cand_all:
        add({zvar[i]: 1, xvar[(i, i)]: -1}, -np.inf, 0)           # x_ii >= z_i

    # 工作量均衡
    for i in P0 + cand_all:
        co = {xvar[(i, j)]: crime[j] for j in Vi[i]}
        if i >= 21:
            co[zvar[i]] = -meanW
            co[uvar[i]] = -1
            add(co, -np.inf, 0)                                   # W_i - meanW*z_i <= u_i
            co = {xvar[(i, j)]: -crime[j] for j in Vi[i]}
            co[zvar[i]] = meanW; co[uvar[i]] = -1
            add(co, -np.inf, 0)                                   # meanW*z_i - W_i <= u_i
        else:
            co[uvar[i]] = -1
            add(co, -np.inf, meanW)                               # W_i - meanW <= u_i
            co = {xvar[(i, j)]: -crime[j] for j in Vi[i]}
            co[uvar[i]] = -1
            add(co, -np.inf, -meanW)                              # meanW - W_i <= u_i

    # 无飞地连通：单商品流 SCF（对全部 92 个可能建平台的节点都建立）
    for i in P0 + cand_all:
        if len(Vi[i]) < 2:
            continue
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
            add(co, 0, 0)                                         # inflow - outflow = x_ij
            co = {fvar[(i, u, j)]: 1 for u in N[j]}
            if (i, j) in xvar:
                co[xvar[(i, j)]] = -(len(Vi[i]) - 1)
            add(co, -np.inf, 0)                                   # inflow <= (|V|-1) x_ij
        co = {}
        for v in N[i]:
            k = fvar[(i, i, v)]; co[k] = co.get(k, 0) + 1
        for u in N[i]:
            k = fvar[(i, u, i)]; co[k] = co.get(k, 0) - 1
        for j in Vi[i]:
            if j != i:
                co[xvar[(i, j)]] = co.get(xvar[(i, j)], 0) - 1
        add(co, 0, 0)                                             # 源点供出全部需求

    Am = coo_matrix((vals, (rows, cols)), shape=(len(clb), n)).tocsr()
    c = np.zeros(n)
    for (i, j), k in xvar.items():
        c[k] = (1 - beta) * crime[j] * D[idx[j], idx[i]] / (R * tw_ref)
    for i in P0 + cand_all:
        c[uvar[i]] = beta / l1_ref
    t0 = time.time()
    res = milp(c=c, integrality=np.array(integ), bounds=Bounds(np.array(lb), np.array(ub)),
               constraints=LinearConstraint(Am, np.array(clb), np.array(cub)),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-6})
    st = {"optimal": bool(res.status == 0), "status": res.message,
          "gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
          "fun": float(res.fun) if res.fun is not None else None,
          "runtime_s": round(time.time() - t0, 2), "nvars": n, "nconstraints": len(clb),
          "radius_m4p": {str(j): round(radius[j], 4) for j in A if j in mc["uncovered"]}}
    if res.x is None:
        return None, None, st
    sites = [i for i in cand_all if res.x[zvar[i]] > 0.5]
    assign = {}
    for j in A:
        cand = [i for i in P0 + sites if (i, j) in xvar]
        assign[j] = max(cand, key=lambda i: res.x[xvar[(i, j)]])
    return assign, sites, st


# --------------------------------------------------------------------------
def main():
    d = dl.load(); dl.validate(d)
    P0, A = d["P0"], d["A_nodes"]
    D, idx = d["D_A"], d["idx"]

    mc = min_cover(d)
    print(f"[min cover] m_min={mc['m_min']}, sites={mc['sites']}, uncovered={mc['uncovered']}")
    with open(os.path.join(RESULTS, "q1_3_min_cover.json"), "w", encoding="utf-8") as f:
        json.dump(mc, f, ensure_ascii=False, indent=2)

    pcs = {}
    for m in (2, 3, 4, 5):
        pc = pcenter(d, m); pcs[m] = pc
        print(f"[p-center] m={m} Dmax={pc['Dmax']:.4f} sites={pc['sites']}")

    # m=0 基线（复用 1.1 Baseline）
    with open(os.path.join(RESULTS, "q1_1_summary.json"), encoding="utf-8") as f:
        s0 = json.load(f)["baseline"]
    base_metrics = {
        "coverage_pct": s0["coverage_pct"], "Dmax": s0["Dmax"],
        "weighted_time": s0["weighted_time"], "edge_coverage_pct": s0["edge_coverage_pct"],
        "W_min": s0["W_min"], "W_max": s0["W_max"], "W_range": s0["W_range"],
        "W_std": s0["W_std"], "W_cv": s0["W_cv"], "L1_dev": s0["L1_dev"],
    }

    beta_list = [0.7, 0.5, 0.3]
    sens_rows, sum_rows, solution_store = [], [], {}
    for m in (2, 3, 4, 5):
        cap = pcs[m]["Dmax"]
        for beta in beta_list:
            assign, sites, st = joint(d, m, beta, cap, mc)
            if assign is None:
                print(f"[joint] m={m} beta={beta} FAILED {st['status']}")
                continue
            active = P0 + sites
            mtr = metrics_m(d, assign, active)
            assert mtr["n_connected"] == len(active), (m, beta, mtr["n_connected"], len(active))
            sens_rows.append([m, beta, " ".join(map(str, sites)), round(mtr["Dmax"], 4),
                              round(mtr["weighted_time"], 4), round(mtr["W_std"], 4),
                              round(mtr["W_range"], 4), round(mtr["L1_dev"], 4),
                              mtr["coverage_pct"], mtr["edge_coverage_pct"],
                              mtr["n_connected"], len(active),
                              st["optimal"], st["gap"], st["runtime_s"], st["nvars"], st["nconstraints"]])
            print(f"[joint] m={m} beta={beta:.1f} sites={sites} cov={mtr['coverage_pct']:.1f}% "
                  f"Dmax={mtr['Dmax']:.3f} Tw={mtr['weighted_time']:.4f} "
                  f"Wstd={mtr['W_std']:.3f} range={mtr['W_range']:.2f} "
                  f"gap={st['gap']:.1e} t={st['runtime_s']}s")
            solution_store[(m, beta)] = {"assign": assign, "sites": sites, "metrics": mtr, "status": st}

    write_csv(os.path.join(RESULTS, "q1_3_sensitivity_weights.csv"),
              ["m", "beta_balance", "new_sites", "Dmax_min", "weighted_time_min",
               "W_std", "W_range", "L1_dev", "coverage_pct", "edge_coverage_pct",
               "n_connected_regions", "n_platforms",
               "optimal", "mip_gap", "runtime_s", "nvars", "nconstraints"], sens_rows)

    # 综合对比：每个 m 取 beta=0.5（均衡与时效并重）作为代表方案
    for m in (2, 3, 4, 5):
        rec = solution_store[(m, 0.5)]
        mtr = rec["metrics"]
        sites = rec["sites"]
        # 附加收益：加入新平台后重跑全封锁
        platforms = P0 + sites
        disp, st_d = e12.solve_dispatch(d, "minmax", platforms=platforms)
        base_T = 8.015456859909348
        sum_rows.append([m, " ".join(map(str, sites)), mtr["coverage_pct"],
                         mtr["edge_coverage_pct"], round(mtr["Dmax"], 4),
                         round(mtr["weighted_time"], 4),
                         round(mtr["W_min"], 4), round(mtr["W_max"], 4),
                         round(mtr["W_range"], 4), round(mtr["W_std"], 4),
                         round(mtr["W_cv"], 4), round(mtr["L1_dev"], 4),
                         round(disp["Tmax"], 4) if disp else "",
                         round(disp["Tmax"] - base_T, 4) if disp else "",
                         mtr["n_platforms"]])
    sum_rows.insert(0, [0, "", base_metrics["coverage_pct"], base_metrics["edge_coverage_pct"],
                        base_metrics["Dmax"], base_metrics["weighted_time"],
                        base_metrics["W_min"], base_metrics["W_max"], base_metrics["W_range"],
                        base_metrics["W_std"], base_metrics["W_cv"], base_metrics["L1_dev"],
                        8.0155, 0.0, 20])
    write_csv(os.path.join(RESULTS, "q1_3_summary_m2_to_m5.csv"),
              ["m", "new_sites", "coverage_pct", "edge_coverage_pct", "Dmax_min",
               "weighted_time_min", "W_min", "W_max", "W_range", "W_std", "W_cv", "L1_dev",
               "blockade_Tmax_min", "blockade_improvement_min", "n_platforms"], sum_rows)

    # 推荐方案：m=4（达到 3 分钟全覆盖的最小个数），beta=0.5
    m_star = mc["m_min"]
    best = solution_store[(m_star, 0.5)]
    detail = []
    for i in P0 + best["sites"]:
        nodes = sorted(j for j in A if best["assign"][j] == i)
        ds = [D[idx[j], idx[i]] for j in nodes]
        detail.append([f"A{i}" if i <= 20 else f"NEW-{i}", i, "new" if i > 20 else "existing",
                       len(nodes), round(sum(d["crime"][j] for j in nodes), 4),
                       round(max(ds), 4) if ds else 0,
                       round(float(np.mean(ds)), 4) if ds else 0,
                       " ".join(map(str, nodes))])
    write_csv(os.path.join(RESULTS, "q1_3_recommended_detail.csv"),
              ["platform", "node", "type", "n_nodes", "workload", "max_dist_km", "mean_dist_km", "nodes"],
              detail)

    out = {
        "m_min": mc["m_min"], "min_cover_sites": mc["sites"],
        "recommended_m": m_star, "recommended_sites": best["sites"],
        "recommended_beta": 0.5,
        "recommended_metrics": {k: v for k, v in best["metrics"].items() if k != "W"},
        "pcenter": {str(k): v for k, v in pcs.items()},
        "beta_list": beta_list,
    }
    with open(os.path.join(RESULTS, "q1_3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    with open(os.path.join(RESULTS, "q1_3_solutions.json"), "w", encoding="utf-8") as f:
        json.dump({f"m{m}_b{beta:.1f}": {
            "sites": v["sites"],
            "assign": {str(j): int(i) for j, i in v["assign"].items()},
            "metrics": {k: x for k, x in v["metrics"].items() if k != "W"},
        } for (m, beta), v in solution_store.items()}, f, ensure_ascii=False, indent=2, default=float)
    print(f"[q1.3] recommended m*={m_star}, sites={best['sites']}")
    print("[q1.3] saved CSVs and JSON to", RESULTS)


if __name__ == "__main__":
    main()
