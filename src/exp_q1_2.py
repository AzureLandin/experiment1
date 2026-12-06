# -*- coding: utf-8 -*-
"""
模块 2：子问题 1.2（20 平台封锁 13 出入口调度）

实验内容：
  * Baseline A：瓶颈指派 Min-Max（min Tmax）；
  * Baseline B：最小总耗时 Min-Sum（linear_sum_assignment 交叉验证）；
  * 核心拓展：字典序两阶段（先锁定 Tmax*，再最小化总耗时）+ 5%/10% 松弛拐点；
  * 拓展分析：留守高负荷平台方案、单平台失效鲁棒性。

运行：python src/exp_q1_2.py
"""
import csv
import json
import os

import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from scipy.optimize import linear_sum_assignment

import data_loader as dl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results", "q1")
EPS = 1e-6


def cost_matrix(d):
    D, idx, P0, K = d["D_A"], d["idx"], d["P0"], d["gates_A"]
    return np.array([[D[idx[i], idx[k]] for k in K] for i in P0])


def solve_dispatch(d, mode="minmax", max_time=None, excluded=(), extra_obj=None, keep_T=False,
                   platforms=None):
    """
    mode: 'minmax' | 'minsum'
    max_time: 若给定，则强制 d_ik*y_ik <= max_time
    excluded: 被排除（失效）的平台编号
    extra_obj: 可选 {i: 系数}，附加到 y_i* 的目标系数（用于留守偏好）
    """
    P0, K = (platforms if platforms is not None else d["P0"]), d["gates_A"]
    D, idx = d["D_A"], d["idx"]
    C = np.array([[D[idx[i], idx[k]] for k in K] for i in P0])
    ny = len(P0) * len(K)
    yidx = {(i, k): a * len(K) + b for a, i in enumerate(P0) for b, k in enumerate(K)}
    has_T = mode == "minmax" or keep_T
    tvar = ny if has_T else None
    n = ny + (1 if has_T else 0)

    lb = np.zeros(n); ub = np.full(n, np.inf)
    ub[:ny] = 1.0
    for i in excluded:
        for k in K:
            ub[yidx[(i, k)]] = 0.0
    if max_time is not None:
        for i in P0:
            for k in K:
                if C[P0.index(i), K.index(k)] > max_time + EPS:
                    ub[yidx[(i, k)]] = 0.0
    if has_T:
        lb[tvar], ub[tvar] = 0, np.inf

    rows, cols, vals, clb, cub = [], [], [], [], []
    def add(co, l, u):
        r = len(clb)
        for k, v in co.items():
            if abs(v) > 1e-15:
                rows.append(r); cols.append(k); vals.append(v)
        clb.append(l); cub.append(u)

    for k in K:
        add({yidx[(i, k)]: 1 for i in P0}, 1, 1)
    for i in P0:
        add({yidx[(i, k)]: 1 for k in K}, 0, 1)
    if has_T:
        for i in P0:
            for k in K:
                add({yidx[(i, k)]: C[P0.index(i), K.index(k)], tvar: -1}, -np.inf, 0)

    Am = coo_matrix((vals, (rows, cols)), shape=(len(clb), n)).tocsr()
    c = np.zeros(n)
    if mode == "minmax":
        c[tvar] = 1.0
        c[:ny] = 1e-7  # 打破并列，避免无谓绕路
    else:
        for i in P0:
            for k in K:
                c[yidx[(i, k)]] = C[P0.index(i), K.index(k)]
    if extra_obj:
        for i, coef in extra_obj.items():
            for k in K:
                c[yidx[(i, k)]] += coef

    res = milp(c=c, integrality=np.concatenate([np.ones(ny), [0] if has_T else []]),
               bounds=Bounds(lb, ub),
               constraints=LinearConstraint(Am, np.array(clb), np.array(cub)),
               options={"time_limit": 60, "mip_rel_gap": 1e-7})
    if res.x is None:
        return None, {"optimal": False, "status": res.message, "gap": 0.0}
    assignment = {}
    for k in K:
        i = max(P0, key=lambda i: res.x[yidx[(i, k)]])
        assignment[k] = i
    times = [C[P0.index(assignment[k]), K.index(k)] for k in K]
    return {
        "assignment": assignment,
        "Tmax": max(times),
        "total": sum(times),
        "times": dict(zip(K, times)),
    }, {
        "optimal": bool(res.status == 0), "status": res.message,
        "gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
    }


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    d = dl.load(); dl.validate(d)
    P0, K, D, idx, G = d["P0"], d["gates_A"], d["D_A"], d["idx"], d["G_A"]
    C = cost_matrix(d)

    # ---- Baseline A: Min-Max ----
    mm, st_mm = solve_dispatch(d, "minmax")
    Tstar = mm["Tmax"]
    print(f"[Min-Max] Tmax*={Tstar:.4f} min, total={mm['total']:.4f}, status={st_mm['status']}, gap={st_mm['gap']:.1e}")

    # ---- Baseline B: Min-Sum (MILP) + 线性求和指派交叉验证 ----
    ms, st_ms = solve_dispatch(d, "minsum")
    big = np.zeros((len(P0), len(K) + 7))
    big[:, :len(K)] = C
    r, c = linear_sum_assignment(big)
    ls_tot = sum(big[i, k] for i, k in zip(r, c) if k < len(K))
    ls_T = max((big[i, k] for i, k in zip(r, c) if k < len(K)), default=0)
    print(f"[Min-Sum] total={ms['total']:.4f} (LSA={ls_tot:.4f}), Tmax={ms['Tmax']:.4f}, gap={st_ms['gap']:.1e}")

    # ---- 核心拓展：两阶段 + 松弛 ----
    two, st_two = solve_dispatch(d, "minsum", max_time=Tstar)
    print(f"[Two-stage] Tmax={two['Tmax']:.4f}, total={two['total']:.4f}, gap={st_two['gap']:.1e}")
    relax = {}
    for pct in (0.05, 0.10):
        rr, st_r = solve_dispatch(d, "minsum", max_time=Tstar * (1 + pct))
        relax[pct] = rr
        print(f"[Relax +{int(pct*100)}%] limit={Tstar*(1+pct):.4f}, Tmax={rr['Tmax']:.4f}, total={rr['total']:.4f}")

    # 对照表
    rows = []
    for name, sol, st in [("Min-Max", mm, st_mm), ("Min-Sum", ms, st_ms), ("Two-stage", two, st_two)]:
        rows.append([name, round(sol["Tmax"], 4), round(sol["total"], 4),
                     round(sol["Tmax"] - Tstar, 4), int(st["optimal"]), st["gap"]])
    for pct, sol in relax.items():
        rows.append([f"Relax +{int(pct*100)}%", round(sol["Tmax"], 4), round(sol["total"], 4),
                     round(sol["Tmax"] - Tstar, 4), "", ""])
    write_csv(os.path.join(RESULTS, "q1_2_dispatch_comparison.csv"),
              ["scheme", "Tmax_min", "total_time_min", "Tmax_increase", "optimal", "mip_gap"], rows)

    # ---- 推荐方案（两阶段）调度明细 + 最短路径 ----
    route_rows = []
    for k in K:
        i = two["assignment"][k]
        path = nx.shortest_path(G, i, k, weight="weight")
        length = sum(G[u][v]["weight"] for u, v in zip(path[:-1], path[1:]))
        route_rows.append([f"A{i}", i, k, round(C[P0.index(i), K.index(k)], 4),
                           round(length, 4), "->".join(map(str, path)), len(path) - 1])
    write_csv(os.path.join(RESULTS, "q1_2_recommended_routes.csv"),
              ["platform", "platform_node", "gate_node", "time_min", "path_length_km",
               "shortest_path_nodes", "n_edges"], route_rows)

    # ---- 留守警力分析：以 1.1 Baseline 工作量为依据 ----
    with open(os.path.join(RESULTS, "q1_1_solutions.json"), encoding="utf-8") as f:
        base_assign = {int(j): i for j, i in json.load(f)["Baseline"].items()}
    W = {i: sum(d["crime"][j] for j in d["A_nodes"] if base_assign[j] == i) for i in P0}
    dispatched = set(two["assignment"].values())
    retained = [i for i in P0 if i not in dispatched]
    stay_obj = {i: W[i] for i in dispatched}   # 最小化出动平台的常态负荷 = 优先留守高负荷平台
    stay, st_stay = solve_dispatch(d, "minsum", max_time=Tstar, extra_obj=stay_obj)
    stay_dispatched = set(stay["assignment"].values())
    stay_retained = [i for i in P0 if i not in stay_dispatched]

    # ---- 单平台失效鲁棒性 ----
    robust_rows = []
    for i in dispatched:
        alt, st_a = solve_dispatch(d, "minmax", excluded=(i,))
        if alt is None:
            robust_rows.append([f"A{i}", i, "", "", "infeasible"])
        else:
            robust_rows.append([f"A{i}", i, round(alt["Tmax"], 4),
                                round(alt["Tmax"] - Tstar, 4), "optimal" if st_a["optimal"] else "other"])
    write_csv(os.path.join(RESULTS, "q1_2_robustness.csv"),
              ["failed_platform", "node", "new_Tmax_min", "increase_min", "status"], robust_rows)

    summary = {
        "Tmax_star": Tstar,
        "minmax_total": mm["total"],
        "minsum_total": ms["total"], "minsum_Tmax": ms["Tmax"],
        "linear_sum_assignment_total": float(ls_tot),
        "two_stage_total": two["total"], "two_stage_Tmax": two["Tmax"],
        "two_stage_assignment": {str(k): v for k, v in two["assignment"].items()},
        "two_stage_times": {str(k): round(v, 4) for k, v in two["times"].items()},
        "relax_total": {str(p): v["total"] for p, v in relax.items()},
        "relax_Tmax": {str(p): v["Tmax"] for p, v in relax.items()},
        "retained_platforms": retained,
        "retained_crime_share": sum(W[i] for i in retained) / sum(W.values()),
        "stay_preferred_retained": stay_retained,
        "stay_preferred_crime_share": sum(W[i] for i in stay_retained) / sum(W.values()),
        "W": {str(i): W[i] for i in P0},
        "optimal": {"minmax": st_mm["optimal"], "minsum": st_ms["optimal"], "two_stage": st_two["optimal"]},
    }
    with open(os.path.join(RESULTS, "q1_2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Stay] original retained share={summary['retained_crime_share']:.3f}, "
          f"preferred={summary['stay_preferred_crime_share']:.3f}")
    print("[q1.2] saved CSVs and JSON to", RESULTS)


if __name__ == "__main__":
    main()
