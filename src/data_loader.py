# -*- coding: utf-8 -*-
"""
模块 0：数据预处理与基础校验。

读取附件 2，构建全市无向加权图 G_full 与 A 区子图 G_A，
计算并缓存 A 区 92x92 全源最短路径距离矩阵，执行一致性断言。

约定：
  坐标单位 mm，比例尺 1:100000，即 1 mm = 0.1 km；
  警车 60 km/h = 1 km/min，故 "距离(km)" 数值上等于 "到达时间(min)"。
"""
import json
import math
import os

import networkx as nx
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE, "cumcm2011B附件2_全市六区交通网路和平台设置的数据表.xls")
RESULTS = os.path.join(BASE, "results", "q1")

MM_TO_KM = 0.1  # 1 mm = 0.1 km = 100 m
T0 = 3.0        # 3 分钟阈值，等价于 3.0 km


def _edges_from_df(routes_df):
    """把路线表转换为 (u, v, weight_km) 列表，去除自环与重复边。"""
    seen = set()
    edges = []
    for _, row in routes_df.iterrows():
        u, v = int(row.iloc[0]), int(row.iloc[1])
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        edges.append((u, v))
    return edges


def load():
    """返回包含所有图结构与基础字典的 dict。"""
    nodes = pd.read_excel(
        DATA_FILE, sheet_name="全市交通路口节点数据", engine="xlrd", usecols=[0, 1, 2, 3, 4]
    )
    nodes.columns = ["id", "x", "y", "area", "crime"]
    nodes["id"] = nodes["id"].astype(int)
    nodes["crime"] = nodes["crime"].astype(float)
    coord = {int(r.id): (float(r.x), float(r.y)) for r in nodes.itertuples()}
    crime = {int(r.id): float(r.crime) for r in nodes.itertuples()}
    area_of = {int(r.id): r.area for r in nodes.itertuples()}

    routes = pd.read_excel(DATA_FILE, sheet_name="全市交通路口的路线", engine="xlrd", usecols=[0, 1])
    edge_pairs = _edges_from_df(routes)

    plat = pd.read_excel(DATA_FILE, sheet_name="全市交巡警平台", engine="xlrd", usecols=[0, 1])
    plat.columns = ["name", "node"]
    plat["node"] = plat["node"].astype(int)
    platforms_full = dict(zip(plat["name"], plat["node"]))

    ent = pd.read_excel(DATA_FILE, sheet_name="全市区出入口的位置", engine="xlrd", usecols=[0, 1, 2])
    ent.columns = ["idx", "city_gate", "a_gate"]
    gates_city = [int(v) for v in ent["city_gate"].dropna()]
    gates_A = [int(v) for v in ent["a_gate"].dropna()]

    # ---- 构建全市图与 A 区子图（边权 = 欧氏距离 * 0.1，单位 km） -----------
    G_full = nx.Graph()
    for nid, (x, y) in coord.items():
        G_full.add_node(nid, x=x, y=y, area=area_of[nid], crime=crime[nid])
    for u, v in edge_pairs:
        x1, y1 = coord[u]
        x2, y2 = coord[v]
        w = MM_TO_KM * math.hypot(x1 - x2, y1 - y2)
        G_full.add_edge(u, v, weight=w)

    A_nodes = sorted([n for n, a in area_of.items() if a == "A"])
    G_A = G_full.subgraph(A_nodes).copy()

    # ---- A 区全源最短路（Dijkstra，边权非负） ------------------------------
    D_A = np.full((92, 92), np.inf)
    node_list = A_nodes  # 必须是 1..92 连续
    idx = {n: i for i, n in enumerate(node_list)}
    for s in node_list:
        lengths = nx.single_source_dijkstra_path_length(G_A, s, weight="weight")
        for t, d in lengths.items():
            D_A[idx[s], idx[t]] = d

    # ---- 在全市图上验证 A 区节点间最短路一致 -------------------------------
    max_diff = 0.0
    for s in node_list:
        lengths = nx.single_source_dijkstra_path_length(G_full, s, weight="weight")
        for t in node_list:
            max_diff = max(max_diff, abs(lengths.get(t, np.inf) - D_A[idx[s], idx[t]]))

    return {
        "coord": coord,
        "crime": crime,
        "area_of": area_of,
        "edge_pairs": edge_pairs,
        "platforms_full": platforms_full,
        "gates_city": gates_city,
        "gates_A": gates_A,
        "G_full": G_full,
        "G_A": G_A,
        "A_nodes": node_list,
        "D_A": D_A,
        "idx": idx,
        "max_diff_full_vs_A": max_diff,
        "P0": list(range(1, 21)),
        "n_edges_A": G_A.number_of_edges(),
        "n_comp_A": nx.number_connected_components(G_A),
    }


def validate(d):
    """执行实验方案模块 0 的全部一致性断言。"""
    assert len(d["A_nodes"]) == 92, len(d["A_nodes"])
    assert d["A_nodes"] == list(range(1, 93)), d["A_nodes"][:5]
    assert d["n_edges_A"] == 140, d["n_edges_A"]
    assert d["n_comp_A"] == 1, d["n_comp_A"]
    assert len(d["P0"]) == 20
    assert len(d["gates_A"]) == 13, d["gates_A"]
    assert d["max_diff_full_vs_A"] < 1e-6, d["max_diff_full_vs_A"]
    assert np.all(np.diag(d["D_A"]) == 0)
    assert np.all(np.isfinite(d["D_A"]))
    return True


def save(d):
    os.makedirs(RESULTS, exist_ok=True)
    np.save(os.path.join(RESULTS, "dist_matrix_A.npy"), d["D_A"])
    summary = {
        "n_nodes_full": d["G_full"].number_of_nodes(),
        "n_edges_full": d["G_full"].number_of_edges(),
        "n_nodes_A": len(d["A_nodes"]),
        "n_edges_A": d["n_edges_A"],
        "n_components_A": d["n_comp_A"],
        "n_platforms_A": len(d["P0"]),
        "gates_A": d["gates_A"],
        "n_gates_A": len(d["gates_A"]),
        "max_diff_full_vs_A": d["max_diff_full_vs_A"],
        "total_crime_A": round(sum(d["crime"][n] for n in d["A_nodes"]), 6),
        "T0_km": T0,
        "mm_to_km": MM_TO_KM,
        "all_assertions_passed": True,
    }
    with open(os.path.join(RESULTS, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    data = load()
    validate(data)
    summary = save(data)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
