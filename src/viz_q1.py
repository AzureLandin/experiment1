# -*- coding: utf-8 -*-
"""
可视化模块：第一问各子问题图表。
运行：python src/viz_q1.py 1.1 | 1.2 | 1.3 | all
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import networkx as nx

import data_loader as dl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results", "q1")
FIGURES = os.path.join(BASE, "figures", "q1")

mpl.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC"]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["figure.dpi"] = 120
COLOR = plt.get_cmap("tab20")
os.makedirs(FIGURES, exist_ok=True)


def _load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def _draw_network(ax, d, assign, title):
    G, coord = d["G_A"], d["coord"]
    A, idx, D = d["A_nodes"], d["idx"], d["D_A"]
    pos = {n: coord[n] for n in A}
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cccccc", width=0.7, alpha=0.8)
    late = [j for j in A if D[idx[assign[j]], idx[j]] > 3.0 + 1e-9]
    colors = [COLOR.colors[(assign[j] - 1) % 20] for j in A]
    sizes = [55 if j not in late else 130 for j in A]
    edge_c = ["#333333" if j not in late else "#d62728" for j in A]
    nx.draw_networkx_nodes(G, pos, nodelist=A, node_color=colors, node_size=sizes,
                           edgecolors=edge_c, linewidths=[1.6 if j in late else 0.5 for j in A], ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=list(range(1, 21)), node_color=colors[:20],
                           node_size=110, node_shape="s", edgecolors="#111111", linewidths=1.0, ax=ax)
    if late:
        nx.draw_networkx_labels(G, pos, labels={j: str(j) for j in late},
                                font_size=7, font_color="#b30000", ax=ax)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_q1_1_partition():
    d = dl.load()
    sols = {k: {int(j): v for j, v in a.items()} for k, a in _load_json("q1_1_solutions.json").items()}
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    _draw_network(axes[0], d, sols["Baseline"], "Baseline（就近分配）")
    _draw_network(axes[1], d, sols["L1_balanced"], "L1 均衡（α=0.5，无飞地）")
    _draw_network(axes[2], d, sols["Range_balanced"], "极差均衡（α=0.5，无飞地）")
    fig.suptitle("A 区 20 个交巡警平台管辖范围划分（方块=平台，红圈=超 3 分钟节点）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(FIGURES, "fig1_1_network_partition.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def plot_q1_1_workload():
    summary = _load_json("q1_1_summary.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    keys = [("baseline", "Baseline"), ("L1_0.5", "L1 均衡 α=0.5"), ("Range_0.5", "极差均衡 α=0.5")]
    x = np.arange(1, 21)
    width = 0.26
    for k, (key, label) in enumerate(keys):
        W = [summary[key]["W"][str(i)] if str(i) in summary[key]["W"] else summary[key]["W"][i]
             for i in range(1, 21)]
        ax1.bar(x + (k - 1) * width, W, width, label=label, alpha=0.9)
    ax1.axhline(6.225, color="#d62728", ls="--", lw=1.5, label="理想均值 6.225")
    ax1.set_xlabel("平台编号 (A1–A20)")
    ax1.set_ylabel("日均工作量（发案率之和, 次/天）")
    ax1.set_title("20 个平台工作量对比")
    ax1.set_xticks(x); ax1.set_xticklabels([f"A{i}" for i in x], rotation=60, fontsize=7)
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.3)

    for mode, color, marker in [("L1", "#1f77b4", "o"), ("Range", "#ff7f0e", "s")]:
        xs, ys, labels = [], [], []
        for k in range(11):
            a = round(0.1 * k, 1)
            key = f"{mode}_{a:.1f}"
            if key not in summary:
                continue
            m = summary[key]
            xs.append(m["weighted_time"]); ys.append(m["L1_dev"]); labels.append(a)
        ax2.plot(xs, ys, "-", color=color, alpha=0.5)
        ax2.scatter(xs, ys, color=color, marker=marker, s=60, label=f"{mode} 口径")
        for xx, yy, a in zip(xs, ys, labels):
            ax2.annotate(f"{a:.1f}", (xx, yy), fontsize=7, color=color,
                         xytext=(3, 3), textcoords="offset points")
    ax2.set_xlabel("发案率加权平均出警时间（min）")
    ax2.set_ylabel("工作量总绝对偏差 L1")
    ax2.set_title("均衡–时效帕累托前沿（标注 α）")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig1_1_workload_comparison.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def plot_q1_2_routes():
    d = dl.load()
    summary = _load_json("q1_2_summary.json")
    asg = {int(k): v for k, v in summary["two_stage_assignment"].items()}
    G, coord = d["G_A"], d["coord"]
    A = d["A_nodes"]
    pos = {n: coord[n] for n in A}
    fig, ax = plt.subplots(figsize=(12, 8.5))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#d5d5d5", width=0.8)
    nx.draw_networkx_nodes(G, pos, nodelist=[n for n in A if n not in summary["retained_platforms"]],
                           node_size=25, node_color="#888888", edgecolors="none", ax=ax)
    cm = plt.get_cmap("tab20")
    for ii, (k, i) in enumerate(sorted(asg.items())):
        path = nx.shortest_path(G, i, k, weight="weight")
        px = [pos[n][0] for n in path]; py = [pos[n][1] for n in path]
        ax.plot(px, py, color=cm.colors[ii % 20], lw=2.4, alpha=0.95, zorder=2)
        if len(px) > 1:
            ax.annotate("", xy=(px[-1], py[-1]), xytext=(px[-2], py[-2]),
                        arrowprops=dict(arrowstyle="-|>", color=cm.colors[ii % 20], lw=2.0), zorder=3)
    dispatched = sorted(set(asg.values()))
    nx.draw_networkx_nodes(G, pos, nodelist=dispatched, node_size=140, node_shape="s",
                           node_color="#1f77b4", edgecolors="#0b3d91", linewidths=1.2,
                           ax=ax, label="出动平台 (13)")
    nx.draw_networkx_nodes(G, pos, nodelist=summary["retained_platforms"], node_size=120,
                           node_shape="s", node_color="#f0f0f0", edgecolors="#555555",
                           linewidths=1.2, ax=ax, label="留守平台 (7)")
    nx.draw_networkx_nodes(G, pos, nodelist=sorted(asg), node_size=180, node_shape="*",
                           node_color="#d62728", edgecolors="#8b0000", linewidths=1.0,
                           ax=ax, label="出入口 (13)")
    nx.draw_networkx_labels(G, pos, labels={k: str(k) for k in asg},
                            font_size=8, font_color="#8b0000", ax=ax)
    ax.set_title(f"A 区 13 路口全封锁调度（两阶段最优 Tmax={summary['Tmax_star']:.3f} min，"
                 f"总耗时={summary['two_stage_total']:.2f} min）", fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig1_2_blockade_routes.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def plot_q1_3_marginal():
    import csv
    path = os.path.join(RESULTS, "q1_3_summary_m2_to_m5.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    ms = [int(r["m"]) for r in rows]
    panels = [
        ("coverage_pct", "3 分钟节点覆盖率 (%)", []),
        ("edge_coverage_pct", "3 分钟路段里程覆盖率 (%)", []),
        ("Dmax_min", "最大出警时间 Dmax (min)", []),
        ("weighted_time_min", "发案率加权平均出警时间 (min)", []),
        ("W_std", "平台工作量标准差 σW", []),
        ("blockade_Tmax_min", "13 路口全封锁时间 (min)", []),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (key, title, _) in zip(axes.flat, panels):
        vals = [float(r[key]) for r in rows]
        ax.plot(ms, vals, "o-", color="#1f77b4", lw=2, ms=7)
        for m, v in zip(ms, vals):
            ax.annotate(f"{v:.2f}", (m, v), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.set_xticks(ms); ax.set_xlabel("新增平台个数 m")
        ax.set_title(title, fontsize=11); ax.grid(alpha=0.3)
    fig.suptitle("新增平台个数 m=0,2,3,4,5 的边际收益（m=4 起实现 3 分钟全覆盖）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(FIGURES, "fig1_3_marginal_benefit.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def plot_q1_3_new_platforms():
    d = dl.load()
    sol = _load_json("q1_3_summary.json")
    sites = sol["recommended_sites"]
    assign = _load_json("q1_3_solutions.json")["m4_b0.5"]["assign"]
    assign = {int(j): i for j, i in assign.items()}
    G, coord, A = d["G_A"], d["coord"], d["A_nodes"]
    pos = {n: coord[n] for n in A}
    fig, ax = plt.subplots(figsize=(12, 8.5))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#d5d5d5", width=0.8)
    colors = [COLOR.colors[(assign[j] - 1) % 20] for j in A]
    late = [j for j in A if d["D_A"][d["idx"][assign[j]], d["idx"][j]] > 3.0 + 1e-9]
    nx.draw_networkx_nodes(G, pos, nodelist=A, node_color=colors,
                           node_size=[130 if j in late else 45 for j in A],
                           edgecolors=["#d62728" if j in late else "#999999" for j in A],
                           linewidths=[1.8 if j in late else 0.3 for j in A], ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=list(range(1, 21)), node_shape="s",
                           node_color="#f5f5f5", edgecolors="#555555", node_size=120,
                           linewidths=1.0, ax=ax, label="原有平台 (20)")
    nx.draw_networkx_nodes(G, pos, nodelist=sites, node_shape="D",
                           node_color="#d62728", edgecolors="#7f0000", node_size=200,
                           linewidths=1.2, ax=ax, label=f"新增平台 (m={len(sites)}): {sites}")
    nx.draw_networkx_labels(G, pos, labels={j: str(j) for j in sites},
                            font_size=9, font_color="white", font_weight="bold", ax=ax)
    ax.set_title(f"推荐方案 m*={sol['recommended_m']}：新增平台 {sites}（红菱形）与管辖区划分", fontsize=13)
    ax.legend(loc="upper left", fontsize=9); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig1_3_new_platforms_map.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("1.1", "all"):
        plot_q1_1_partition(); plot_q1_1_workload()
    if what in ("1.2", "all"):
        plot_q1_2_routes()
    if what in ("1.3", "all"):
        plot_q1_3_marginal(); plot_q1_3_new_platforms()
