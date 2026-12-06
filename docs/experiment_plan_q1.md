# 第一问实验方案（交付实验 Agent 执行）

> **目标读者**：实验 Agent  
> **任务范围**：仅执行 2011 CUMCM B 题第一问（子问题 1.1、1.2、1.3）的 Baseline 实验、核心拓展实验、敏感性检验与结果可视化。  
> **协作原则**：本方案只列正式需要的实验与标准交付物；实验过程中若需探索性调试，请放于临时目录，不要覆盖主交付结果。

---

## 0. 环境与目录规范

- **Python 环境**：`/opt/homebrew/Caskroom/miniforge/base/envs/mathmodeling/bin/python`
- **可用包**：`pandas`, `numpy`, `scipy`, `networkx`, `matplotlib`, `pulp`, `xlrd`
- **绘图环境变量**：运行脚本前设置 `MPLCONFIGDIR=/tmp/mpl_cache`；若图中含中文，请配置 macOS 中文字体（如 `PingFang SC` / `Heiti TC` / `Arial Unicode MS`），确保无乱码方块。
- **建议目录结构**（位于 `/Users/azure/Documents/Experiments/q4/` 下）：
  - `src/`：正式可复现代码（模块化拆分：`data_loader.py`, `exp_q1_1.py`, `exp_q1_2.py`, `exp_q1_3.py`, `viz_q1.py`）
  - `results/q1/`：结构化数值结果（`.csv` / `.json`）
  - `figures/q1/`：高分辨率清晰图表（`.png`，300 dpi）

---

## 1. 模块 0：数据预处理与基础校验（必做前置）

### 任务要求
1. 读取 `cumcm2011B附件2_全市六区交通网路和平台设置的数据表.xls`，构建全市无向加权图 $G_{\text{full}}$ 与 A 区子图 $G_A$。
2. 边权定义：$d(u,v) = 0.1 \times \sqrt{(x_u - x_v)^2 + (y_u - y_v)^2}$（单位：$\text{km}$，数值上等于到达时间 $\text{min}$）。
3. 计算并缓存 A 区 $92 \times 92$ 全源最短路径距离矩阵 $D_A$（及最短路径前驱表，供连通性/可视化使用）。
4. **一致性断言（Assertion）**：
   - $|V_A| = 92$（ID 1~92），$|E_A| = 140$，连通分量数 $= 1$；
   - $|P_0| = 20$（ID 1~20），$|K| = 13$；
   - $D_A$ 与在 $G_{\text{full}}$ 上计算的 A 区节点间最短路径最大误差 $< 10^{-6}$。

### 交付物
- `results/q1/dist_matrix_A.npy`（或 `.csv`）及 `results/q1/data_summary.json`

---

## 2. 模块 1：子问题 1.1（A 区现有 20 个平台管辖范围分配）

### 实验 1.1-Baseline：最短路径就近分配
- **方法**：对每个节点 $j \in \{1..92\}$，分配给 $d_{ij}$ 最小的平台 $i \in \{1..20\}$（若距离并列，按平台当前工作量更小者打破平局并记录是否存在并列）。
- **需统计指标**：
  - 3 分钟内覆盖节点数与占比（预期 86/92 = 93.48%）、超时节点清单及各自最短到达时间；
  - 路网里程 3 分钟覆盖率（计算 140 条边中每条边的瓶颈到达时间 $t_{\text{edge}}(u,v) = \frac{d_{p,u} + d_{q,v} + w_{uv}}{2}$，统计满足 $\le 3.0\text{ min}$ 的路段长度占比与超标路段清单）；
  - 最大到达时间 $D_{\max}$、算术平均到达时间、发案率加权平均到达时间 $\bar{T}_w$；
  - 各平台工作量 $W_i = \sum_{j} r_j x_{ij}$ 的最大值、最小值、极差 $R_W$、标准差 $\sigma_W$、变异系数 $CV_W$ 及管辖节点数分布；
  - 检查每个平台辖区在 $G_A$ 中是否为连通子图。

### 实验 1.1-Ext1（核心拓展，已拍板）：3 分钟硬约束 + 无飞地连通硬约束的双口径均衡 MILP
- **硬约束构建**：
  - 86 个存在 3 分钟内可达平台的节点，限制只能分配给满足 $d_{ij} \le 3.0$ 的平台（$x_{ii}=1, \forall i \in P_0$）；
  - 6 个超 3 分钟节点，固定分配给其最近平台；
  - **无飞地连通硬约束（单商品流 SCF）**：对每个平台 $i$ 在其候选节点诱导子图上引入双向非负流变量 $f^i_{uv}, f^i_{vu} \ge 0$，施加流守恒 $\sum_u f^i_{uj} - \sum_v f^i_{jv} = x_{ij}$ 与容量约束 $\sum_u f^i_{uj} \le (|V(i)|-1)x_{ij}$（$\forall j \in V(i)\setminus\{i\}$）。
- **双口径对比求解**（使用 `scipy.optimize.milp` 或 `pulp`，保证精确求解）：
  1. **方案 A（$L_1$ 总绝对偏差 + 响应时间）**：
     $$\min \ \alpha \cdot \frac{\sum_{i=1}^{20} |W_i - 6.225|}{124.5} + (1 - \alpha) \cdot \frac{\sum_{i,j} r_j d_{ij} x_{ij}}{124.5 \times 3.0}$$
     取 $\alpha \in \{0, 0.1, 0.2, \dots, 0.9, 1.0\}$ 扫描 11 组解；
  2. **方案 B（极差 Range + 响应时间）**：
     $$\min \ \alpha \cdot \frac{W_{\max} - W_{\min}}{124.5 / 20} + (1 - \alpha) \cdot \frac{\sum_{i,j} r_j d_{ij} x_{ij}}{124.5 \times 3.0}$$
     （注：为了防止纯极差优化中非极值平台工作量随意波动，当 $\alpha=1.0$ 时请用极小次级惩罚 $10^{-4}\sum_{i,j} r_j d_{ij} x_{ij}$ 打破平局）；同样扫描 $\alpha \in \{0, 0.1, \dots, 1.0\}$；
  3. **连通性与路段覆盖验收断言**：对所有求得的方案，逐一用 `nx.is_connected(G_A.subgraph(assigned_nodes[i]))` 断言 20 个平台辖区 **100% 连通（0 飞地）**，并同步计算各自的**路段里程 3 分钟覆盖率**。

### 交付物
- `results/q1/q1_1_baseline_assignment.csv`（Baseline 每平台辖区节点、发案率、最大/平均距离）
- `results/q1/q1_1_ext_pareto_L1.csv`（方案 A：$L_1$ 口径不同 $\alpha$ 下的全指标对比表）
- `results/q1/q1_1_ext_pareto_Range.csv`（方案 B：极差口径不同 $\alpha$ 下的全指标对比表）
- `results/q1/q1_1_recommended_comparison.csv`（Baseline vs 方案 A 折中解 vs 方案 B 折中解的 20 平台明细对比）
- `figures/q1/fig1_1_network_partition.png`（A 区路网管辖范围对比图：Baseline vs $L_1$ 均衡 vs 极差均衡，高亮超时节点）
- `figures/q1/fig1_1_workload_comparison.png`（20 个平台工作量柱状对比图 + 双口径帕累托前沿曲线）

---

## 3. 模块 2：子问题 1.2（20 平台封锁 13 出入口调度方案）

### 实验 1.2-Baseline：瓶颈指派（Min-Max）与最小总耗时（Min-Sum）对照
- **模型 A（Min-Max BAP）**：求解 $\min T_{\max}$，输出最优全封锁完成时间 $T_{\max}^*$ 及一种指派方案。
- **模型 B（Min-Sum Assignment）**：求解 $\min \sum_{i,k} d_{ik} y_{ik}$（可用 `scipy.optimize.linear_sum_assignment` 验证），记录其最大到达时间与总到达时间。

### 实验 1.2-Ext1（核心拓展）：字典序两阶段优化（Min-Max 优先 + Min-Sum 次之）
- **步骤**：
  1. 固定约束 $d_{ik} y_{ik} \le T_{\max}^* + 10^{-6}$（即仅允许 $d_{ik} \le T_{\max}^*$ 的匹配边）；
  2. 求解 $\min \sum_{i \in P_0}\sum_{k \in K} d_{ik} y_{ik}$；
  3. 进一步检查：若允许 $T_{\max}$ 放宽 5% 或 10%，总调度时间是否显著下降？（检验是否存在明显的“帕累托拐点”）
  4. 记录每辆警车的**具体最短行驶路径节点序列**（不仅给起终点，还给出路线，便于论文制表与可视化）。

### 实验 1.2-Ext2（拓展分析）：留守警力与鲁棒性检验
- **留守警力分析**：检查未派出的 7 个平台位置分布及其对 A 区常态发案率的覆盖情况；在同等 $T_{\max}^*$ 下测试“优先留守高负荷核心平台”方案。
- **单平台失效鲁棒性**：逐一假设被选中的 13 个平台中某 1 个临时不可用，重算全局最优 $T_{\max}^*$，找出最关键的“瓶颈平台”。

### 交付物
- `results/q1/q1_2_dispatch_comparison.csv`（Min-Max、Min-Sum、两阶段最优三方案指标对比）
- `results/q1/q1_2_recommended_routes.csv`（推荐方案的 13 条调度明细：平台编号、目标出入口、时间、距离、最短路径节点序列）
- `results/q1/q1_2_robustness.csv`（单平台失效测试结果）
- `figures/q1/fig1_2_blockade_routes.png`（A 区路网上的 13 条封锁调度路径可视化图，标注出入口、出动平台与留守平台）

---

## 4. 模块 3：子问题 1.3（A 区新增 2~5 个平台个数与选址优化）—【v2 修订版：仅需重跑本模块】

> **修订说明**：模块 0、模块 1（1.1）与模块 2（1.2）结果已验收通过，**无需重跑**。本轮仅针对模块 3（1.3）修正以下 2 处建模口径，并同步更新 1.3 相关结果表、图件及 `results/q1/report_q1.md` 第 3–4 节。

### 实验 1.3-Baseline：最小覆盖数测试 + p-中心选址（已完成，保留作对照）
- 已验证最小 3 分钟全覆盖平台数 $m_{\min} = 4$；p-中心理论极小最大时间：$m=2\to 3.682$、$m=3\to 3.601$、$m=4\to 2.708$、$m=5\to 2.385\text{ min}$。

### 实验 1.3-Ext1（v2 修正核心拓展）：选址-分配联合多目标 MILP（3 分钟不退化 + 无飞地 SCF 硬约束）
- **决策变量**：$z_i \in \{0,1\}$（$i \in V_A$，固定 $z_1=\dots=z_{20}=1$，$\sum_{i=21}^{92} z_i = m$），$x_{ij} \in \{0,1\}$（$x_{ij} \le z_i$，且 $x_{ii} = z_i$）。
- **修正 1：分配半径与不退化硬约束（严禁锁死在 p-中心极值！）**
  - **当 $m \ge 4$（$m=4, 5$）**：全部 92 个节点统一施加题目 3 分钟硬约束 $d_{ij} \le 3.0\text{ min}$（即仅对 $d_{ij} \le 3.0$ 的 $(i,j)$ 建立 $x_{ij}$ 变量），**不再**压缩到 $2.708 / 2.385\text{ min}$，从而释放充分的工作量均衡调剂空间；
  - **当 $m < 4$（$m=2, 3$）**：沿用 1.1 不退化原则——
    - 对原 86 个 3 分钟内可达的节点，强制只允许分配给 $d_{ij} \le 3.0\text{ min}$ 的平台（**彻底消除 `m=2` 覆盖率倒退**）；
    - 仅对原 6 个超时节点 `{28, 29, 38, 39, 61, 92}`，允许分配给 $d_{ij} \le D_{\max}^{(p\text{-center})}(m)$（如 $m=2$ 为 $3.6822$，$m=3$ 为 $3.6013$）的平台（同时注意保持平台 15→28→29 的连通路径可行）。
- **修正 2：空间连通性硬约束（无飞地 SCF，与 1.1 完全统一）**
  - 对每个平台 $i \in V_A$，在其合法候选节点集 $V(i) = \{j \in V_A \mid (i,j) \text{ 合法}\}$ 诱导子图上引入双向非负连续流变量 $f^i_{uv}, f^i_{vu} \ge 0$，施加：
    $$\sum_{u \in N_i(j)} f^i_{uj} - \sum_{v \in N_i(j)} f^i_{jv} = x_{ij},\qquad \sum_{u \in N_i(j)} f^i_{uj} \le (|V(i)| - 1)\, x_{ij},\quad \forall j \in V(i)\setminus\{i\}$$
  - **验收断言**：对求得的全部 $m=2,3,4,5$ 方案，用 `nx.is_connected` 断言已建的 $20+m$ 个平台辖区 **100% 连通（0 飞地）**。
- **目标函数**（对 $m \in \{2,3,4,5\}$ 与 $\beta \in \{0.7, 0.5, 0.3\}$ 求解，共 12 组）：
  - 与之前一致，引入 $u_i \ge 0$ 线性化 $|W_i - \bar{W}_{20+m} z_i|$（$\bar{W}_{20+m} = 124.5/(20+m)$），最小化：
    $$\beta \cdot \frac{\sum_{i \in V_A} u_i}{L_{1,\text{base}}} + (1-\beta) \cdot \frac{\sum_{i,j} r_j d_{ij} x_{ij} / 124.5}{T_{w,\text{base}}}$$
  - **求解器建议**：使用 `scipy.optimize.milp`（HiGHS），单次 `time_limit = 180` 秒，记录实际求解时间与 `mip_gap`。

### 实验 1.3-Ext2：数量决策（$m=0,2,3,4,5$ 综合对比与附加收益评估）
- 重新汇总 $m = 0, 2, 3, 4, 5$（$\beta=0.5$ 为主）的完整对比矩阵：
  - 推荐新增节点标号、连通辖区数（断言 $(20+m)/(20+m)$）
  - 3 分钟节点覆盖率、3 分钟路段里程覆盖率、实际最大响应时间 $D_{\max}$
  - 发案率加权平均响应时间 $\bar{T}_w$
  - 平台工作量均值、最大值、最小值、极差 $R_W$、标准差 $\sigma_W$、变异系数 $CV_W$、$L_1$ 偏差
  - **附加收益检验**：将新增的 $m$ 个平台加入后（共 $20+m$ 个平台），重跑子问题 1.2 的两阶段全封锁模型，观察全封锁时间 $T_{\max}^*$ 的改善幅度。

### 交付物（覆盖更新 1.3 相关文件与报告）
- `results/q1/q1_3_summary_m2_to_m5.csv`（v2 修正版综合对比表）
- `results/q1/q1_3_sensitivity_weights.csv`（v2 修正版权重灵敏度表，含 `n_connected_regions`、`mip_gap`、`runtime_s`）
- `results/q1/q1_3_recommended_detail.csv`（v2 推荐 $m^*$ 下的各平台管辖明细与工作量）
- `figures/q1/fig1_3_marginal_benefit.png`（v2 边际收益拐点图）
- `figures/q1/fig1_3_new_platforms_map.png`（v2 新老平台分布与无飞地管辖区划分图）
- `results/q1/report_q1.md`（同步更新第 3、4 节的 1.3 结论）

---

## 5. 验收与回报清单（实验 Agent 完成后回传）

实验 Agent 完成后，请返回一份简明结果摘要，包含：
1. 所有数据断言是否全部通过；
2. 1.1、1.2、1.3 的核心数值对比表（Baseline vs 拓展模型）及求解状态（是否全局最优 / MIP Gap）；
3. 发现的任何异常或关键洞察（例如：最小 3 分钟全覆盖所需平台数 $m_{\min}$ 具体是多少？$m=2,3,4,5$ 的边际收益拐点落在哪？）；
4. 所有生成的 CSV/JSON 与图表文件路径列表。
