"""选址算例 — 最大覆盖选址 MIP（p-median 变体，示意数据）

定位：OptiMind（智策）AI × 运筹决策 Agent 的第一个可演示算例。
模型：混合整数规划（MIP）
  决策变量：
    x[i,k] ∈ {0,1}  在候选点 i 建设规模 k 的服务站
    y[i,j] ∈ {0,1}  需求点 j 由站点 i 服务（仅距离 ≤ 服务半径时可建）
  目标：最大化 Σ elderly_j × satisfaction_ij × y_ij（考虑满意度的加权覆盖）
  约束：
    (1) 每个候选点至多建一个规模的站
    (2) 分配变量必须依附于已建站点
    (3) 站点服务量不超过规模容量
    (4) 每个需求点至多被一个站点服务
    (5) 总建设成本 ≤ 预算
  满意度：sat_ij = clip(1 - 0.4 × d_ij / radius, 0.6, 1.0)（对应赛题附件 5 的 0.6~1 区间）

数据说明：本算例使用**合成（示意）数据**，用于验证端到端求解与报告流程；
真实落地时替换为业务方提供的附件数据（人口、转移概率、距离矩阵、成本等）。

运行：python highs_site_selection.py
输出：docs/demo/results/site_selection_results.json
      docs/demo/results/site_selection_log.txt
      docs/demo/figures/site_map.png
      docs/demo/figures/budget_sensitivity.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "docs" / "demo"
RESULT_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"

# ── 示意数据（合成） ────────────────────────────────────────

RADIUS_KM = 0.75  # 服务半径（km）：对应赛题"有效服务半径 ≤ 1000m"收紧为 0.75km，使覆盖存在真实取舍
DEMAND_RATE = 0.80  # 每位老人日均服务需求次数（示意：约 24 次/月，对应助餐+照料+护理等多项目）

COMMUNITIES = [
    {"id": "C01", "name": "锦华苑", "x": 0.00, "y": 0.00, "elderly": 620},
    {"id": "C02", "name": "长青里", "x": 0.55, "y": 0.00, "elderly": 480},
    {"id": "C03", "name": "和安街", "x": 1.10, "y": 0.00, "elderly": 750},
    {"id": "C04", "name": "望江路", "x": 0.00, "y": 0.55, "elderly": 390},
    {"id": "C05", "name": "悦享园", "x": 0.55, "y": 0.55, "elderly": 520},
    {"id": "C06", "name": "康宁里", "x": 1.10, "y": 0.55, "elderly": 860},
    {"id": "C07", "name": "丹桂苑", "x": 0.00, "y": 1.10, "elderly": 310},
    {"id": "C08", "name": "麓山居", "x": 0.55, "y": 1.10, "elderly": 640},
    {"id": "C09", "name": "云水间", "x": 1.10, "y": 1.10, "elderly": 480},
    {"id": "C10", "name": "北苑新村", "x": 1.65, "y": 0.55, "elderly": 350},
]

SIZES = {
    "small": {"capacity": 1000, "cost": 300_000},
    "medium": {"capacity": 2000, "cost": 500_000},
    "large": {"capacity": 3000, "cost": 800_000},
}

BASE_BUDGET = 1_200_000
SENSITIVITY_BUDGETS = [960_000, 1_200_000, 1_440_000]  # -20% / 基准 / +20%


def distance_km(a: dict, b: dict) -> float:
    return float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))


def satisfaction(d_km: float) -> float:
    """距离满意度：0 km → 1.0，服务半径处 → 0.6"""
    return float(np.clip(1.0 - 0.4 * d_km / RADIUS_KM, 0.6, 1.0))


def solve_site_selection(budget: float) -> dict:
    """构建并求解选址 MIP，返回方案与指标"""
    sites = COMMUNITIES
    demands = [c["elderly"] * DEMAND_RATE for c in COMMUNITIES]

    # 变量索引
    x_index: dict[tuple[int, str], int] = {}
    y_index: dict[tuple[int, int], int] = {}
    var_names: list[str] = []

    for i, _site in enumerate(sites):
        for size in SIZES:
            x_index[(i, size)] = len(var_names)
            var_names.append(f"x[{i},{size}]")

    pairs: list[tuple[int, int, float]] = []
    for i, site in enumerate(sites):
        for j, community in enumerate(COMMUNITIES):
            d = distance_km(site, community)
            if d <= RADIUS_KM + 1e-9:
                y_index[(i, j)] = len(var_names)
                var_names.append(f"y[{i},{j}]")
                pairs.append((i, j, d))

    n = len(var_names)
    c = np.zeros(n)
    for i, j, d in pairs:
        elderly = COMMUNITIES[j]["elderly"]
        c[y_index[(i, j)]] = -elderly * satisfaction(d)  # 最大化 → 取负

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add_row(coeffs: dict[int, float], lb: float, ub: float) -> None:
        row = np.zeros(n)
        for idx, val in coeffs.items():
            row[idx] = val
        rows.append(row)
        lbs.append(lb)
        ubs.append(ub)

    # (1) 每个候选点至多一个规模
    for i in range(len(sites)):
        add_row({x_index[(i, s)]: 1.0 for s in SIZES}, -np.inf, 1.0)

    # (2) 分配依附于已建站点；(3) 容量约束
    for i in range(len(sites)):
        # 容量：Σ_j demand_j · y_ij - Σ_k cap_k · x_ik ≤ 0
        cap_coeffs: dict[int, float] = {
            y_index[(i, j)]: demands[j] for (ii, j, _d) in pairs if ii == i
        }
        for size, cfg in SIZES.items():
            cap_coeffs[x_index[(i, size)]] = -cfg["capacity"]
        add_row(cap_coeffs, -np.inf, 0.0)

    # (2b) 分配变量 ≤ Σ_k x_ik
    for (i, j, _d) in pairs:
        coeffs = {y_index[(i, j)]: 1.0}
        for size in SIZES:
            coeffs[x_index[(i, size)]] = -1.0
        add_row(coeffs, -np.inf, 0.0)

    # (4) 每个需求点至多被一个站点服务
    for j in range(len(COMMUNITIES)):
        coeffs = {y_index[(i, j)]: 1.0 for (i, jj, _d) in pairs if jj == j}
        if coeffs:
            add_row(coeffs, -np.inf, 1.0)

    # (5) 预算
    budget_coeffs: dict[int, float] = {}
    for i in range(len(sites)):
        for size, cfg in SIZES.items():
            budget_coeffs[x_index[(i, size)]] = cfg["cost"]
    add_row(budget_coeffs, -np.inf, float(budget))

    constraints = LinearConstraint(np.vstack(rows), np.array(lbs), np.array(ubs))
    integrality = np.ones(n)
    bounds = Bounds(0, 1)

    t0 = time.time()
    res = milp(
        c=c,
        constraints=[constraints],
        integrality=integrality,
        bounds=bounds,
        options={"time_limit": 120, "mip_rel_gap": 1e-4, "disp": False},
    )
    elapsed_ms = int((time.time() - t0) * 1000)

    if not res.success or res.x is None:
        raise RuntimeError(f"MIP 求解失败: {res.message}")

    # 解析方案
    opened: list[dict] = []
    for i, site in enumerate(sites):
        for size, cfg in SIZES.items():
            if res.x[x_index[(i, size)]] > 0.5:
                opened.append({
                    "site_id": site["id"],
                    "name": site["name"],
                    "size": size,
                    "capacity": cfg["capacity"],
                    "cost": cfg["cost"],
                })

    served: list[dict] = []
    total_elderly = sum(c["elderly"] for c in COMMUNITIES)
    covered_weighted = 0.0
    covered_population = 0.0
    for (i, j, d) in pairs:
        if res.x[y_index[(i, j)]] > 0.5:
            community = COMMUNITIES[j]
            sat = satisfaction(d)
            covered_weighted += community["elderly"] * sat
            covered_population += community["elderly"]
            served.append({
                "community_id": community["id"],
                "community": community["name"],
                "station_id": sites[i]["id"],
                "dish_km": round(d, 3),
                "satisfaction": round(sat, 3),
                "elderly": community["elderly"],
            })

    total_cost = sum(s["cost"] for s in opened)
    return {
        "budget": budget,
        "status": "optimal" if res.status == 0 else f"status={res.status}",
        "objective": round(float(-res.fun), 2),
        "coverage_ratio": round(covered_population / total_elderly, 4),
        "avg_satisfaction": (
            round(covered_weighted / covered_population, 4) if covered_population else 0.0
        ),
        "total_construction_cost": total_cost,
        "budget_usage_ratio": round(total_cost / budget, 4),
        "opened_stations": opened,
        "served_communities": served,
        "solver": {
            "name": "HiGHS (scipy.optimize.milp)",
            "scipy_version": __import__("scipy").__version__,
            "time_limit_s": 120,
            "mip_rel_gap": 1e-4,
        },
        "solve_time_ms": elapsed_ms,
        "mip_gap": round(float(getattr(res, "mip_gap", 0.0) or 0.0), 6),
    }


def plot_site_map(baseline: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for c in COMMUNITIES:
        ax.scatter(c["x"], c["y"], s=c["elderly"] / 3, c="#7aa6c2", alpha=0.65,
                   edgecolors="#2b4b66", linewidths=0.8, zorder=2)
        ax.annotate(f"{c['name']}\n({c['elderly']}人)", (c["x"], c["y"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=7.5)

    # 服务关系
    community_by_id = {c["id"]: c for c in COMMUNITIES}
    for item in baseline["served_communities"]:
        site = next(s for s in COMMUNITIES if s["id"] == item["station_id"])
        target = community_by_id[item["community_id"]]
        ax.plot([site["x"], target["x"]], [site["y"], target["y"]],
                "-", color="#e08a3c", linewidth=1.2, alpha=0.8, zorder=1)

    for station in baseline["opened_stations"]:
        site = next(s for s in COMMUNITIES if s["id"] == station["site_id"])
        marker_size = {"small": 220, "medium": 340, "large": 480}[station["size"]]
        ax.scatter(site["x"], site["y"], s=marker_size, marker="*",
                   c="#c0392b", edgecolors="#7b241c", linewidths=1.0, zorder=3,
                   label=f"Station {station['name']} ({station['size']})")

    ax.set_title(f"Site Selection Plan (budget={baseline['budget']/10000:.0f} wan, "
                 f"coverage={baseline['coverage_ratio']*100:.1f}%)", fontsize=10)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25, linestyle="--")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", fontsize=7.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)

    print(f"[figure] {path}")


def plot_sensitivity(scenarios: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [f"{s['budget']/10000:.0f} wan" for s in scenarios]
    coverage = [s["coverage_ratio"] * 100 for s in scenarios]
    satisfaction = [s["avg_satisfaction"] for s in scenarios]
    stations = [len(s["opened_stations"]) for s in scenarios]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(scenarios))
    bars = ax1.bar(x, coverage, width=0.45, color="#7aa6c2", label="Coverage (%)")
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Coverage (%)")
    ax1.set_xticks(x, labels)

    ax2 = ax1.twinx()
    ax2.plot(x, satisfaction, "o-", color="#c0392b", linewidth=2, label="Avg satisfaction")
    ax2.set_ylim(0.6, 1.0)
    ax2.set_ylabel("Avg satisfaction")

    for bar, n in zip(bars, stations, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                 f"{n} stations", ha="center", fontsize=8)

    fig.suptitle("Budget Sensitivity Analysis", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"[figure] {path}")


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = [solve_site_selection(b) for b in SENSITIVITY_BUDGETS]
    baseline = next(s for s in scenarios if s["budget"] == BASE_BUDGET)

    payload = {
        "case": "设施选址 / 网络规划（合成示意数据）",
        "model": "MIP：考虑满意度的最大覆盖选址（p-median 变体）",
        "data_source": "synthetic（示意数据，非真实业务数据）",
        "radius_km": RADIUS_KM,
        "demand_rate": DEMAND_RATE,
        "communities": COMMUNITIES,
        "sizes": SIZES,
        "scenarios": scenarios,
    }
    result_path = RESULT_DIR / "site_selection_results.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_site_map(baseline, FIG_DIR / "site_map.png")
    plot_sensitivity(scenarios, FIG_DIR / "budget_sensitivity.png")

    # 求解日志
    lines = [
        "OptiMind 选址算例 — 求解日志",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "求解器: HiGHS (scipy.optimize.milp), scipy "
        f"{payload['scenarios'][0]['solver']['scipy_version']}",
        f"服务半径: {RADIUS_KM} km | 需求率: {DEMAND_RATE} 次/人日 | 规模档位: {list(SIZES)}",
        "",
    ]
    for s in scenarios:
        opened = ", ".join(f"{o['name']}({o['size']})" for o in s["opened_stations"]) or "无"
        lines += [
            f"[预算 {s['budget']/10000:.0f} 万]",
            f"  状态: {s['status']} | 目标值: {s['objective']} | MIP gap: {s['mip_gap']}",
            f"  站点: {len(s['opened_stations'])} 个 → {opened}",
            f"  覆盖率: {s['coverage_ratio']*100:.2f}% | 平均满意度: {s['avg_satisfaction']:.4f}",
            f"  建设成本: {s['total_construction_cost']/10000:.1f} 万 "
            f"(预算使用率 {s['budget_usage_ratio']*100:.1f}%)",
            f"  求解耗时: {s['solve_time_ms']} ms",
            "",
        ]
    log_path = RESULT_DIR / "site_selection_log.txt"
    log_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"[result] {result_path}")


if __name__ == "__main__":
    main()
