"""项目一原题数据的简化选址 MIP（HiGHS 参考实现）。

数据来自电工杯 2026 B 题：社区 A-J，第 5 年末老人数、消费约束后的月需求、
小区距离矩阵、三档建站规模、120 万预算、1 km 服务半径。

简化点：
- 响应满意度 S2 固定为 0.60，不随利用率变化；
- 社区分配由 MIP 全局优化，不执行原项目的固定点迭代；
- 利用率上限按原题设为 1.20。

结果仅用于与原 BnB + FPI 结果做对照，不代表原模型的最优解。
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

COMMUNITIES: List[str] = list("ABCDEFGHIJ")

ELDERLY: Dict[str, int] = {
    "A": 785, "B": 672, "C": 1018, "D": 600, "E": 864,
    "F": 520, "G": 953, "H": 627, "I": 812, "J": 726,
}

MONTHLY_DEMAND: Dict[str, int] = {
    "A": 25943, "B": 21673, "C": 34735, "D": 18704, "E": 28929,
    "F": 15547, "G": 32110, "H": 19736, "I": 26802, "J": 23534,
}

DIST: Dict[str, Dict[str, int]] = {
    "A": {"A": 0, "B": 600, "C": 1200, "D": 900, "E": 1500, "F": 1800, "G": 1300, "H": 700, "I": 1100, "J": 500},
    "B": {"A": 600, "B": 0, "C": 800, "D": 500, "E": 1100, "F": 1400, "G": 900, "H": 400, "I": 700, "J": 300},
    "C": {"A": 1200, "B": 800, "C": 0, "D": 700, "E": 600, "F": 900, "G": 500, "H": 900, "I": 600, "J": 700},
    "D": {"A": 900, "B": 500, "C": 700, "D": 0, "E": 800, "F": 1100, "G": 600, "H": 300, "I": 500, "J": 400},
    "E": {"A": 1500, "B": 1100, "C": 600, "D": 800, "E": 0, "F": 500, "G": 400, "H": 1000, "I": 500, "J": 800},
    "F": {"A": 1800, "B": 1400, "C": 900, "D": 1100, "E": 500, "F": 0, "G": 500, "H": 1200, "I": 700, "J": 1100},
    "G": {"A": 1300, "B": 900, "C": 500, "D": 600, "E": 400, "F": 500, "G": 0, "H": 800, "I": 400, "J": 600},
    "H": {"A": 700, "B": 400, "C": 900, "D": 300, "E": 1000, "F": 1200, "G": 800, "H": 0, "I": 600, "J": 300},
    "I": {"A": 1100, "B": 700, "C": 600, "D": 500, "E": 500, "F": 700, "G": 400, "H": 600, "I": 0, "J": 400},
    "J": {"A": 500, "B": 300, "C": 700, "D": 400, "E": 800, "F": 1100, "G": 600, "H": 300, "I": 400, "J": 0},
}

SIZES: Dict[int, Dict[str, float]] = {
    1: {"name": "小型", "build_cost": 18.0, "capacity": 1000},
    2: {"name": "中型", "build_cost": 32.0, "capacity": 2000},
    3: {"name": "大型", "build_cost": 45.0, "capacity": 3000},
}

BUDGET = 120.0
SERVICE_RADIUS = 1000
DAYS_PER_MONTH = 30.0
ALPHA = 0.6
BETA = 0.4
S2_FIXED = 0.60
MAX_UTIL = 1.20

BNB_REFERENCE = {
    "plan": {"A": 3, "C": 2, "D": 1, "E": 1},
    "coverage_ratio": 1.0,
    "avg_satisfaction": 0.859172,
    "objective": 0.943669,
    "total_cost": 113.0,
}


def distance_satisfaction(d: float) -> float:
    if d <= 300:
        return 1.00
    if d <= 500:
        return 0.90
    if d <= 650:
        return 0.75
    if d <= 1000:
        return 0.60
    return 0.0


def total_satisfaction(s1: float, s2: float = S2_FIXED) -> float:
    if s1 <= 0:
        return 0.0
    return 0.2 * s1 + 0.3 * s2 + 0.5


def solve_site_selection() -> dict:
    """用 HiGHS 求解简化选址 MIP。"""
    x_index: Dict[tuple[str, int], int] = {}
    y_index: Dict[tuple[str, str], int] = {}
    names: List[str] = []

    for i in COMMUNITIES:
        for k in SIZES:
            x_index[(i, k)] = len(names)
            names.append(f"x_{i}_{k}")

    pairs = []
    for i in COMMUNITIES:
        for j in COMMUNITIES:
            d = DIST[i][j]
            if d <= SERVICE_RADIUS:
                y_index[(i, j)] = len(names)
                names.append(f"y_{i}_{j}")
                pairs.append((i, j, d))

    n = len(names)
    total_elderly = sum(ELDERLY.values())
    c = np.zeros(n)
    for i, j, d in pairs:
        sat = total_satisfaction(distance_satisfaction(d))
        c[y_index[(i, j)]] = -ELDERLY[j] * (ALPHA + BETA * sat)

    rows: List[np.ndarray] = []
    lbs: List[float] = []
    ubs: List[float] = []

    def add_row(coeffs: Dict[int, float], lb: float, ub: float) -> None:
        row = np.zeros(n)
        for idx, val in coeffs.items():
            row[idx] = val
        rows.append(row)
        lbs.append(lb)
        ubs.append(ub)

    for i in COMMUNITIES:
        add_row({x_index[(i, k)]: 1.0 for k in SIZES}, -np.inf, 1.0)

    add_row(
        {
            x_index[(i, k)]: SIZES[k]["build_cost"]
            for i in COMMUNITIES
            for k in SIZES
        },
        -np.inf,
        BUDGET,
    )

    for i in COMMUNITIES:
        coeffs: Dict[int, float] = {}
        for j in COMMUNITIES:
            if (i, j) in y_index:
                sat = total_satisfaction(distance_satisfaction(DIST[i][j]))
                coeffs[y_index[(i, j)]] = MONTHLY_DEMAND[j] * sat / DAYS_PER_MONTH
        for k in SIZES:
            coeffs[x_index[(i, k)]] = -MAX_UTIL * SIZES[k]["capacity"]
        add_row(coeffs, -np.inf, 0.0)

    for i, j, _d in pairs:
        coeffs = {y_index[(i, j)]: 1.0}
        for k in SIZES:
            coeffs[x_index[(i, k)]] = -1.0
        add_row(coeffs, -np.inf, 0.0)

    for j in COMMUNITIES:
        coeffs = {
            y_index[(i, j)]: 1.0
            for i in COMMUNITIES
            if (i, j) in y_index
        }
        if coeffs:
            add_row(coeffs, -np.inf, 1.0)

    t0 = time.perf_counter()
    res = milp(
        c=c,
        constraints=[LinearConstraint(np.vstack(rows), np.array(lbs), np.array(ubs))],
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"time_limit": 120, "mip_rel_gap": 1e-6, "disp": False},
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS 求解失败: {res.message}")

    plan = {}
    opened = []
    for i in COMMUNITIES:
        for k in SIZES:
            if res.x[x_index[(i, k)]] > 0.5:
                plan[i] = k
                opened.append({
                    "site_id": i,
                    "size": SIZES[k]["name"],
                    "build_cost": SIZES[k]["build_cost"],
                    "capacity": SIZES[k]["capacity"],
                })

    covered_elderly = 0.0
    weighted_sat = 0.0
    assignments = []
    for i, j, d in pairs:
        if res.x[y_index[(i, j)]] > 0.5:
            sat = total_satisfaction(distance_satisfaction(d))
            covered_elderly += ELDERLY[j]
            weighted_sat += ELDERLY[j] * sat
            assignments.append({
                "community": j,
                "station": i,
                "distance_m": d,
                "satisfaction": round(sat, 4),
            })

    coverage = covered_elderly / total_elderly
    avg_sat = weighted_sat / total_elderly
    objective = ALPHA * coverage + BETA * avg_sat
    total_cost = sum(SIZES[k]["build_cost"] for k in plan.values())

    return {
        "status": "optimal" if res.status == 0 else f"status={res.status}",
        "objective": round(float(objective), 6),
        "coverage_ratio": round(float(coverage), 6),
        "avg_satisfaction": round(float(avg_sat), 6),
        "total_cost": total_cost,
        "opened_stations": opened,
        "plan": plan,
        "assignments": assignments,
        "solve_time_ms": elapsed_ms,
        "mip_gap": round(float(getattr(res, "mip_gap", 0.0) or 0.0), 6),
        "solver": {"name": "HiGHS (scipy.optimize.milp)"},
    }


if __name__ == "__main__":
    result = solve_site_selection()
    print(
        f"HiGHS: 目标={result['objective']:.4f}, 覆盖={result['coverage_ratio']*100:.2f}%, "
        f"满意度={result['avg_satisfaction']:.4f}, 成本={result['total_cost']:.0f} 万, "
        f"{result['solve_time_ms']} ms"
    )
    print("方案:", result["plan"])
