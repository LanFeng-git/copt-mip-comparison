"""用 COPT 9.0 重解选址 MIP，并与 HiGHS 对照。

数据：合成选址算例（10 个社区，0.75 km 服务半径，120 万基准预算），
参考实现见 highs_site_selection.py。模型：
最大化老年人口加权的覆盖率，约束含单点单规模、分配依附、容量、单需求点单站和预算。

运行：
    python copt_site_selection.py
输出：
    results/copt_vs_highs_results.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

COPT_HOME = Path(os.environ.get("COPT_HOME", r"D:\COPT\copt90"))
for _p in [COPT_HOME / "bin", COPT_HOME / "lib" / "python" / "deps"]:
    if _p.is_dir() and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_p))
sys.path.insert(
    0, str(COPT_HOME / "lib" / "python" / os.environ.get("COPT_PYVER", "313"))
)

import coptpy as cp
from coptpy import COPT

# HiGHS 参考实现，数据与模型均来自这里
import highs_site_selection as ss  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "copt_vs_highs_results.json"


def solve_copt(budget: float) -> dict:
    """按 OptiMind 的选址 MIP 建模，用 COPT 求解。"""
    env = cp.Envr()
    model = env.createModel(f"site_selection_{int(budget)}")

    x = {}
    for i in range(len(ss.COMMUNITIES)):
        for size in ss.SIZES:
            x[i, size] = model.addVar(vtype=COPT.BINARY, name=f"x_{i}_{size}")

    y = {}
    pairs = []
    for i, site in enumerate(ss.COMMUNITIES):
        for j, community in enumerate(ss.COMMUNITIES):
            d = ss.distance_km(site, community)
            if d <= ss.RADIUS_KM + 1e-9:
                y[i, j] = model.addVar(vtype=COPT.BINARY, name=f"y_{i}_{j}")
                pairs.append((i, j, d))

    model.setObjective(
        cp.quicksum(
            ss.COMMUNITIES[j]["elderly"] * ss.satisfaction(d) * y[i, j]
            for i, j, d in pairs
        ),
        COPT.MAXIMIZE,
    )

    # 每个候选点至多建一个规模
    for i in range(len(ss.COMMUNITIES)):
        model.addConstr(cp.quicksum(x[i, size] for size in ss.SIZES) <= 1)

    # 容量约束
    for i in range(len(ss.COMMUNITIES)):
        demand_terms = [
            ss.DEMAND_RATE * ss.COMMUNITIES[j]["elderly"] * y[i, j]
            for ii, j, _d in pairs
            if ii == i
        ]
        model.addConstr(
            cp.quicksum(demand_terms)
            <= cp.quicksum(ss.SIZES[size]["capacity"] * x[i, size] for size in ss.SIZES)
        )

    # 分配变量依附于已建站点
    for i, j, _d in pairs:
        model.addConstr(
            y[i, j] <= cp.quicksum(x[i, size] for size in ss.SIZES)
        )

    # 每个需求点至多被一个站点服务
    for j in range(len(ss.COMMUNITIES)):
        terms = [y[i, j] for i, jj, _d in pairs if jj == j]
        if terms:
            model.addConstr(cp.quicksum(terms) <= 1)

    # 预算
    model.addConstr(
        cp.quicksum(
            ss.SIZES[size]["cost"] * x[i, size]
            for i in range(len(ss.COMMUNITIES))
            for size in ss.SIZES
        )
        <= float(budget)
    )

    model.setParam(COPT.Param.TimeLimit, 120)
    model.setParam(COPT.Param.RelGap, 1e-4)
    model.setParam(COPT.Param.Threads, 1)
    model.setParam(COPT.Param.Logging, 0)

    t0 = time.perf_counter()
    model.solve()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if model.status != COPT.OPTIMAL:
        raise RuntimeError(f"COPT 未求得最优解，status={model.status}")

    opened = []
    for i, site in enumerate(ss.COMMUNITIES):
        for size, cfg in ss.SIZES.items():
            if x[i, size].x > 0.5:
                opened.append(
                    {
                        "site_id": site["id"],
                        "name": site["name"],
                        "size": size,
                        "cost": cfg["cost"],
                    }
                )

    covered_population = 0.0
    covered_weighted = 0.0
    served = []
    for i, j, d in pairs:
        if y[i, j].x > 0.5:
            community = ss.COMMUNITIES[j]
            sat = ss.satisfaction(d)
            covered_population += community["elderly"]
            covered_weighted += community["elderly"] * sat
            served.append(
                {
                    "community_id": community["id"],
                    "community": community["name"],
                    "station_id": ss.COMMUNITIES[i]["id"],
                    "distance_km": round(d, 3),
                    "satisfaction": round(sat, 3),
                }
            )

    total_elderly = sum(c["elderly"] for c in ss.COMMUNITIES)
    total_cost = sum(o["cost"] for o in opened)
    return {
        "budget": budget,
        "status": "optimal",
        "objective": round(float(model.objval), 2),
        "coverage_ratio": round(covered_population / total_elderly, 4),
        "avg_satisfaction": (
            round(covered_weighted / covered_population, 4)
            if covered_population
            else 0.0
        ),
        "total_construction_cost": total_cost,
        "budget_usage_ratio": round(total_cost / budget, 4),
        "opened_stations": opened,
        "served_communities": served,
        "solve_time_ms": elapsed_ms,
        "mip_gap": round(float(model.BestGap), 6),
        "solver": {
            "name": "COPT (coptpy)",
            "version": f"{COPT.VERSION_MAJOR}.{COPT.VERSION_MINOR}.{COPT.VERSION_TECHNICAL}",
            "threads": 1,
            "rel_gap_limit": 1e-4,
        },
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for budget in ss.SENSITIVITY_BUDGETS:
        copt_res = solve_copt(budget)
        highs_res = ss.solve_site_selection(budget)
        rows.append(
            {
                "budget": budget,
                "copt": copt_res,
                "highs": {
                    "objective": highs_res["objective"],
                    "coverage_ratio": highs_res["coverage_ratio"],
                    "avg_satisfaction": highs_res["avg_satisfaction"],
                    "total_construction_cost": highs_res["total_construction_cost"],
                    "opened_stations": highs_res["opened_stations"],
                    "solve_time_ms": highs_res["solve_time_ms"],
                    "mip_gap": highs_res["mip_gap"],
                },
                "match": {
                    "objective": abs(copt_res["objective"] - highs_res["objective"]) < 1e-6,
                    "coverage_ratio": abs(
                        copt_res["coverage_ratio"] - highs_res["coverage_ratio"]
                    )
                    < 1e-9,
                    "avg_satisfaction": abs(
                        copt_res["avg_satisfaction"] - highs_res["avg_satisfaction"]
                    )
                    < 1e-9,
                    "opened_stations": sorted(
                        (o["site_id"], o["size"]) for o in copt_res["opened_stations"]
                    )
                    == sorted(
                        (o["site_id"], o["size"]) for o in highs_res["opened_stations"]
                    ),
                },
            }
        )

    payload = {
        "case": "选址 MIP（OptiMind 合成算例，10 个社区，0.75 km 半径）",
        "data_source": "synthetic",
        "model": "最大化老年人口加权覆盖，约束含单点单规模、分配依附、容量、单点单站、预算",
        "budgets": ss.SENSITIVITY_BUDGETS,
        "results": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in rows:
        c = row["copt"]
        h = row["highs"]
        print(
            f"[预算 {row['budget']/10000:.0f} 万] "
            f"COPT: obj={c['objective']:.2f}, 覆盖={c['coverage_ratio']*100:.2f}%, "
            f"满意度={c['avg_satisfaction']:.4f}, {c['solve_time_ms']} ms, gap={c['mip_gap']}; "
            f"HiGHS: obj={h['objective']:.2f}, 覆盖={h['coverage_ratio']*100:.2f}%, "
            f"满意度={h['avg_satisfaction']:.4f}, {h['solve_time_ms']} ms; "
            f"一致={all(row['match'].values())}"
        )
    print(f"[result] {OUT}")


if __name__ == "__main__":
    main()
