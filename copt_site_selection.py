"""项目一原题数据的简化选址 MIP：COPT 与 HiGHS 对照。

数据：电工杯 2026 B 题，社区 A-J，第 5 年末老人数、月需求、距离矩阵、
三档规模、120 万预算、1 km 服务半径。

简化点：
- 响应满意度 S2 固定为 0.60；
- 社区分配由 MIP 全局优化，不执行原项目的固定点迭代；
- 利用率上限按原题设为 1.20。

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

import highs_site_selection as ss  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "copt_vs_highs_results.json"


def solve_copt() -> dict:
    env = cp.Envr()
    model = env.createModel("site_selection_original_static")

    x = {}
    for i in ss.COMMUNITIES:
        for k in ss.SIZES:
            x[i, k] = model.addVar(vtype=COPT.BINARY, name=f"x_{i}_{k}")

    y = {}
    pairs = []
    for i in ss.COMMUNITIES:
        for j in ss.COMMUNITIES:
            d = ss.DIST[i][j]
            if d <= ss.SERVICE_RADIUS:
                y[i, j] = model.addVar(vtype=COPT.BINARY, name=f"y_{i}_{j}")
                pairs.append((i, j, d))

    model.setObjective(
        cp.quicksum(
            ss.ELDERLY[j]
            * (ss.ALPHA + ss.BETA * ss.total_satisfaction(ss.distance_satisfaction(d)))
            * y[i, j]
            for i, j, d in pairs
        ),
        COPT.MAXIMIZE,
    )

    # 每个候选点至多建一个规模
    for i in ss.COMMUNITIES:
        model.addConstr(cp.quicksum(x[i, k] for k in ss.SIZES) <= 1)

    # 预算
    model.addConstr(
        cp.quicksum(
            ss.SIZES[k]["build_cost"] * x[i, k]
            for i in ss.COMMUNITIES
            for k in ss.SIZES
        )
        <= ss.BUDGET
    )

    # 容量，允许利用率上限 1.20
    for i in ss.COMMUNITIES:
        load_terms = []
        for j in ss.COMMUNITIES:
            if (i, j) in y:
                sat = ss.total_satisfaction(ss.distance_satisfaction(ss.DIST[i][j]))
                load_terms.append(
                    ss.MONTHLY_DEMAND[j] * sat / ss.DAYS_PER_MONTH * y[i, j]
                )
        model.addConstr(
            cp.quicksum(load_terms)
            <= cp.quicksum(
                ss.MAX_UTIL * ss.SIZES[k]["capacity"] * x[i, k]
                for k in ss.SIZES
            )
        )

    # 分配变量依附于已建站点
    for i, j, _d in pairs:
        model.addConstr(y[i, j] <= cp.quicksum(x[i, k] for k in ss.SIZES))

    # 每个社区至多被一个站点服务
    for j in ss.COMMUNITIES:
        terms = [y[i, j] for i in ss.COMMUNITIES if (i, j) in y]
        if terms:
            model.addConstr(cp.quicksum(terms) <= 1)

    model.setParam(COPT.Param.TimeLimit, 120)
    model.setParam(COPT.Param.RelGap, 1e-6)
    model.setParam(COPT.Param.Threads, 1)
    model.setParam(COPT.Param.Logging, 0)

    t0 = time.perf_counter()
    model.solve()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if model.status != COPT.OPTIMAL:
        raise RuntimeError(f"COPT 未求得最优解，status={model.status}")

    plan = {}
    opened = []
    for i in ss.COMMUNITIES:
        for k in ss.SIZES:
            if x[i, k].x > 0.5:
                plan[i] = k
                opened.append(
                    {
                        "site_id": i,
                        "size": ss.SIZES[k]["name"],
                        "build_cost": ss.SIZES[k]["build_cost"],
                        "capacity": ss.SIZES[k]["capacity"],
                    }
                )

    covered_elderly = 0.0
    weighted_sat = 0.0
    assignments = []
    for i, j, d in pairs:
        if y[i, j].x > 0.5:
            sat = ss.total_satisfaction(ss.distance_satisfaction(d))
            covered_elderly += ss.ELDERLY[j]
            weighted_sat += ss.ELDERLY[j] * sat
            assignments.append(
                {
                    "community": j,
                    "station": i,
                    "distance_m": d,
                    "satisfaction": round(sat, 4),
                }
            )

    total_elderly = sum(ss.ELDERLY.values())
    coverage = covered_elderly / total_elderly
    avg_sat = weighted_sat / total_elderly
    objective = ss.ALPHA * coverage + ss.BETA * avg_sat
    total_cost = sum(ss.SIZES[k]["build_cost"] for k in plan.values())

    return {
        "status": "optimal",
        "objective": round(objective, 6),
        "coverage_ratio": round(coverage, 6),
        "avg_satisfaction": round(avg_sat, 6),
        "total_cost": total_cost,
        "opened_stations": opened,
        "plan": plan,
        "assignments": assignments,
        "solve_time_ms": elapsed_ms,
        "mip_gap": round(float(model.BestGap), 6),
        "solver": {
            "name": "COPT (coptpy)",
            "version": f"{COPT.VERSION_MAJOR}.{COPT.VERSION_MINOR}.{COPT.VERSION_TECHNICAL}",
            "threads": 1,
            "rel_gap_limit": 1e-6,
        },
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    copt_res = solve_copt()
    highs_res = ss.solve_site_selection()

    match = {
        "objective": abs(copt_res["objective"] - highs_res["objective"]) < 1e-6,
        "coverage": abs(copt_res["coverage_ratio"] - highs_res["coverage_ratio"]) < 1e-9,
        "avg_satisfaction": abs(copt_res["avg_satisfaction"] - highs_res["avg_satisfaction"]) < 1e-9,
        "plan": copt_res["plan"] == highs_res["plan"],
    }
    metrics_match = match["objective"] and match["coverage"] and match["avg_satisfaction"]

    payload = {
        "case": "电工杯 2026 B 题选址（项目一原题数据，简化 MIP）",
        "data_source": "项目一 A-J 数据：第 5 年末老人数、月需求、距离矩阵、三档规模",
        "simplification": "固定响应满意度 S2=0.60；全局分配替代固定点迭代；利用率上限 1.20",
        "budget": ss.BUDGET,
        "copt": copt_res,
        "highs": highs_res,
        "reference_bnb_fpi": ss.BNB_REFERENCE,
        "metrics_match": metrics_match,
        "match": match,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"COPT: obj={copt_res['objective']:.4f}, 覆盖={copt_res['coverage_ratio']*100:.2f}%, "
        f"满意度={copt_res['avg_satisfaction']:.4f}, 成本={copt_res['total_cost']:.0f} 万, "
        f"{copt_res['solve_time_ms']} ms, gap={copt_res['mip_gap']}"
    )
    print(
        f"HiGHS: obj={highs_res['objective']:.4f}, 覆盖={highs_res['coverage_ratio']*100:.2f}%, "
        f"满意度={highs_res['avg_satisfaction']:.4f}, 成本={highs_res['total_cost']:.0f} 万, "
        f"{highs_res['solve_time_ms']} ms"
    )
    print("COPT 方案:", copt_res["plan"])
    print("HiGHS 方案:", highs_res["plan"])
    print("指标一致:", metrics_match, "| 方案一致:", match["plan"])
    print(f"[result] {OUT}")


if __name__ == "__main__":
    main()
