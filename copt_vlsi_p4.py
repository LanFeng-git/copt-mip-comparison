"""用 COPT 求解华数杯 B 题问题 4 的 4 模块 L/T 型布图 MIP。

实例：图 3 的 4 个模块（1 个 T 型、1 个 L 型、2 个矩形），总面积 24。
方法：固定芯片宽 W=4，最小化高 H；模块可旋转 0/90/180/270 度；
      对来自不同模块的矩形子块施加两两不重叠约束。
结果：若求得 H=6，则面积 24，达到面积下界，死区率 0%。

运行：
    python copt_vlsi_p4.py
输出：
    results/copt_vlsi_p4_results.json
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

from vlsi.poly_models import create_figure3_modules  # noqa: E402
from vlsi.poly_packer import check_all_no_overlap  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "copt_vlsi_p4_results.json"
W = 4.0
ANGLES = (0, 90, 180, 270)


def solve_copt() -> dict:
    modules = create_figure3_modules()
    total_area = sum(m.total_area for m in modules)

    # 每个模块在 4 个旋转角度下的包围盒与子矩形（相对包围盒左下角）
    geometry = []
    for mod in modules:
        by_angle = {}
        for angle in ANGLES:
            verts = mod.get_placed_verts(0, 0, angle)
            bw = max(x for x, _y in verts)
            bh = max(y for _x, y in verts)
            subs = mod.get_placed_sub_rects(0, 0, angle)
            by_angle[angle] = {
                "bw": bw,
                "bh": bh,
                "subs": [(s.x, s.y, s.w, s.h) for s in subs],
            }
        geometry.append(by_angle)

    env = cp.Envr()
    model = env.createModel("vlsi_p4")

    # 旋转选择与包围盒左下角
    o = {}
    x = {}
    y = {}
    for m, mod in enumerate(modules):
        for k, angle in enumerate(ANGLES):
            o[m, k] = model.addVar(vtype=COPT.BINARY, name=f"o_{m}_{k}")
        model.addConstr(cp.quicksum(o[m, k] for k in range(len(ANGLES))) == 1)
        x[m] = model.addVar(lb=0.0, ub=W, name=f"x_{m}")
        y[m] = model.addVar(lb=0.0, ub=60.0, name=f"y_{m}")

    H = model.addVar(lb=0.0, ub=60.0, name="H")
    model.setObjective(H, COPT.MINIMIZE)

    # 子矩形线性表达式（位置、宽高）
    def sub_expr(m, r):
        sx = x[m] + cp.quicksum(
            geometry[m][ANGLE]["subs"][r][0] * o[m, k] for k, ANGLE in enumerate(ANGLES)
        )
        sy = y[m] + cp.quicksum(
            geometry[m][ANGLE]["subs"][r][1] * o[m, k] for k, ANGLE in enumerate(ANGLES)
        )
        sw = cp.quicksum(
            geometry[m][ANGLE]["subs"][r][2] * o[m, k] for k, ANGLE in enumerate(ANGLES)
        )
        sh = cp.quicksum(
            geometry[m][ANGLE]["subs"][r][3] * o[m, k] for k, ANGLE in enumerate(ANGLES)
        )
        return sx, sy, sw, sh

    # 所有子矩形在芯片范围内
    for m, mod in enumerate(modules):
        n_sub = len(mod.sub_rects)
        for k, angle in enumerate(ANGLES):
            model.addConstr(
                x[m] + geometry[m][angle]["bw"] * o[m, k]
                <= W + 60.0 * (1 - o[m, k])
            )

    # 不同模块的子矩形两两不重叠
    M = 80.0
    for m1 in range(len(modules)):
        for r1 in range(len(modules[m1].sub_rects)):
            sx1, sy1, sw1, sh1 = sub_expr(m1, r1)
            for m2 in range(m1 + 1, len(modules)):
                for r2 in range(len(modules[m2].sub_rects)):
                    sx2, sy2, sw2, sh2 = sub_expr(m2, r2)
                    z = [model.addVar(vtype=COPT.BINARY, name=f"z_{m1}_{r1}_{m2}_{r2}_{d}") for d in range(4)]
                    model.addConstr(cp.quicksum(z) == 1)
                    model.addConstr(sx1 + sw1 <= sx2 + M * (1 - z[0]))
                    model.addConstr(sx2 + sw2 <= sx1 + M * (1 - z[1]))
                    model.addConstr(sy1 + sh1 <= sy2 + M * (1 - z[2]))
                    model.addConstr(sy2 + sh2 <= sy1 + M * (1 - z[3]))

    # 每个模块的包围盒高度不超过 H
    for m, mod in enumerate(modules):
        for k, angle in enumerate(ANGLES):
            model.addConstr(
                y[m] + geometry[m][angle]["bh"] * o[m, k]
                <= H + 60.0 * (1 - o[m, k])
            )

    model.setParam(COPT.Param.TimeLimit, 120)
    model.setParam(COPT.Param.RelGap, 1e-6)
    model.setParam(COPT.Param.Threads, 1)
    model.setParam(COPT.Param.Logging, 0)

    t0 = time.perf_counter()
    model.solve()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if model.status != COPT.OPTIMAL:
        raise RuntimeError(f"COPT 未求得最优解，status={model.status}")

    placements = []
    for m, mod in enumerate(modules):
        k = max(range(len(ANGLES)), key=lambda kk: o[m, kk].x)
        angle = ANGLES[k]
        px, py = x[m].x, y[m].x
        placements.append(
            {
                "name": mod.name,
                "type": mod.module_type,
                "x": round(float(px), 6),
                "y": round(float(py), 6),
                "angle": int(angle),
                "bbox_w": float(geometry[m][angle]["bw"]),
                "bbox_h": float(geometry[m][angle]["bh"]),
            }
        )

    no_overlap = check_all_no_overlap(
        modules,
        [(p["x"], p["y"]) for p in placements],
        [p["angle"] for p in placements],
    )
    height = round(float(H.x), 6)
    area = round(W * height, 6)
    dead_space = round((area - total_area) / total_area, 6)
    return {
        "status": "optimal",
        "width": W,
        "height": height,
        "area": area,
        "total_module_area": total_area,
        "dead_space_ratio": dead_space,
        "objective_height": round(float(model.objval), 6),
        "no_overlap_verified": bool(no_overlap),
        "solve_time_ms": elapsed_ms,
        "mip_gap": float(model.BestGap),
        "placements": placements,
        "solver": {
            "name": "COPT (coptpy)",
            "version": f"{COPT.VERSION_MAJOR}.{COPT.VERSION_MINOR}.{COPT.VERSION_TECHNICAL}",
            "threads": 1,
            "rel_gap_limit": 1e-6,
        },
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = solve_copt()
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"COPT: 4×{res['height']:.1f}, 面积={res['area']:.1f}, "
        f"死区={res['dead_space_ratio']*100:.2f}%, gap={res['mip_gap']}, "
        f"{res['solve_time_ms']} ms"
    )
    for p in res["placements"]:
        print(
            f"  {p['name']}({p['type']}): x={p['x']:.1f}, y={p['y']:.1f}, "
            f"angle={p['angle']}°, bbox={p['bbox_w']:.1f}×{p['bbox_h']:.1f}"
        )
    print(f"[result] {OUT}")


if __name__ == "__main__":
    main()
