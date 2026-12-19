"""COPT 求解 VLSI 问题 1 的 n100 固定轮廓 MIP（以启发式解为初始解）。

实例：华数杯 2026 B 题问题 1，n100，100 个矩形模块，允许 90 度旋转。
轮廓：使用启发式布局的边长 433，死区率 4.45%。
模型：固定轮廓 433×433 的 2D 装箱可行性 MIP；变量 x/y 连续，方向 o 与
      两两相对位置 z 为 0-1 变量。目标为 0，只判断该轮廓下是否存在可行布局。
初始解：MaxRects + Contact-Point 启发式布局。先设置 MIP start，再加载求解。

说明：这是对启发式解在完整 n100 实例上的求解器复核，不是从零求解。
      从零求解在 30 s 内未找到可行解；完整 MIP 约 2 万列、2.5 万行。
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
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

LAYOUT = Path(__file__).resolve().parent / "data" / "n100_layout.json"
BLOCKS_FILE = Path(__file__).resolve().parent / "data" / "n100_blocks.json"
OUT = Path(__file__).resolve().parent / "results" / "copt_vlsi_p1_results.json"
M = 1000.0
TIME_LIMIT = 60


@dataclass(frozen=True)
class Block:
    w: int
    h: int


def solve_copt(layout: dict) -> dict:
    raw_blocks = json.loads(BLOCKS_FILE.read_text(encoding="utf-8"))
    blocks = [Block(w=int(w), h=int(h)) for w, h in raw_blocks]
    n = len(blocks)
    side = float(layout["side"])
    positions = layout["positions"]
    rotated = layout["rotated"]

    if layout["side"] != 433:
        raise ValueError(f"当前脚本按 433 轮廓建模，布局边长为 {layout['side']}")

    env = cp.Envr()
    model = env.createModel("vlsi_p1_n100_fixed")

    x = [model.addVar(lb=0, ub=side, name=f"x_{i}") for i in range(n)]
    y = [model.addVar(lb=0, ub=side, name=f"y_{i}") for i in range(n)]
    o = [model.addVar(vtype=COPT.BINARY, name=f"o_{i}") for i in range(n)]

    for i, b in enumerate(blocks):
        w = b.w + (b.h - b.w) * o[i]
        h = b.h + (b.w - b.h) * o[i]
        model.addConstr(x[i] + w <= side)
        model.addConstr(y[i] + h <= side)

    z = {}
    for i in range(n):
        for j in range(i + 1, n):
            z[i, j] = [
                model.addVar(vtype=COPT.BINARY, name=f"z_{i}_{j}_{k}")
                for k in range(4)
            ]
            model.addConstr(cp.quicksum(z[i, j]) == 1)
            wi = blocks[i].w + (blocks[i].h - blocks[i].w) * o[i]
            hi = blocks[i].h + (blocks[i].w - blocks[i].h) * o[i]
            wj = blocks[j].w + (blocks[j].h - blocks[j].w) * o[j]
            hj = blocks[j].h + (blocks[j].w - blocks[j].h) * o[j]
            model.addConstr(x[i] + wi <= x[j] + M * (1 - z[i, j][0]))
            model.addConstr(x[j] + wj <= x[i] + M * (1 - z[i, j][1]))
            model.addConstr(y[i] + hi <= y[j] + M * (1 - z[i, j][2]))
            model.addConstr(y[j] + hj <= y[i] + M * (1 - z[i, j][3]))

    model.setObjective(0, COPT.MINIMIZE)

    # 组织启发式解的 MIP start
    vars_all = []
    vals_all = []
    for i in range(n):
        vars_all.extend([x[i], y[i], o[i]])
        vals_all.extend(
            [
                float(positions[i][0]),
                float(positions[i][1]),
                1.0 if rotated[i] else 0.0,
            ]
        )
    for i in range(n):
        for j in range(i + 1, n):
            pi = positions[i]
            pj = positions[j]
            wi = blocks[i].w if not rotated[i] else blocks[i].h
            hi = blocks[i].h if not rotated[i] else blocks[i].w
            wj = blocks[j].w if not rotated[j] else blocks[j].h
            hj = blocks[j].h if not rotated[j] else blocks[j].w
            if pi[0] + wi <= pj[0] + 1e-6:
                direction = 0
            elif pj[0] + wj <= pi[0] + 1e-6:
                direction = 1
            elif pi[1] + hi <= pj[1] + 1e-6:
                direction = 2
            elif pj[1] + hj <= pi[1] + 1e-6:
                direction = 3
            else:
                raise RuntimeError(f"启发式布局中模块 {i} 与 {j} 重叠")
            for k in range(4):
                vars_all.append(z[i, j][k])
                vals_all.append(1.0 if k == direction else 0.0)

    model.setMipStart(vars_all, vals_all)
    model.loadMipStart()

    model.setParam(COPT.Param.TimeLimit, TIME_LIMIT)
    model.setParam(COPT.Param.Threads, 8)
    model.setParam(COPT.Param.Logging, 0)

    t0 = time.perf_counter()
    model.solve()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    total_area = sum(b.w * b.h for b in blocks)
    return {
        "problem": "VLSI Q1 n100 fixed outline feasibility MIP",
        "n_blocks": n,
        "outline": side,
        "total_area": total_area,
        "dead_space_ratio": round((side * side - total_area) / total_area, 6),
        "warm_start": "MaxRects + Contact-Point heuristic",
        "heuristic_rotated_count": int(layout["rotated_count"]),
        "status": int(model.status),
        "has_mip_solution": bool(model.HasMipSol),
        "objective": round(float(model.objval), 6) if model.HasMipSol else None,
        "mip_gap": round(float(model.BestGap), 6) if model.HasMipSol else None,
        "solve_time_ms": elapsed_ms,
        "model_cols": int(model.getAttr(COPT.Attr.Cols)),
        "model_rows": int(model.getAttr(COPT.Attr.Rows)),
        "time_limit_s": TIME_LIMIT,
        "solver": {
            "name": "COPT (coptpy)",
            "version": f"{COPT.VERSION_MAJOR}.{COPT.VERSION_MINOR}.{COPT.VERSION_TECHNICAL}",
            "threads": 8,
        },
        "note": "固定轮廓可行性 MIP；以启发式解为初始解；未证明 433 是全局最小边长。",
    }


def main() -> None:
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    res = solve_copt(layout)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"n100 固定轮廓 {res['outline']:.0f}: status={res['status']}, "
        f"has_sol={res['has_mip_solution']}, obj={res['objective']}, "
        f"gap={res['mip_gap']}, {res['solve_time_ms']} ms, "
        f"cols={res['model_cols']}, rows={res['model_rows']}"
    )
    print(f"[result] {OUT}")


if __name__ == "__main__":
    main()
