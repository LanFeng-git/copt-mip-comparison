"""多边形模块碰撞检测与包围面积计算（问题4 核心）。

矩形分解法：将 L 型/T 型模块分解为 2~3 个矩形子块，
碰撞检测退化为标准 AABB 重叠检测（与问题1 完全相同），
仅子矩形数量从 1 增加到 ≤3，复杂度 O(k²) ≈ O(1)。

这是"保持问题1算法框架"的关键技术路线——
问题1 的 B*-Tree 保证矩形不重叠，问题4 的矩形分解将
多边形的重叠检测映射为经典的矩形重叠检测。
"""

from dataclasses import dataclass
from typing import List, Tuple


from .poly_models import PolyBlock, SubRect


# ============================================================================
# AABB 重叠检测
# ============================================================================

def _subrects_overlap(a: SubRect, b: SubRect, eps: float = 1e-9) -> bool:
    """两个轴对齐矩形是否重叠（闭区间接触视为无重叠需 > eps 间距）。"""
    return (a.x + eps < b.x2 and b.x + eps < a.x2 and
            a.y + eps < b.y2 and b.y + eps < a.y2)


# ============================================================================
# 模块间重叠检测（矩形分解法）
# ============================================================================

def modules_overlap(mod_a: PolyBlock, px_a: float, py_a: float, ang_a: int,
                    mod_b: PolyBlock, px_b: float, py_b: float, ang_b: int) -> bool:
    """检测两个模块是否重叠。

    【矩形分解法 —— 问题1 AABB 检测的自然扩展】

    数学表达：
        设模块 A 分解为矩形集合 R_A = {r₁ᴬ, r₂ᴬ, ...}
        设模块 B 分解为矩形集合 R_B = {r₁ᴮ, r₂ᴮ, ...}
        重叠 ⟺ ∃ rᵢ ∈ R_A, rⱼ ∈ R_B : AABB(rᵢ) ∩ AABB(rⱼ) ≠ ∅

    复杂度：O(|R_A| × |R_B|) ≤ O(3 × 3) = O(1)
    """
    rects_a = mod_a.get_placed_sub_rects(px_a, py_a, ang_a)
    rects_b = mod_b.get_placed_sub_rects(px_b, py_b, ang_b)
    for ra in rects_a:
        for rb in rects_b:
            if _subrects_overlap(ra, rb):
                return True
    return False


def check_all_no_overlap(modules: List[PolyBlock],
                         positions: List[Tuple[float, float]],
                         angles: List[int]) -> bool:
    """验证所有模块之间两两无重叠。O(n²·k²) ≈ O(n²)"""
    n = len(modules)
    for i in range(n):
        for j in range(i + 1, n):
            if modules_overlap(modules[i],
                               positions[i][0], positions[i][1], angles[i],
                               modules[j],
                               positions[j][0], positions[j][1], angles[j]):
                return False
    return True


# ============================================================================
# 芯片包围盒计算
# ============================================================================

def compute_chip_bounds(modules: List[PolyBlock],
                        positions: List[Tuple[float, float]],
                        angles: List[int]) -> Tuple[float, float, float, float, float]:
    """计算芯片包围矩形。

    芯片面积 = 所有模块旋转后多边形顶点坐标的最小包围矩形面积。

    Returns:
        (x_min, y_min, width, height, area)
    """
    all_x, all_y = [], []
    for mod, (px, py), ang in zip(modules, positions, angles):
        verts = mod.get_placed_verts(px, py, ang)
        for vx, vy in verts:
            all_x.append(vx)
            all_y.append(vy)
    if not all_x:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    w, h = x_max - x_min, y_max - y_min
    return x_min, y_min, w, h, w * h


# ============================================================================
# 布局评估
# ============================================================================

@dataclass
class LayoutEval:
    """布局评估结果。

    Attributes:
        cost: 总成本（面积 + 长宽比惩罚 + 重叠惩罚 + 偏移惩罚）
        feasible: 是否满足所有约束（无重叠 + 左下角在原点）
        x_min, y_min: 全局包围盒左下角
        width, height: 芯片尺寸
        area: 芯片面积
        aspect: 长宽比 max(w,h)/min(w,h)
        overlap_count: 重叠模块对数量
    """
    cost: float
    feasible: bool
    x_min: float
    y_min: float
    width: float
    height: float
    area: float
    aspect: float
    overlap_count: int


def evaluate_layout(modules: List[PolyBlock],
                    positions: List[Tuple[float, float]],
                    angles: List[int],
                    total_module_area: float = 1.0) -> LayoutEval:
    """综合评估布局质量。

    成本函数（问题4，完全沿用问题1 AreaCost 的构造）:
        cost = area + ε × aspect + α × overlap_penalty + β × offset_penalty

    其中:
        - area = W × H（芯片包围面积，主目标）
        - ε = total_area × 1e-4（长宽比惩罚系数，仅破平局）
        - α = 10000（每个重叠对的惩罚）
        - β = 100（偏移原点的惩罚系数）
    """
    x_min, y_min, w, h, area = compute_chip_bounds(modules, positions, angles)

    # 长宽比偏好（与问题1 AreaCost 完全一致）
    aspect = max(w, h) / max(min(w, h), 1e-9)
    eps = total_module_area * 1e-4

    # 重叠计数
    overlap_count = 0
    n = len(modules)
    for i in range(n):
        for j in range(i + 1, n):
            if modules_overlap(modules[i],
                               positions[i][0], positions[i][1], angles[i],
                               modules[j],
                               positions[j][0], positions[j][1], angles[j]):
                overlap_count += 1

    # 偏移惩罚（确保左下角在原点的右上方）
    neg_x = abs(min(x_min, 0))
    neg_y = abs(min(y_min, 0))
    offset_penalty = (neg_x + neg_y) * 100.0

    overlap_penalty = overlap_count * 10000.0
    cost = area + eps * aspect + overlap_penalty + offset_penalty
    feasible = (overlap_count == 0 and x_min >= -1e-9 and y_min >= -1e-9)

    return LayoutEval(
        cost=cost, feasible=feasible,
        x_min=x_min, y_min=y_min,
        width=w, height=h, area=area, aspect=aspect,
        overlap_count=overlap_count,
    )
