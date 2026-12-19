"""VLSI 布图规划 — 问题4 多边形模块数据模型。

在问题1的矩形 Block 基础上，新增 PolyBlock 以支持 L 型/T 型的
多边形模块定义、矩形分解与旋转变换。

所有数据类使用 frozen=True 以保证不可变性，
方便在模拟退火过程中安全地共享和复制。
"""

from dataclasses import dataclass
from typing import List, Tuple



# ============================================================================
# 问题1 的矩形模块（保持兼容）
# ============================================================================

@dataclass(frozen=True)
class Block:
    """可移动的矩形硬件模块（问题1/2/3 用）。

    Attributes:
        name: 模块名称
        w: 宽度
        h: 高度
    """

    name: str
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def rotated(self) -> "Block":
        return Block(name=self.name, w=self.h, h=self.w)


# ============================================================================
# 问题4 扩展：矩形子块
# ============================================================================

@dataclass(frozen=True)
class SubRect:
    """模块矩形分解中的一个轴对齐矩形子块（局部坐标）。

    Attributes:
        x, y: 左下角坐标（相对于模块包围盒左下角）
        w, h: 宽度和高度
    """

    x: float
    y: float
    w: float
    h: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def area(self) -> float:
        return self.w * self.h


# ============================================================================
# 问题4 核心：多边形模块
# ============================================================================

@dataclass(frozen=True)
class PolyBlock:
    """支持 L 型/T 型的多边形模块。

    采用矩形分解表示法：
    - local_verts: 局部坐标系下的多边形顶点（逆时针，不含冗余共线点）
    - sub_rects: 矩形分解结果（2~3 个不重叠的矩形，覆盖全部模块区域）

    矩形分解的关键性质：
        union(sub_rects) = 模块占据区域
        sub_rects 之间不重叠

    Attributes:
        name: 模块标识符
        local_verts: 多边形顶点 [(x1,y1), (x2,y2), ...]，逆时针
        sub_rects: 矩形分解列表（局部坐标）
        bbox_w, bbox_h: 局部包围盒尺寸
        module_type: "rect" | "L" | "T"
    """

    name: str
    local_verts: Tuple[Tuple[float, float], ...]
    sub_rects: Tuple[SubRect, ...]
    bbox_w: float
    bbox_h: float
    module_type: str = "rect"

    @property
    def total_area(self) -> float:
        return sum(r.area for r in self.sub_rects)

    # ============ 旋转矩阵 ============

    @staticmethod
    def rotate_point(x: float, y: float, angle_deg: int) -> Tuple[float, float]:
        """绕原点 (0,0) 旋转点。

        旋转矩阵 R(θ):
            R(0°):   (x, y) → (x, y)
            R(90°):  (x, y) → (-y, x)
            R(180°): (x, y) → (-x, -y)
            R(270°): (x, y) → (y, -x)
        """
        if angle_deg == 0:
            return x, y
        elif angle_deg == 90:
            return -y, x
        elif angle_deg == 180:
            return -x, -y
        elif angle_deg == 270:
            return y, -x
        else:
            raise ValueError(f"不支持的角度: {angle_deg}°")

    @staticmethod
    def rotate_sub_rect(sr: SubRect, angle_deg: int) -> SubRect:
        """将子矩形绕原点旋转，返回旋转后的 AABB 包围矩形。"""
        corners = [
            (sr.x, sr.y),
            (sr.x + sr.w, sr.y),
            (sr.x + sr.w, sr.y + sr.h),
            (sr.x, sr.y + sr.h),
        ]
        rotated = [PolyBlock.rotate_point(cx, cy, angle_deg) for cx, cy in corners]
        xs = [p[0] for p in rotated]
        ys = [p[1] for p in rotated]
        return SubRect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    # ============ 全局坐标计算 ============

    def get_placed_verts(self, px: float, py: float,
                         angle_deg: int) -> List[Tuple[float, float]]:
        """获取模块在全局坐标下的多边形顶点。

        Args:
            px, py: 放置位置（旋转后包围盒左下角的全局坐标）
            angle_deg: 旋转角度 {0, 90, 180, 270}
        """
        rotated = [self.rotate_point(vx, vy, angle_deg)
                   for vx, vy in self.local_verts]
        xs = [p[0] for p in rotated]
        ys = [p[1] for p in rotated]
        min_x, min_y = min(xs), min(ys)
        return [(vx - min_x + px, vy - min_y + py) for vx, vy in rotated]

    def get_placed_sub_rects(self, px: float, py: float,
                             angle_deg: int) -> List[SubRect]:
        """获取模块在全局坐标下的矩形分解（用于碰撞检测）。

        步骤：
        1. 每个子矩形绕原点旋转
        2. 计算所有旋转后子矩形的整体偏移
        3. 平移使得旋转后包围盒左下角对齐到 (px, py)
        """
        rotated_all = [self.rotate_sub_rect(sr, angle_deg)
                       for sr in self.sub_rects]
        if not rotated_all:
            return []
        all_xs = [r.x for r in rotated_all] + [r.x2 for r in rotated_all]
        all_ys = [r.y for r in rotated_all] + [r.y2 for r in rotated_all]
        min_x, min_y = min(all_xs), min(all_ys)
        return [SubRect(r.x - min_x + px, r.y - min_y + py, r.w, r.h)
                for r in rotated_all]

    # ============ 工厂方法 ============

    @staticmethod
    def create_rect(name: str, w: float, h: float) -> "PolyBlock":
        """创建简单矩形模块。"""
        verts = ((0, 0), (w, 0), (w, h), (0, h))
        sr = SubRect(0, 0, w, h)
        return PolyBlock(name=name, local_verts=verts, sub_rects=(sr,),
                         bbox_w=w, bbox_h=h, module_type="rect")

    @staticmethod
    def create_L(name: str, outer_w: float, outer_h: float,
                 cut_w: float, cut_h: float,
                 corner: str = "bottom-left") -> "PolyBlock":
        """创建 L 型模块（大矩形减去一个角落）。

        └形 corner="bottom-left": 外框 outer_w×outer_h，切除左下角 cut_w×cut_h
        ┘形 corner="bottom-right"
        ┌形 corner="top-left"
        ┐形 corner="top-right"

        矩形分解为 2 个不重叠矩形。
        """
        if corner == "bottom-left":
            r1 = SubRect(cut_w, 0, outer_w - cut_w, outer_h)
            r2 = SubRect(0, cut_h, cut_w, outer_h - cut_h)
            verts = ((cut_w, 0), (outer_w, 0), (outer_w, outer_h),
                     (0, outer_h), (0, cut_h), (cut_w, cut_h))
        elif corner == "bottom-right":
            r1 = SubRect(0, 0, outer_w - cut_w, outer_h)
            r2 = SubRect(outer_w - cut_w, cut_h, cut_w, outer_h - cut_h)
            verts = ((0, 0), (outer_w - cut_w, 0), (outer_w - cut_w, cut_h),
                     (outer_w, cut_h), (outer_w, outer_h), (0, outer_h))
        elif corner == "top-left":
            r1 = SubRect(cut_w, 0, outer_w - cut_w, outer_h - cut_h)
            r2 = SubRect(0, 0, cut_w, outer_h)
            verts = ((0, 0), (outer_w, 0), (outer_w, outer_h - cut_h),
                     (cut_w, outer_h - cut_h), (cut_w, outer_h), (0, outer_h))
        elif corner == "top-right":
            r1 = SubRect(0, 0, outer_w - cut_w, outer_h - cut_h)
            r2 = SubRect(outer_w - cut_w, 0, cut_w, outer_h)
            verts = ((0, 0), (outer_w, 0), (outer_w, outer_h),
                     (outer_w - cut_w, outer_h),
                     (outer_w - cut_w, outer_h - cut_h), (0, outer_h - cut_h))
        else:
            raise ValueError(f"未知 corner: {corner}")

        return PolyBlock(name=name, local_verts=verts, sub_rects=(r1, r2),
                         bbox_w=outer_w, bbox_h=outer_h, module_type="L")

    @staticmethod
    def create_T(name: str,
                 top_w: float, top_h: float,
                 stem_w: float, stem_h: float,
                 layout: str = "top") -> "PolyBlock":
        """创建 T 型模块。

        layout="top":  T 形，横条在上方，竖条居中向下延伸
        layout="bottom": 倒 T 形

        包围盒: max(top_w, stem_w) × (top_h + stem_h)
        矩形分解为 2 个不重叠矩形。
        """
        bb_w = max(top_w, stem_w)
        bb_h = top_h + stem_h

        if layout == "top":
            stem_left = (bb_w - stem_w) / 2.0
            r1 = SubRect(0, stem_h, top_w, top_h)          # 顶部横条
            r2 = SubRect(stem_left, 0, stem_w, stem_h)    # 底部竖条
            verts = (
                (stem_left, 0), (stem_left + stem_w, 0),
                (stem_left + stem_w, stem_h),
                (bb_w, stem_h), (bb_w, bb_h),
                (0, bb_h), (0, stem_h),
                (stem_left, stem_h),
            )
        elif layout == "bottom":
            stem_left = (bb_w - stem_w) / 2.0
            r1 = SubRect(0, 0, top_w, top_h)               # 底部横条
            r2 = SubRect(stem_left, top_h, stem_w, stem_h) # 顶部竖条
            verts = (
                (0, 0), (bb_w, 0), (bb_w, top_h),
                (stem_left + stem_w, top_h),
                (stem_left + stem_w, bb_h),
                (stem_left, bb_h),
                (stem_left, top_h), (0, top_h),
            )
        else:
            raise NotImplementedError(f"T 型 layout={layout} 待实现")

        return PolyBlock(name=name, local_verts=verts, sub_rects=(r1, r2),
                         bbox_w=bb_w, bbox_h=bb_h, module_type="T")


# ============================================================================
# 图 3 模块定义（★ 请根据原图实际尺寸修改 ★）
# ============================================================================

def create_figure3_modules() -> List[PolyBlock]:
    """根据图 3 创建 4 个模块（1 T 型 + 1 L 型 + 2 矩形）。

    尺寸来源：赛题目录 04-参考方案/four_modules_description.txt，
    并经人工核对图 3 修正：

      b1(T 型):  顶部横梁 4×2 + 中央竖梁 2×2（包围盒 4×4，面积 12）
      b2(L 型):  左竖梁 1×4 + 右竖梁 1×2，底部对齐（台阶形，
                 包围盒 2×4，面积 6）
      b3(矩形):  2×1（面积 2）
      b4(矩形):  1×4（面积 4）

    模块总面积 S = 24，面积下界 ⌈√S⌉ = 5。
    """
    mod_a = PolyBlock.create_T(
        name="b1",
        top_w=4, top_h=2,
        stem_w=2, stem_h=2,
        layout="top"
    )
    # 左竖梁 1×4 + 右竖梁 1×2 底部对齐 = 外框 2×4 切右上角 1×2
    # （top-left 切角：r1=右竖梁 SubRect(1,0,1,2)，r2=左竖梁 SubRect(0,0,1,4)）
    mod_b = PolyBlock.create_L(
        name="b2",
        outer_w=2, outer_h=4,
        cut_w=1, cut_h=2,
        corner="top-left"
    )
    mod_c = PolyBlock.create_rect(name="b3", w=2, h=1)
    mod_d = PolyBlock.create_rect(name="b4", w=1, h=4)

    return [mod_a, mod_b, mod_c, mod_d]
