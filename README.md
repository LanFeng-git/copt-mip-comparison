# COPT / HiGHS 求解器建模与对照

用 COPT 9.0（`coptpy`）和 HiGHS 求解两个小型 MIP，记录建模、参数设置与结果对照。

## 实验一：选址 MIP

- 数据：合成选址算例，10 个候选社区，0.75 km 服务半径，小 / 中 / 大三档规模。
- 模型：最大化老年人口加权覆盖；约束含单点单规模、分配依附、容量、每个需求点至多一个站点、预算。
- 求解器：COPT 9.0.1（`coptpy`，1 线程，RelGap `1e-4`）与 HiGHS（`scipy.optimize.milp`）。

| 预算 | COPT 目标值 | HiGHS 目标值 | 覆盖率 | 平均满意度 | COPT gap | COPT 耗时 | HiGHS 耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 万 | 3204.00 | 3204.00 | 66.67% | 0.8900 | 0 | 183 ms | 26 ms |
| 120 万 | 4152.27 | 4152.27 | 88.52% | 0.8687 | 0 | 272 ms | 44 ms |
| 144 万 | 4657.87 | 4657.87 | 100.00% | 0.8626 | 0 | 257 ms | 15 ms |

三个预算下，COPT 与 HiGHS 的目标值、覆盖率、平均满意度一致。120 万预算下站点方案也一致；144 万预算下存在多个最优解，目标值相同但站点规模方案不同。该算例规模很小，HiGHS 耗时更短；实验目的不是比较求解器性能。

## 实验二：VLSI 布图 MIP

- 实例：4 个模块（1 个 T 型、1 个 L 型、2 个矩形），总面积 24。
- 模型：固定芯片宽 4，最小化高；模块可旋转 0/90/180/270 度；不同模块的矩形子块两两不重叠。
- 结果：COPT 9.0.1 求得高 6、面积 24、死区 0%，达到面积下界；布局无重叠，MIP gap = 0，耗时 97 ms（1 线程）。
- 与启发式结果一致：4×6 布局，面积 24，死区 0%。

## 目录

```text
.
├── copt_site_selection.py       # COPT 选址 MIP，与 HiGHS 对照
├── highs_site_selection.py      # HiGHS 参考实现与算例数据
├── copt_vlsi_p4.py              # COPT 布图 MIP
├── vlsi/
│   ├── poly_models.py           # L/T 型模块的矩形分解
│   └── poly_packer.py           # 子矩形重叠校验
├── results/
│   ├── copt_vs_highs_results.json
│   └── copt_vlsi_p4_results.json
└── requirements.txt
```

## 运行

需要先安装 COPT 9.0 并取得有效许可，默认安装目录为 `D:\COPT\copt90`。如果安装在其他位置，设置环境变量 `COPT_HOME`。默认使用 Python 3.13 的 `coptpy`；其他版本可设置 `COPT_PYVER`。

```powershell
pip install -r requirements.txt
python copt_site_selection.py
python copt_vlsi_p4.py
```

结果会写入 `results/`。

## 说明

- 选址算例使用合成数据，不是真实业务数据；原始 HiGHS 实现来自 [OptiMind](https://github.com/LanFeng-git/OptiMind)。
- 布图算例只针对 4 个模块的 L/T 型实例；完整的 VLSI 布图项目在 [huashubei-b-2026](https://github.com/LanFeng-git/huashubei-b-2026)。
- 这些脚本用于建模与求解器调用练习，不构成对 COPT 与 HiGHS 的性能评测。
