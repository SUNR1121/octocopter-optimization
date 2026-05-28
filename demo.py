"""DESDEO 演示脚本 - 含可视化结果图

展示多目标优化的核心功能并生成 Pareto 前沿图。
"""
import numpy as np

# ============================================================
# 1. 加载测试问题
# ============================================================
print("=" * 60)
print("1. DTLZ2 问题 — 3目标 Pareto 前沿")
print("=" * 60)

from desdeo.problem.testproblems import dtlz2
from desdeo.emo.methods.EAs import rvea, nsga3

problem = dtlz2(n_objectives=3, n_variables=12)
print(f"决策变量: {len(problem.variables)}, 目标: {len(problem.objectives)}")

# ============================================================
# 2. RVEA 演化算法求 Pareto 前沿
# ============================================================
print("\n求解 Pareto 前沿 (RVEA, 100代)...")
evo_solver, _ = rvea(problem=problem, n_generations=100)
rvea_results = evo_solver()
rvea_obj = rvea_results.optimal_outputs
print(f"获得 {len(rvea_obj)} 个非支配解")

# ============================================================
# 3. NSGA-III 对比
# ============================================================
print("\n求解 Pareto 前沿 (NSGA-III, 50代)...")
nsga_solver, _ = nsga3(problem=dtlz2(n_objectives=3, n_variables=12), n_generations=50)
nsga_results = nsga_solver()
nsga_obj = nsga_results.optimal_outputs
print(f"获得 {len(nsga_obj)} 个非支配解")

# ============================================================
# 4. 可视化 — 3D Pareto 前沿 + 2D 投影
# ============================================================
print("\n生成可视化图表...")

import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=1, cols=2,
    specs=[[{"type": "scatter3d"}, {"type": "scatter"}]],
    subplot_titles=("RVEA — 3D Pareto 前沿 (DTLZ2)", "NSGA-III — 2D 投影"),
    horizontal_spacing=0.08,
)

# 3D scatter for RVEA
fig.add_trace(
    go.Scatter3d(
        x=rvea_obj["f_1"], y=rvea_obj["f_2"], z=rvea_obj["f_3"],
        mode="markers",
        marker=dict(size=3, color=rvea_obj["f_3"], colorscale="Viridis", opacity=0.8),
        name="RVEA",
    ),
    row=1, col=1,
)

# 2D projection for NSGA-III (f1 vs f2 colored by f3)
fig.add_trace(
    go.Scatter(
        x=nsga_obj["f_1"], y=nsga_obj["f_2"],
        mode="markers",
        marker=dict(size=6, color=nsga_obj["f_3"], colorscale="Plasma", opacity=0.8, colorbar=dict(title="f_3")),
        name="NSGA-III",
    ),
    row=1, col=2,
)

fig.update_layout(
    title="DESDEO — 多目标优化 Pareto 前沿可视化",
    height=550,
    showlegend=False,
)
fig.update_xaxes(title_text="f_1")
fig.update_yaxes(title_text="f_2")

fig.show()

# ============================================================
# 5. 河流污染问题 — 平行坐标图
# ============================================================
print("\n" + "=" * 60)
print("2. 河流污染问题 — 平行坐标图")
print("=" * 60)

from desdeo.problem.testproblems import river_pollution_problem
from desdeo.tools import ScipyMinimizeSolver

river = river_pollution_problem()
print(f"目标: {[obj.name for obj in river.objectives]}")

# 分别优化每个目标得到极端解
extreme_solutions = {}
for obj in river.objectives:
    solver = ScipyMinimizeSolver(river)
    result = solver.solve(f"{obj.symbol}_min")
    extreme_solutions[obj.symbol] = result.optimal_objectives
    print(f"  优化 {obj.symbol}: { {k: f'{v:.4f}' for k, v in result.optimal_objectives.items()} }")

# 用 RVEA 求 Pareto 前沿
river_evo, _ = rvea(problem=river, n_generations=100)
river_results = river_evo()
river_obj = river_results.optimal_outputs
print(f"\nRVEA 获得 {len(river_obj)} 个非支配解")

# 平行坐标图
obj_cols = [c for c in river_obj.columns if c.startswith("f_")]

fig2 = go.Figure()
fig2.add_trace(go.Parcoords(
    line=dict(
        color=river_obj[obj_cols[0]],
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title=obj_cols[0]),
    ),
    dimensions=[dict(label=col, values=river_obj[col]) for col in obj_cols],
))

fig2.update_layout(
    title="河流污染问题 — Pareto 前沿平行坐标图",
    height=500,
)

# 保存为 HTML 文件
import os

output_dir = os.path.dirname(os.path.abspath(__file__))
pareto_html = os.path.join(output_dir, "pareto_front.html")
parallel_html = os.path.join(output_dir, "parallel_coords.html")

fig.write_html(pareto_html)
fig2.write_html(parallel_html)

print(f"\n图表已保存:")
print(f"  {pareto_html}")
print(f"  {parallel_html}")

# 自动在浏览器中打开
os.startfile(pareto_html)
print("Pareto 前沿图已在浏览器中打开。")
