"""混流装配线排产、收敛、目标空间和鲁棒性图表。"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from .data_loader import ProblemData
from .robustness import calc_energy_kwh
from .scheduler import calc_makespan

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_gantt_chart(
    schedule_df: pd.DataFrame,
    title: str = "混流装配线排产甘特图",
) -> Figure:
    """按工位绘制加工与换型时段分离的排产甘特图。"""
    required = {"job_idx", "product_id", "station_idx", "setup_start", "setup_end", "proc_start", "proc_end"}
    missing = required - set(schedule_df.columns)
    if missing:
        raise ValueError(f"排程明细缺少必要字段：{', '.join(sorted(missing))}")
    if schedule_df.empty:
        raise ValueError("排程明细不能为空。")
    products = list(dict.fromkeys(schedule_df["product_id"].astype(str).tolist()))
    cmap = plt.get_cmap("tab20", max(1, len(products)))
    product_colors = {product: cmap(i) for i, product in enumerate(products)}
    stations = sorted(int(x) for x in schedule_df["station_idx"].unique())
    y_map = {station: len(stations) - 1 - i for i, station in enumerate(stations)}
    fig, ax = plt.subplots(figsize=(12, max(3.8, 0.72 * len(stations) + 1.7)))
    bar_height = 0.58
    for row in schedule_df.sort_values(["station_idx", "job_idx"]).itertuples(index=False):
        y = y_map[int(row.station_idx)]
        setup_start, setup_end = float(row.setup_start), float(row.setup_end)
        if setup_end - setup_start > 1e-10:
            ax.add_patch(Rectangle((setup_start, y - bar_height / 2), setup_end - setup_start, bar_height,
                                   facecolor="#d9dde5", edgecolor="#697386", hatch="///", linewidth=0.8,
                                   zorder=2))
        p0, p1 = float(row.proc_start), float(row.proc_end)
        color = product_colors[str(row.product_id)]
        ax.add_patch(Rectangle((p0, y - bar_height / 2), max(p1 - p0, 1e-8), bar_height,
                               facecolor=color, edgecolor="white", linewidth=0.7, zorder=3))
        if p1 - p0 > 0.55:
            ax.text((p0 + p1) / 2, y, f"{row.product_id} · {int(row.job_idx) + 1}",
                    ha="center", va="center", fontsize=7, color="#172033", zorder=4)
    handles = [Patch(facecolor=product_colors[p], edgecolor="white", label=f"产品 {p}") for p in products]
    handles.append(Patch(facecolor="#d9dde5", edgecolor="#697386", hatch="///", label="换型准备（Setup）"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=min(3, len(handles)), frameon=True, framealpha=0.88, fontsize=8)
    ax.set_yticks([y_map[s] for s in stations], [f"M{s + 1}" for s in stations])
    ax.set_ylim(-0.65, len(stations) - 0.35)
    # Rectangle patches do not reliably autoscale the x-axis; set the schedule horizon explicitly.
    max_time = float(schedule_df[["setup_end", "proc_end"]].to_numpy(dtype=float).max())
    ax.set_xlim(0.0, max(1.0, max_time * 1.03))
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("工位")
    ax.set_title(title, loc="left", fontweight="bold", pad=28)
    ax.grid(axis="x", color="#dce2eb", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.14)
    return fig


def plot_convergence_curve(
    penalty_trace: list[dict],
    title: str = "外点罚函数法多阶段收敛曲线",
) -> Figure:
    """展示各递增罚因子阶段的最优罚目标和阶段切换。"""
    if not penalty_trace:
        raise ValueError("penalty_trace 不能为空。")
    rhos = [float(item["rho"]) for item in penalty_trace]
    values = [float(item["penalized_objective"]) for item in penalty_trace]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(range(len(values)), values, marker="o", linewidth=2.2, color="#3066be")
    for i, (rho, value) in enumerate(zip(rhos, values)):
        ax.annotate(f"ρ={rho:g}", (i, value), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)
        if i:
            ax.axvline(i - 0.5, color="#aab4c2", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(values)), [f"阶段 {i + 1}" for i in range(len(values))])
    ax.set_ylabel("罚目标值")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", color="#dce2eb", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _setup_total(sequence: Sequence[int], data: ProblemData) -> float:
    """按某条投产序列累计一个工位的 SDST 换型时间。"""
    if data.setup_matrix is None:
        return 0.0
    seq = np.asarray(sequence, dtype=int)
    return float(sum(data.setup_matrix[a, b] for a, b in zip(seq[:-1], seq[1:])))


def plot_objective_contour(
    sequence: Sequence[int],
    data: ProblemData,
    v_opt: np.ndarray,
    fixed_idx: int = 2,
) -> Figure:
    """绘制前两个工位速度上的能耗等值线、H/D 可行边界和最优点。"""
    speeds = np.asarray(v_opt, dtype=float)
    if speeds.shape != (data.n_stations,):
        raise ValueError("v_opt 长度必须与工位数一致。")
    if data.n_stations < 2:
        # 单工位数据仍提供有效 Figure：横轴变化，纵轴固定为唯一工位速度。
        x = np.linspace(data.v_lo, data.v_hi, 100)
        y = np.linspace(data.v_lo, data.v_hi, 100)
        xx, yy = np.meshgrid(x, y)
        zz = np.empty_like(xx)
        for r in range(xx.shape[0]):
            for c in range(xx.shape[1]):
                zz[r, c] = calc_energy_kwh(np.array([xx[r, c]]), data.load_base,
                                           _setup_total(sequence, data), data.beta)
        fig, ax = plt.subplots(figsize=(7.3, 5.4))
        ax.contourf(xx, yy, zz, levels=18, cmap="viridis")
        ax.plot(speeds[0], speeds[0], marker="*", markersize=15, color="#ffdd57", markeredgecolor="#263238")
        ax.set_xlabel("v0（唯一工位速度）")
        ax.set_ylabel("v0（复制坐标）")
        ax.set_title("单工位能耗（颜色表示 kWh）", loc="left", fontweight="bold")
        fig.tight_layout()
        return fig

    idx = min(max(int(fixed_idx), 2), data.n_stations - 1)
    grid = np.linspace(data.v_lo, data.v_hi, 100)
    v0, v1 = np.meshgrid(grid, grid)
    z = np.empty_like(v0)
    for r in range(v0.shape[0]):
        for c in range(v0.shape[1]):
            candidate = speeds.copy()
            candidate[0], candidate[1] = v0[r, c], v1[r, c]
            z[r, c] = calc_energy_kwh(candidate, data.load_base, _setup_total(sequence, data), data.beta)
    setup_total = _setup_total(sequence, data)
    denominator = data.available_hours - setup_total
    thresholds = data.load_base / denominator if denominator > 0 else np.full(data.n_stations, np.inf)
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    filled = ax.contourf(v0, v1, z, levels=22, cmap="viridis")
    lines = ax.contour(v0, v1, z, levels=11, colors="white", linewidths=0.55, alpha=0.8)
    if data.v_lo <= thresholds[0] <= data.v_hi:
        ax.axvline(max(data.v_lo, thresholds[0]), color="#f5a623", linestyle="--", linewidth=1.6,
                   label=f"M1 容量边界 v0={thresholds[0]:.3f}")
    if data.v_lo <= thresholds[1] <= data.v_hi:
        ax.axhline(max(data.v_lo, thresholds[1]), color="#eb5757", linestyle="--", linewidth=1.6,
                   label=f"M2 容量边界 v1={thresholds[1]:.3f}")
    cmax_grid = np.empty_like(v0)
    for r in range(v0.shape[0]):
        for c in range(v0.shape[1]):
            candidate = speeds.copy()
            candidate[0], candidate[1] = v0[r, c], v1[r, c]
            cmax_grid[r, c] = calc_makespan(sequence, data.processing_times, candidate, data.setup_matrix)
    if np.nanmin(cmax_grid) <= data.due_date <= np.nanmax(cmax_grid):
        ax.contour(v0, v1, cmax_grid, levels=[data.due_date], colors=["#f7f7f7"],
                   linestyles=["--"], linewidths=1.8)
    ax.plot(speeds[0], speeds[1], marker="*", markersize=16, color="#fff176", markeredgecolor="#172033",
            label="两阶段优化解")
    ax.set_xlabel("工位 M1 速度系数 v0")
    ax.set_ylabel("工位 M2 速度系数 v1")
    ax.set_title("能耗等值线与 H/D 可行边界", loc="left", fontweight="bold")
    ax.legend(loc="best", framealpha=0.92)
    fig.colorbar(filled, ax=ax, label="实际能耗（kWh）", pad=0.025, shrink=0.88)
    fig.tight_layout()
    return fig


def plot_robustness_hist(
    cmax_samples: np.ndarray,
    t_max: float | None = None,
    title: str = "蒙特卡洛工时波动完工时间分布",
    *, deadline: float | None = None,
) -> Figure:
    """绘制 Cmax 分布、均值、95% 分位数和订单交期红线。"""
    samples = np.asarray(cmax_samples, dtype=float)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("cmax_samples 必须为有限的非空一维数组。")
    if deadline is not None and t_max is not None and not np.isclose(deadline, t_max):
        raise ValueError("t_max 与 deadline 冲突。")
    due = deadline if deadline is not None else t_max
    if due is None:
        raise ValueError("必须提供订单交期 deadline。")
    mean = float(np.mean(samples))
    p95 = float(np.percentile(samples, 95))
    on_time = float(np.mean(samples <= due)) * 100.0
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.hist(samples, bins=min(30, max(8, int(np.sqrt(samples.size)))), color="#5790d2", alpha=0.78,
            edgecolor="white", density=True)
    ax.axvline(due, color="#d64545", linestyle="--", linewidth=2, label=f"订单交期 D={due:.1f} h")
    ax.axvline(p95, color="#e39b2e", linestyle="-.", linewidth=1.8, label=f"95% 分位数={p95:.2f} h")
    ax.axvline(mean, color="#315f9b", linestyle=":", linewidth=2, label=f"均值={mean:.2f} h")
    ax.text(0.98, 0.94, f"按期完工率  {on_time:.1f}%", transform=ax.transAxes, ha="right", va="top",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cbd4df"})
    ax.set_xlabel("最大完工时间 Cmax（h）")
    ax.set_ylabel("概率密度")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#dce2eb", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
