"""默认与扩展算例的四类可视化非空 Figure 冒烟测试。"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_problem
from src.optimizer import optimize_sequence
from src.robustness import monte_carlo_eval
from src.scheduler import schedule_details
from src.visualizer import (plot_convergence_curve, plot_gantt_chart,
                            plot_objective_contour, plot_robustness_hist)


def _assert_figure_renders(figure) -> None:
    """确认图表含坐标轴且可渲染成非空 PNG。"""
    assert figure is not None
    assert figure.axes
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    assert buffer.getbuffer().nbytes > 100
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_visualizer_figures_for_default_and_large_cases() -> None:
    """四个绘图函数在默认和 24 件 SDST 算例下均可生成图像。"""
    cases = [
        (ROOT / "data" / "default_case.csv", 24.0),
        (ROOT / "data" / "large_case_sdst.csv", 65.0),
    ]
    trace = [
        {"rho": 1.0, "penalized_objective": 80.0},
        {"rho": 10.0, "penalized_objective": 55.0},
        {"rho": 100.0, "penalized_objective": 49.0},
        {"rho": 1000.0, "penalized_objective": 48.5},
    ]
    for case_path, t_max in cases:
        data = load_problem(case_path, t_max=t_max)
        sequence, _ = optimize_sequence(data, seed=42, max_iter=1500)
        speeds = np.ones(data.n_stations)
        detail_df = pd.DataFrame(schedule_details(sequence, data.processing_times, speeds,
                                                   data.setup_matrix, data.product_ids))
        samples = np.asarray(monte_carlo_eval(sequence, speeds, data.processing_times,
                                              data.setup_matrix, t_max, n_sim=40)["cmax_samples"])
        figures = [
            plot_gantt_chart(detail_df),
            plot_convergence_curve(trace),
            plot_objective_contour(sequence, data, speeds),
            plot_robustness_hist(samples, t_max),
        ]
        for figure in figures:
            _assert_figure_renders(figure)
