"""工时扰动鲁棒性评估与绿色 KPI 测算。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .scheduler import calc_makespan


def monte_carlo_eval(
    sequence: Sequence[int],
    speeds: np.ndarray,
    processing_times: np.ndarray,
    setup_matrix: np.ndarray | None,
    t_max: float | None = None,
    noise_level: float = 0.08,
    n_sim: int = 500,
    seed: int = 42,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """为每件工序工时叠加独立均匀扰动并统计准时完工率。"""
    if deadline is not None and t_max is not None and not np.isclose(deadline, t_max):
        raise ValueError("旧参数 t_max 与 deadline 冲突。")
    due = deadline if deadline is not None else t_max
    if due is None or not np.isfinite(due) or due <= 0:
        raise ValueError("必须提供有限正数 deadline。")
    if not 0 <= noise_level < 1 or n_sim <= 0:
        raise ValueError("noise_level 必须位于 [0,1)，n_sim 必须为正整数。")
    rng = np.random.default_rng(seed)
    base = np.asarray(processing_times, dtype=float)
    samples = np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        perturbed = base * (1.0 + rng.uniform(-noise_level, noise_level, size=base.shape))
        samples[i] = calc_makespan(sequence, perturbed, speeds, setup_matrix)
    return {"on_time_rate": float(np.mean(samples <= due)), "deadline": float(due),
            "mean_cmax": float(np.mean(samples)), "p95_cmax": float(np.percentile(samples, 95)),
            "cmax_samples": samples}


def calc_green_kpis(
    speeds: np.ndarray,
    load_base: np.ndarray,
    setup_time_per_station: float,
    beta: float = 8.0,
    elec_price: float = 0.85,
    carbon_factor: float = 0.5703,
) -> dict[str, float]:
    """按额定功率 beta kW 与速度立方计算单班耗电、节电费和减排。"""
    v = np.asarray(speeds, dtype=float)
    base = np.asarray(load_base, dtype=float)
    if v.ndim != 1 or base.shape != v.shape or np.any(v <= 0) or np.any(base < 0):
        raise ValueError("速度和基准负荷必须是同长度一维数组，速度为正、负荷非负。")
    if setup_time_per_station < 0 or beta < 0 or elec_price < 0 or carbon_factor < 0:
        raise ValueError("换型时间、beta、电价和碳排系数必须非负。")
    e_base = float(np.sum(beta * (np.ones_like(v) ** 3) * (base + setup_time_per_station)))
    e_optimized = calc_energy_kwh(v, base, setup_time_per_station, beta)
    saved = e_base - e_optimized
    return {"baseline_energy_kwh": e_base, "optimized_energy_kwh": e_optimized,
            "energy_saved_kwh": saved,
            "energy_saving_rate_pct": 100.0 * saved / e_base if e_base > 0 else 0.0,
            "cost_saved_yuan": saved * elec_price,
            "carbon_reduced_kg": saved * carbon_factor}


def calc_energy_kwh(
    speeds: np.ndarray, load_base: np.ndarray, setup_time_per_station: float, beta: float = 8.0
) -> float:
    """与绿色 KPI 同口径的实际加工及换型能耗（不含待机能耗）。"""
    v = np.asarray(speeds, dtype=float)
    base = np.asarray(load_base, dtype=float)
    if (v.ndim != 1 or base.shape != v.shape or not np.all(np.isfinite(v))
            or not np.all(np.isfinite(base)) or np.any(v <= 0) or np.any(base < 0)
            or not np.isfinite(setup_time_per_station) or setup_time_per_station < 0
            or not np.isfinite(beta) or beta < 0):
        raise ValueError("能耗输入须为有限值，速度为正，负荷、换型时间和 beta 非负。")
    return float(np.sum(beta * v**3 * (base / v + float(setup_time_per_station))))
