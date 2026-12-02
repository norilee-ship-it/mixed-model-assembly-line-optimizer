"""Sprint 1 默认算例、规模边界和扩展算例验收。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_problem, validate_problem
from src.optimizer import (exterior_penalty_opt, objective_f0, optimize_sequence,
                           slsqp_opt, verify_kkt)
from src.robustness import monte_carlo_eval
from src.scheduler import calc_makespan


def test_default_case_benchmarks() -> None:
    """核验默认算例序列、目标函数、速度边界和连续优化。"""
    data = load_problem(ROOT / "data" / "default_case.csv")
    fcfs = np.array([0, 0, 0, 1, 1, 2, 2])
    known_best = np.array([0, 0, 1, 0, 1, 2, 2])
    assert calc_makespan(fcfs, data.processing_times) == 26.0
    assert calc_makespan(known_best, data.processing_times) == 25.0
    seq, info = optimize_sequence(data)
    assert info["method"] == "exhaustive"
    assert np.array_equal(seq, known_best)
    assert calc_makespan(seq, data.processing_times) == 25.0
    assert abs(objective_f0(known_best, np.ones(3), data) - 49.0) < 1e-4
    assert abs(objective_f0(known_best, np.full(3, 0.85), data) - 44.1508) < 1e-2
    assert abs(data.load_base[0] / data.t_max - 0.875) < 1e-12
    penalty = exterior_penalty_opt(known_best, data)
    constrained = slsqp_opt(known_best, data)
    v_pen = np.asarray(penalty["speeds"]); v_slsqp = np.asarray(constrained["speeds"])
    assert constrained["success"]
    assert np.max(np.abs(v_pen - v_slsqp)) < 1.5e-2
    assert abs(v_slsqp[0] - 0.875) < 1e-3
    assert abs(v_slsqp[1] - 0.85) < 1e-3
    kkt = verify_kkt(known_best, v_slsqp, data)
    assert np.asarray(kkt["constraint_multipliers"])[0] > 0
    assert float(kkt["complementarity_error"]) < 1e-4


def test_large_case_sdst_and_monte_carlo() -> None:
    """核验 24 件 SDST 算例调用 SA 并完成 500 次鲁棒性仿真。"""
    data = load_problem(ROOT / "data" / "large_case_sdst.csv", t_max=65.0)
    setup = data.setup_matrix
    assert setup is not None and np.any(setup > 0)
    assert data.n_jobs == 24
    start = time.perf_counter()
    seq, info = optimize_sequence(data)
    speed_result = slsqp_opt(seq, data)
    elapsed = time.perf_counter() - start
    assert info["method"] == "simulated_annealing"
    assert len(seq) == 24 and all(np.count_nonzero(seq == i) == data.demand[i] for i in range(data.n_products))
    assert speed_result["success"]
    assert elapsed < 5.0
    robust = monte_carlo_eval(seq, np.asarray(speed_result["speeds"]), data.processing_times,
                              setup, data.t_max, n_sim=500, seed=42)
    assert 0.0 <= float(robust["on_time_rate"]) <= 1.0
    assert len(np.asarray(robust["cmax_samples"])) == 500


def test_validation_boundaries() -> None:
    """确保产品、工位和负荷规模超界时给出明确错误。"""
    try:
        validate_problem(["A"], np.array([101]), np.ones((1, 1)))
    except ValueError as exc:
        assert "L ≤ 100" in str(exc)
    else:
        raise AssertionError("超出总工件数边界时应报错。")


if __name__ == "__main__":
    test_default_case_benchmarks()
    test_large_case_sdst_and_monte_carlo()
    test_validation_boundaries()
    print("Sprint 1 benchmark checks passed.")
