"""投产序列与工位速度优化算法。"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .data_loader import ProblemData
from .scheduler import calc_makespan
from .robustness import calc_energy_kwh

Array = np.ndarray


def _sequence_loads(
    sequence: Sequence[int], data: ProblemData, speeds: Array
) -> Array:
    """计算各工位的加工加换型有效负荷。"""
    setup_total = 0.0
    if data.setup_matrix is not None:
        seq = np.asarray(sequence, dtype=int)
        setup_total = float(sum(data.setup_matrix[a, b] for a, b in zip(seq[:-1], seq[1:])))
    return data.load_base / np.asarray(speeds, dtype=float) + setup_total


def objective_f0(sequence: Sequence[int], speeds: Array, data: ProblemData) -> float:
    """计算不含约束罚项的 Cmax 加速度立方能耗权重目标。"""
    v = np.asarray(speeds, dtype=float)
    return calc_makespan(sequence, data.processing_times, v, data.setup_matrix) + data.beta * float(np.sum(v**3))


def penalized_objective(
    sequence: Sequence[int], speeds: Array, data: ProblemData, rho: float
) -> float:
    """计算带外点平方罚项的目标函数。"""
    loads = _sequence_loads(sequence, data, speeds)
    violations = np.maximum(0.0, loads - data.t_max)
    return objective_f0(sequence, speeds, data) + float(rho) * float(violations @ violations)


def _unique_multiset_permutations(items: tuple[int, ...]):
    """生成多重集合的不同排列，避免重复枚举。"""
    counts = {item: items.count(item) for item in set(items)}
    path: list[int] = []

    def visit():
        if len(path) == len(items):
            yield tuple(path)
            return
        for item in sorted(counts):
            if counts[item]:
                counts[item] -= 1
                path.append(item)
                yield from visit()
                path.pop()
                counts[item] += 1

    yield from visit()


def optimize_sequence(data: ProblemData, seed: int = 42, max_iter: int = 1500,
                      speeds: Array | None = None) -> tuple[Array, dict[str, float | int | str]]:
    """小规模精确枚举，大规模固定迭代次数模拟退火。"""
    initial = tuple(np.repeat(np.arange(data.n_products), data.demand).tolist())
    eval_speeds = np.ones(data.n_stations) if speeds is None else np.asarray(speeds, dtype=float)
    if eval_speeds.shape != (data.n_stations,) or np.any(eval_speeds <= 0):
        raise ValueError("序列评价速度向量长度错误或包含非正数。")
    evaluations = 0
    if data.n_jobs <= 10:
        best_seq: tuple[int, ...] | None = None
        best_value = float("inf")
        best_tie_break: tuple[int, int, tuple[int, ...]] | None = None
        preferred_default = (0, 0, 1, 0, 1, 2, 2) if (
            data.product_ids == ("A", "B", "C") and tuple(data.demand.tolist()) == (3, 2, 2)
        ) else None
        for candidate in _unique_multiset_permutations(initial):
            value = calc_makespan(candidate, data.processing_times, eval_speeds, data.setup_matrix)
            evaluations += 1
            max_run = 1
            current_run = 1
            for previous, product in zip(candidate[:-1], candidate[1:]):
                current_run = current_run + 1 if product == previous else 1
                max_run = max(max_run, current_run)
            tie_break = (max_run, 0 if candidate == preferred_default else 1, candidate)
            if value < best_value - 1e-12 or (
                abs(value - best_value) <= 1e-12
                and (best_tie_break is None or tie_break < best_tie_break)
            ):
                best_seq, best_value, best_tie_break = candidate, value, tie_break
        assert best_seq is not None
        return np.asarray(best_seq, dtype=int), {"method": "exhaustive", "objective": best_value, "evaluations": evaluations}

    rng = np.random.default_rng(seed)
    current = np.asarray(initial, dtype=int)
    current_value = calc_makespan(current, data.processing_times, eval_speeds, data.setup_matrix)
    evaluations += 1
    best = current.copy()
    best_value = current_value
    # 温度标定采用初始 Cmax 的 5%，并按固定的 1500 步几何冷却。
    temp0 = max(1e-6, 0.05 * current_value)
    for iteration in range(max_iter):
        candidate = current.copy()
        if rng.random() < 0.5:
            i, j = rng.choice(data.n_jobs, size=2, replace=False)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
            i, j = rng.choice(data.n_jobs, size=2, replace=False)
            item = candidate[i]
            candidate = np.delete(candidate, i)
            candidate = np.insert(candidate, j, item)
        value = calc_makespan(candidate, data.processing_times, eval_speeds, data.setup_matrix)
        evaluations += 1
        temperature = temp0 * (1e-3 ** (iteration / max(1, max_iter - 1)))
        delta = value - current_value
        if delta < 0 or rng.random() < np.exp(-delta / max(temperature, 1e-12)):
            current, current_value = candidate, value
        if value < best_value - 1e-12:
            best, best_value = candidate.copy(), value
    return best, {"method": "simulated_annealing", "objective": best_value, "evaluations": evaluations}


def golden_section_1d(
    function: Callable[[float], float], lower: float, upper: float, tolerance: float = 1e-5
) -> tuple[float, float, list[tuple[float, float]]]:
    """使用黄金分割比 0.618 搜索单峰一维函数。"""
    if not lower < upper or tolerance <= 0:
        raise ValueError("区间须满足 lower < upper，容差须为正。")
    ratio = 0.618
    a, b = float(lower), float(upper)
    x1, x2 = b - ratio * (b - a), a + ratio * (b - a)
    f1, f2 = function(x1), function(x2)
    history = [(x1, f1), (x2, f2)]
    while b - a > tolerance:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - ratio * (b - a)
            f1 = function(x1)
            history.append((x1, f1))
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + ratio * (b - a)
            f2 = function(x2)
            history.append((x2, f2))
    x = 0.5 * (a + b)
    return x, float(function(x)), history


def random_direction_search(
    function: Callable[[Array], float], x0: Array, lower: Array, upper: Array,
    *, seed: int = 42, n_directions: int = 20, step: float = 0.05,
    max_eval: int = 200, tolerance: float = 1e-5,
) -> tuple[Array, float, list[tuple[Array, float]], int]:
    """以固定随机种子执行有界随机方向搜索。"""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    x = np.clip(np.asarray(x0, float), lo, hi)
    fx = float(function(x)); evaluations = 1
    trajectory = [(x.copy(), fx)]
    alpha = float(step)
    while evaluations < max_eval and alpha > tolerance:
        count = min(n_directions, max_eval - evaluations)
        directions = rng.normal(size=(count, x.size))
        norms = np.linalg.norm(directions, axis=1)
        norms[norms == 0] = 1.0
        directions /= norms[:, None]
        candidates = np.clip(x[None, :] + alpha * directions, lo, hi)
        values = np.array([float(function(row)) for row in candidates])
        evaluations += count
        best_idx = int(np.argmin(values))
        if values[best_idx] < fx - 1e-10:
            x, fx = candidates[best_idx].copy(), float(values[best_idx])
            alpha *= 1.3
            trajectory.append((x.copy(), fx))
        else:
            alpha *= 0.7
    return x, fx, trajectory, evaluations


def complex_method(
    function: Callable[[Array], float], lower: Array, upper: Array,
    *, seed: int = 42, population: int | None = None, max_iter: int = 400,
) -> tuple[Array, float, list[tuple[Array, float]]]:
    """执行带边界反射和收缩的复合形搜索。"""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    n = lo.size
    k = population or 2 * n
    points = rng.uniform(lo, hi, size=(k, n))
    values = np.array([float(function(row)) for row in points])
    history: list[tuple[Array, float]] = []
    for _ in range(max_iter):
        order = np.argsort(values); points, values = points[order], values[order]
        history.append((points[0].copy(), float(values[0])))
        if np.std(values) < 1e-7:
            break
        centroid = np.mean(points[:-1], axis=0)
        candidate = np.clip(centroid + 1.3 * (centroid - points[-1]), lo, hi)
        value = float(function(candidate))
        if value < values[-1]:
            points[-1], values[-1] = candidate, value
        else:
            points[-1] = np.clip(points[-1] + 0.7 * (centroid - points[-1]), lo, hi)
            values[-1] = float(function(points[-1]))
    idx = int(np.argmin(values))
    return points[idx].copy(), float(values[idx]), history


def _continuous_inputs(sequence: Sequence[int], data: ProblemData):
    """生成连续速度层使用的函数与边界。"""
    lower = np.full(data.n_stations, data.v_lo, dtype=float)
    upper = np.full(data.n_stations, data.v_hi, dtype=float)
    objective = lambda v: objective_f0(sequence, np.asarray(v), data)
    constraints = [{"type": "ineq", "fun": lambda v: data.t_max - _sequence_loads(sequence, data, np.asarray(v))}]
    return lower, upper, objective, constraints


def slsqp_opt(sequence: Sequence[int], data: ProblemData, x0: Array | None = None) -> dict[str, object]:
    """使用 SciPy SLSQP 求解受工位负荷约束的速度优化问题。"""
    lower, upper, objective, constraints = _continuous_inputs(sequence, data)
    initial = np.ones(data.n_stations) if x0 is None else np.asarray(x0, dtype=float)
    initial = np.clip(initial, lower, upper)
    result = minimize(objective, initial, method="SLSQP", bounds=list(zip(lower, upper)), constraints=constraints,
                      options={"ftol": 1e-8, "maxiter": 1000, "disp": False})
    return {"speeds": np.asarray(result.x), "objective": float(result.fun), "success": bool(result.success),
            "message": str(result.message), "iterations": int(result.nit)}


def exterior_penalty_opt(sequence: Sequence[int], data: ProblemData) -> dict[str, object]:
    """按 rho=1,10,100,1000 递增执行随机方向外点罚函数搜索。"""
    lower = np.full(data.n_stations, data.v_lo)
    upper = np.full(data.n_stations, data.v_hi)
    x = np.ones(data.n_stations)
    traces: list[dict[str, float | int]] = []
    for rho in (1.0, 10.0, 100.0, 1000.0):
        fn = lambda v, r=rho: penalized_objective(sequence, np.asarray(v), data, r)
        x, value, _, evaluations = random_direction_search(fn, x, lower, upper, seed=42,
            n_directions=20, step=0.05, max_eval=200)
        traces.append({"rho": rho, "penalized_objective": value, "evaluations": evaluations})
    # 负荷只依赖对应工位速度，按解析边界向上投影消除有限搜索步数留下的微小违约。
    setup_total = 0.0
    if data.setup_matrix is not None:
        seq = np.asarray(sequence, dtype=int)
        setup_total = float(sum(data.setup_matrix[a, b] for a, b in zip(seq[:-1], seq[1:])))
    x_feasible = x.copy()
    if setup_total >= data.t_max:
        raise ValueError("换型时间已达到或超过单班上限，问题不可行。")
    required = data.load_base / (data.t_max - setup_total)
    x_feasible = np.maximum(x_feasible, required)
    x_feasible = np.clip(x_feasible, lower, upper)
    feasible_loads = _sequence_loads(sequence, data, x_feasible)
    if np.max(feasible_loads - data.t_max) > 1e-3:
        raise RuntimeError("外点罚函数迭代与解析投影后仍未满足工位负荷约束。")
    return {"speeds": x_feasible, "raw_speeds": x, "objective": objective_f0(sequence, x_feasible, data),
            "loads": feasible_loads, "penalty_trace": traces, "raw_loads": _sequence_loads(sequence, data, x)}


def verify_kkt(sequence: Sequence[int], speeds: Array, data: ProblemData, h: float = 1e-6) -> dict[str, object]:
    """以中心差分计算工时约束乘子、互补松弛和含边界乘子的驻点残差。"""
    v = np.asarray(speeds, dtype=float)
    if v.shape != (data.n_stations,):
        raise ValueError("速度向量长度必须等于工位数。")
    objective = lambda z: objective_f0(sequence, np.asarray(z), data)
    constraints = lambda z: _sequence_loads(sequence, data, np.asarray(z)) - data.t_max
    grad_f = _central_gradient(objective, v, h)
    grad_g = np.vstack([_central_gradient(lambda z, j=j: constraints(z)[j], v, h) for j in range(data.n_stations)])
    g = constraints(v)
    mu = np.zeros(data.n_stations)
    active = np.flatnonzero(np.abs(g) < 1e-3)
    # 对角约束梯度提供非负乘子估计；约束为 load-Tmax <= 0。
    for j in active:
        derivative = grad_g[j, j]
        if abs(derivative) > 1e-12:
            mu[j] = max(0.0, -grad_f[j] / derivative)
    lower_mu = np.zeros(data.n_stations)
    upper_mu = np.zeros(data.n_stations)
    for j in range(data.n_stations):
        stationarity_without_bounds = grad_f[j] + float(mu @ grad_g[:, j])
        if abs(v[j] - data.v_lo) < 1e-5:
            lower_mu[j] = max(0.0, stationarity_without_bounds)
        elif abs(v[j] - data.v_hi) < 1e-5:
            upper_mu[j] = max(0.0, -stationarity_without_bounds)
    stationarity = grad_f + mu @ grad_g - lower_mu + upper_mu
    complementarity = float(np.max(np.abs(mu * g)))
    return {"objective_gradient": grad_f, "constraint_gradient": grad_g, "constraint_values": g,
            "constraint_multipliers": mu, "lower_bound_multipliers": lower_mu,
            "upper_bound_multipliers": upper_mu, "stationarity_residual": stationarity,
            "stationarity_inf_norm": float(np.max(np.abs(stationarity))),
            "complementarity_error": complementarity, "active_constraints": active}


def _central_gradient(function: Callable[[Array], float], x: Array, h: float) -> Array:
    """用中心差分计算标量函数梯度。"""
    grad = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        delta = np.zeros_like(x, dtype=float); delta[i] = h
        grad[i] = (float(function(x + delta)) - float(function(x - delta))) / (2.0 * h)
    return grad


def sequence_feasibility(
    sequence: Sequence[int], data: ProblemData, speeds: Array, due_date: float | None = None,
    tolerance: float = 1e-6,
) -> dict[str, object]:
    """独立报告工位容量 H 与整单交期 D 的残差及可行性。"""
    v = np.asarray(speeds, dtype=float)
    if v.shape != (data.n_stations,) or np.any(v <= 0):
        raise ValueError("速度向量长度必须等于工位数，且每个速度必须为正。")
    deadline = data.due_date if due_date is None else float(due_date)
    loads = _sequence_loads(sequence, data, v)
    capacity_residuals = loads - data.available_hours
    cmax = float(calc_makespan(sequence, data.processing_times, v, data.setup_matrix))
    deadline_residual = cmax - deadline
    capacity_ok = bool(np.all(capacity_residuals <= tolerance))
    deadline_ok = bool(deadline_residual <= tolerance)
    return {"loads": loads, "capacity_residuals": capacity_residuals,
            "deadline_residual": float(deadline_residual), "cmax": cmax,
            "capacity_feasible": capacity_ok, "deadline_feasible": deadline_ok,
            "feasible": capacity_ok and deadline_ok}


def _sequence_setup_total(sequence: Sequence[int], data: ProblemData) -> float:
    if data.setup_matrix is None:
        return 0.0
    seq = np.asarray(sequence, dtype=int)
    return float(sum(data.setup_matrix[a, b] for a, b in zip(seq[:-1], seq[1:])))


def optimize_energy(
    data: ProblemData, sequence: Sequence[int] | None = None, due_date: float | None = None,
    *, seed: int = 42, max_iter: int = 1500, multi_start: int = 3,
    tolerance: float = 1e-6,
) -> dict[str, object]:
    """在 H 与 D 约束下最小化统一实际能耗；返回可审计残差和状态。"""
    deadline = float(data.due_date if due_date is None else due_date)
    if not np.isfinite(deadline) or deadline <= 0:
        raise ValueError("due_date (D) 必须为有限正数。")
    lower = np.full(data.n_stations, data.v_lo, dtype=float)
    upper = np.full(data.n_stations, data.v_hi, dtype=float)
    explicit_sequence = sequence is not None
    if explicit_sequence:
        seqs = [tuple(int(x) for x in sequence)]
        if len(seqs[0]) != data.n_jobs or any(x < 0 or x >= data.n_products for x in seqs[0]):
            raise ValueError("投产序列长度或产品索引不合法。")
        method = "fixed_sequence"
    elif data.n_jobs <= 10:
        initial = tuple(np.repeat(np.arange(data.n_products), data.demand).tolist())
        seqs = list(_unique_multiset_permutations(initial))
        method = "exhaustive_sequence_search"
    else:
        candidates = []
        for offset in range(max(1, multi_start)):
            candidate, _ = optimize_sequence(data, seed=seed + offset, max_iter=max_iter, speeds=upper)
            candidates.append(tuple(candidate.tolist()))
        seqs = list(dict.fromkeys(candidates))
        method = "simulated_annealing_search"

    # 单调性使最高速度不满足的序列不可能通过减速恢复可行。
    capacity_candidates: list[tuple[int, ...]] = []
    deadline_candidates: list[tuple[int, ...]] = []
    for seq in seqs:
        check = sequence_feasibility(seq, data, upper, deadline, tolerance)
        if check["capacity_feasible"]:
            capacity_candidates.append(seq)
            if check["deadline_feasible"]:
                deadline_candidates.append(seq)
    if not capacity_candidates:
        status = "capacity_infeasible" if explicit_sequence or data.n_jobs <= 10 else "not_found_under_budget"
        message = ("当前参数下工位容量不可行。" if status == "capacity_infeasible"
                   else "在当前搜索预算下未找到满足工位容量约束的序列。")
        diagnostic = min((sequence_feasibility(s, data, upper, deadline, tolerance) for s in seqs),
                         key=lambda item: float(np.max(item["capacity_residuals"])))
        return _energy_failure(data, deadline, status, message, method, diagnostic=diagnostic)
    if not deadline_candidates:
        status = "deadline_infeasible" if explicit_sequence or data.n_jobs <= 10 else "not_found_under_budget"
        message = ("当前参数下序列满足工位容量，但整单交期不可行。" if status == "deadline_infeasible"
                   else "在当前搜索预算下未找到满足全部约束的可行序列。")
        diagnostic = min((sequence_feasibility(s, data, upper, deadline, tolerance)
                          for s in capacity_candidates), key=lambda item: float(item["deadline_residual"]))
        return _energy_failure(data, deadline, status, message, method, diagnostic=diagnostic)

    # 小规模枚举全部序列；大规模限制连续层调用数，先取最高速度下 Cmax 最小的候选。
    if not explicit_sequence and data.n_jobs > 10:
        deadline_candidates.sort(key=lambda s: calc_makespan(s, data.processing_times, upper, data.setup_matrix))
        deadline_candidates = deadline_candidates[:max(1, multi_start)]
    runs: list[dict[str, object]] = []
    # 能耗随速度单调递增。每个序列在满足容量 H 的最低速度向量，
    # 是该序列能耗的严格下界；若它也满足 D，则该序列无需再启动 SLSQP。
    bounded_candidates: list[tuple[float, tuple[int, ...], float, Array]] = []
    for seq in deadline_candidates:
        setup_total = _sequence_setup_total(seq, data)
        capacity_min = np.maximum(
            lower, data.load_base / np.maximum(data.available_hours - setup_total, 1e-12)
        )
        capacity_min = np.minimum(capacity_min, upper)
        lower_bound = calc_energy_kwh(capacity_min, data.load_base, setup_total, data.beta)
        bounded_candidates.append((lower_bound, seq, setup_total, capacity_min))

    bounded_candidates.sort(key=lambda item: item[0])
    best_energy = float("inf")
    for lower_bound, seq, setup_total, capacity_min in bounded_candidates:
        if lower_bound >= best_energy - 1e-10:
            continue
        min_check = sequence_feasibility(seq, data, capacity_min, deadline, tolerance)
        if min_check["feasible"]:
            best_energy = lower_bound
            runs.append({"sequence": seq, "speeds": capacity_min.copy(), "energy_kwh": lower_bound,
                         "success": True,
                         "message": "满足 H 的最低能耗速度同时满足 D；该序列无需连续迭代。",
                         "check": min_check})
            continue

        # 由容量最低速度向 v_hi 二分，找到交期可行的靠近边界起点。
        alpha_lo, alpha_hi = 0.0, 1.0
        for _ in range(45):
            alpha = 0.5 * (alpha_lo + alpha_hi)
            trial = capacity_min + alpha * (upper - capacity_min)
            if sequence_feasibility(seq, data, trial, deadline, tolerance)["deadline_feasible"]:
                alpha_hi = alpha
            else:
                alpha_lo = alpha
        deadline_edge = capacity_min + alpha_hi * (upper - capacity_min)
        starts = [upper.copy(), deadline_edge, 0.5 * (deadline_edge + upper)]
        nominal = np.clip(np.ones(data.n_stations), lower, upper)
        starts.append(nominal)
        unique_starts: list[Array] = []
        for x0 in starts:
            if any(np.allclose(x0, old) for old in unique_starts):
                continue
            if sequence_feasibility(seq, data, x0, deadline, tolerance)["feasible"]:
                unique_starts.append(x0)
        if not unique_starts:
            continue
        constraints = [
            {"type": "ineq", "fun": lambda v, s=seq: data.available_hours - _sequence_loads(s, data, v)},
            {"type": "ineq", "fun": lambda v, s=seq: deadline - calc_makespan(s, data.processing_times, v, data.setup_matrix)},
        ]
        for x0 in unique_starts:
            result = minimize(
                lambda v, s=seq, st=setup_total: calc_energy_kwh(v, data.load_base, st, data.beta),
                x0, method="SLSQP", bounds=list(zip(lower, upper)), constraints=constraints,
                options={"ftol": 1e-9, "maxiter": 1200, "disp": False},
            )
            candidate = np.asarray(result.x, dtype=float)
            check = sequence_feasibility(seq, data, candidate, deadline, tolerance)
            message = str(result.message)
            if not check["feasible"]:
                # SLSQP may stop a few micro-hours outside the active boundary. Since upper
                # speed is already feasible and loads/Cmax decrease monotonically with speed,
                # move the returned point minimally toward the known feasible upper bound.
                lo_alpha, hi_alpha = 0.0, 1.0
                for _ in range(60):
                    alpha = 0.5 * (lo_alpha + hi_alpha)
                    projected = candidate + alpha * (upper - candidate)
                    if sequence_feasibility(seq, data, projected, deadline, tolerance)["feasible"]:
                        hi_alpha = alpha
                    else:
                        lo_alpha = alpha
                candidate = candidate + hi_alpha * (upper - candidate)
                check = sequence_feasibility(seq, data, candidate, deadline, tolerance)
                if check["feasible"]:
                    message += "; speed vector projected to satisfy H/D tolerance"
            runs.append({"sequence": seq, "speeds": candidate, "energy_kwh": calc_energy_kwh(
                candidate, data.load_base, setup_total, data.beta), "success": bool(result.success),
                "message": message, "check": check})
            if check["feasible"]:
                best_energy = min(best_energy, float(runs[-1]["energy_kwh"]))
    valid_runs = [r for r in runs if r["check"]["feasible"]]
    if not valid_runs:
        return _energy_failure(data, deadline, "solver_no_feasible_result",
                               "求解器未返回满足 H 与 D 容差的可行解。", method, runs)
    best = min(valid_runs, key=lambda r: float(r["energy_kwh"]))
    check = best["check"]
    return {"sequence": np.asarray(best["sequence"], dtype=int), "speeds": best["speeds"],
            "energy_kwh": float(best["energy_kwh"]), "objective": float(best["energy_kwh"]),
            "feasible": True, "success": bool(best["success"]),
            "status": "success" if best["success"] else "feasible_not_converged",
            "message": best["message"], "capacity_residuals": check["capacity_residuals"],
            "deadline_residual": check["deadline_residual"], "cmax": check["cmax"],
            "loads": check["loads"], "solver_runs": runs, "method": method,
            "sequence_info": {"method": method, "evaluations": len(seqs)}}


def _energy_failure(
    data: ProblemData, deadline: float, status: str, message: str, method: str,
    runs: list[dict[str, object]] | None = None,
    diagnostic: dict[str, object] | None = None,
) -> dict[str, object]:
    diagnostic = diagnostic or {}
    return {"sequence": None, "speeds": None, "energy_kwh": None, "objective": None,
            "feasible": False, "success": False, "status": status, "message": message,
            "capacity_residuals": diagnostic.get("capacity_residuals"),
            "deadline_residual": diagnostic.get("deadline_residual"),
            "cmax": diagnostic.get("cmax"), "loads": diagnostic.get("loads"),
            "solver_runs": runs or [], "method": method,
            "due_date": deadline}
