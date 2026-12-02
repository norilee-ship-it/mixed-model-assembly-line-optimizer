"""数据读取与输入边界校验。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProblemData:
    """规范化后的排产问题数据。"""

    product_ids: tuple[str, ...]
    demand: np.ndarray
    processing_times: np.ndarray
    setup_matrix: np.ndarray | None = None
    t_max: float = 24.0
    beta: float = 8.0
    v_lo: float = 0.85
    v_hi: float = 1.25

    @property
    def n_products(self) -> int:
        """返回产品种类数。"""
        return len(self.product_ids)

    @property
    def n_stations(self) -> int:
        """返回工位数。"""
        return int(self.processing_times.shape[1])

    @property
    def n_jobs(self) -> int:
        """返回总工件数。"""
        return int(np.sum(self.demand))

    @property
    def load_base(self) -> np.ndarray:
        """返回全速下各工位加工总工时。"""
        return self.demand @ self.processing_times


def validate_problem(
    product_ids: list[str] | tuple[str, ...],
    demand: np.ndarray,
    processing_times: np.ndarray,
    setup_matrix: np.ndarray | None = None,
    t_max: float = 24.0,
    beta: float = 8.0,
    v_lo: float = 0.85,
    v_hi: float = 1.25,
) -> ProblemData:
    """校验输入形状、取值、参数和项目规模边界。"""
    ids = tuple(str(x) for x in product_ids)
    d = np.asarray(demand)
    times = np.asarray(processing_times, dtype=float)
    if times.ndim != 2 or d.ndim != 1 or times.shape[0] != d.size:
        raise ValueError("工时矩阵必须为 N×M，需求向量必须长度为 N。")
    n, m = times.shape
    jobs = int(np.sum(d)) if d.size and np.all(np.isfinite(d)) else 0
    if not 1 <= n <= 20:
        raise ValueError("产品种类数必须满足 1 ≤ N ≤ 20。")
    if not 1 <= m <= 15:
        raise ValueError("串联工位数必须满足 1 ≤ M ≤ 15。")
    if len(ids) != n or len(set(ids)) != n or any(not x for x in ids):
        raise ValueError("产品编号须非空、唯一，且数量必须与工时矩阵行数一致。")
    if not np.all(np.isfinite(d)) or np.any(d <= 0) or np.any(d != np.floor(d)):
        raise ValueError("需求量必须为正整数。")
    if not 1 <= jobs <= 100:
        raise ValueError("单班总工件数必须满足 1 ≤ L ≤ 100。")
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("加工工时必须为有限的非负数。")
    if not np.isfinite(t_max) or t_max <= 0 or not np.isfinite(beta) or beta < 0:
        raise ValueError("T_max 必须为正数，beta 必须为非负数。")
    if not (0 < v_lo <= v_hi) or not np.isfinite(v_lo + v_hi):
        raise ValueError("速度上下界必须满足 0 < v_lo ≤ v_hi。")
    setup: np.ndarray | None = None
    if setup_matrix is not None:
        setup = np.asarray(setup_matrix, dtype=float)
        if setup.shape != (n, n):
            raise ValueError("换型矩阵维度必须为 N×N。")
        if not np.all(np.isfinite(setup)) or np.any(setup < 0):
            raise ValueError("换型时间必须为有限的非负数。")
        if not np.allclose(np.diag(setup), 0.0):
            raise ValueError("换型矩阵对角线必须为零。")
    return ProblemData(ids, d.astype(int), times, setup, float(t_max), float(beta), float(v_lo), float(v_hi))


def load_problem(
    source: str | Path | IO[str] | pd.DataFrame,
    setup_matrix: np.ndarray | None = None,
    *,
    t_max: float = 24.0,
    beta: float = 8.0,
    v_lo: float = 0.85,
    v_hi: float = 1.25,
) -> ProblemData:
    """从 CSV、文件对象或 DataFrame 解析首列产品编号、需求量和工位工时。"""
    frame = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    if frame.shape[1] < 3:
        raise ValueError("CSV 至少需要 product_id、demand 和一个工位工时列。")
    if frame.columns[0] != "product_id" or frame.columns[1] != "demand":
        raise ValueError("CSV 前两列必须依次命名为 product_id 和 demand。")
    ids = frame.iloc[:, 0].astype(str).tolist()
    setup_columns = [c for c in frame.columns[2:] if str(c).startswith("setup_")]
    station_columns = [c for c in frame.columns[2:] if c not in setup_columns]
    if not station_columns:
        raise ValueError("CSV 至少需要一个工位工时列。")
    try:
        demand = pd.to_numeric(frame.iloc[:, 1], errors="raise").to_numpy(dtype=float)
        times = frame[station_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("需求量和工位工时列必须为数值。") from exc
    if setup_matrix is None and setup_columns:
        setup_matrix = frame[setup_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    return validate_problem(ids, demand, times, setup_matrix, t_max, beta, v_lo, v_hi)
