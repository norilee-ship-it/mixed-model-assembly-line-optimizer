"""流水车间递推排产与结构化甘特数据生成。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _sequence_array(sequence: Sequence[int], n_products: int) -> np.ndarray:
    """校验并规范化产品索引序列。"""
    seq = np.asarray(sequence, dtype=int)
    if seq.ndim != 1 or seq.size == 0:
        raise ValueError("投产序列必须为非空一维序列。")
    if np.any(seq < 0) or np.any(seq >= n_products):
        raise ValueError("投产序列包含越界产品索引。")
    return seq


def calc_makespan(
    sequence: Sequence[int],
    processing_times: np.ndarray,
    speeds: np.ndarray | Sequence[float] | None = None,
    setup_matrix: np.ndarray | None = None,
) -> float:
    """按原 MATLAB 的逐工件、逐工位递推计算最大完工时间。"""
    times = np.asarray(processing_times, dtype=float)
    if times.ndim != 2 or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("工时矩阵必须为有限的非负 N×M 数组。")
    n_products, n_stations = times.shape
    seq = _sequence_array(sequence, n_products)
    v = np.ones(n_stations, dtype=float) if speeds is None else np.asarray(speeds, dtype=float)
    if v.shape != (n_stations,) or np.any(~np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("速度向量必须长度为 M 且元素为有限正数。")
    setup = None if setup_matrix is None else np.asarray(setup_matrix, dtype=float)
    if setup is not None and (setup.shape != (n_products, n_products) or np.any(setup < 0)):
        raise ValueError("换型矩阵必须为非负 N×N 数组。")
    free = np.zeros(n_stations, dtype=float)
    last_product: list[int | None] = [None] * n_stations
    for product in seq:
        previous_finish = 0.0
        for station in range(n_stations):
            tau = 0.0
            if setup is not None and last_product[station] is not None:
                tau = float(setup[last_product[station], product])
            setup_end = free[station] + tau
            process_start = max(setup_end, previous_finish)
            process_end = process_start + times[product, station] / v[station]
            free[station] = process_end
            last_product[station] = int(product)
            previous_finish = process_end
    return float(free[-1])


def schedule_details(
    sequence: Sequence[int],
    processing_times: np.ndarray,
    speeds: np.ndarray | Sequence[float] | None = None,
    setup_matrix: np.ndarray | None = None,
    product_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """返回每件产品在每个工位的换型与加工起止时刻。"""
    times = np.asarray(processing_times, dtype=float)
    if times.ndim != 2:
        raise ValueError("工时矩阵必须为 N×M。")
    n_products, n_stations = times.shape
    seq = _sequence_array(sequence, n_products)
    v = np.ones(n_stations, dtype=float) if speeds is None else np.asarray(speeds, dtype=float)
    if v.shape != (n_stations,) or np.any(v <= 0) or np.any(~np.isfinite(v)):
        raise ValueError("速度向量必须长度为 M 且元素为有限正数。")
    setup = None if setup_matrix is None else np.asarray(setup_matrix, dtype=float)
    if setup is not None and setup.shape != (n_products, n_products):
        raise ValueError("换型矩阵维度必须为 N×N。")
    names = tuple(str(i) for i in range(n_products)) if product_ids is None else tuple(product_ids)
    if len(names) != n_products:
        raise ValueError("产品编号数量必须与工时矩阵行数一致。")
    free = np.zeros(n_stations, dtype=float)
    last_product: list[int | None] = [None] * n_stations
    rows: list[dict[str, Any]] = []
    for job_idx, product in enumerate(seq):
        previous_finish = 0.0
        for station in range(n_stations):
            tau = 0.0
            if setup is not None and last_product[station] is not None:
                tau = float(setup[last_product[station], product])
            setup_start = float(free[station])
            setup_end = setup_start + tau
            process_start = max(setup_end, previous_finish)
            process_end = process_start + float(times[product, station] / v[station])
            rows.append({
                "job_idx": job_idx,
                "product_id": names[int(product)],
                "product_index": int(product),
                "station_idx": station,
                "setup_start": setup_start,
                "setup_end": setup_end,
                "proc_start": float(process_start),
                "proc_end": float(process_end),
            })
            free[station] = process_end
            last_product[station] = int(product)
            previous_finish = process_end
    return rows
