"""混流装配线两阶段序列与速度优化交互式决策驾驶舱。"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import ProblemData, load_problem
from src.optimizer import exterior_penalty_opt, optimize_sequence, slsqp_opt, verify_kkt
from src.robustness import calc_green_kpis, monte_carlo_eval
from src.scheduler import calc_makespan, schedule_details
from src.visualizer import (plot_convergence_curve, plot_gantt_chart,
                            plot_objective_contour, plot_robustness_hist)

ROOT = Path(__file__).resolve().parent
DEFAULT_CASE = ROOT / "data" / "default_case.csv"
LARGE_CASE = ROOT / "data" / "large_case_sdst.csv"
WARNING_TEXT = "当前班次工时上限过紧，即使全工位最高速运行仍无法完成订单，请调大 T_max。"

st.set_page_config(page_title="混流装配线决策驾驶舱", page_icon="🏭", layout="wide")


def _sequence_setup_total(sequence: np.ndarray, setup_matrix: np.ndarray | None) -> float:
    """累计指定序列相邻产品在单个工位上的换型时间。"""
    if setup_matrix is None:
        return 0.0
    return float(sum(setup_matrix[a, b] for a, b in zip(sequence[:-1], sequence[1:])))


@st.cache_data(show_spinner=False)
def _run_analysis(
    csv_bytes: bytes,
    t_max: float,
    beta: float,
    v_lo: float,
    v_hi: float,
    elec_price: float,
    carbon_factor: float,
    noise_level: float,
) -> dict[str, Any]:
    """缓存相同输入与参数下的三策略排产、能耗和鲁棒性结果。"""
    try:
        data = load_problem(io.BytesIO(csv_bytes), t_max=t_max, beta=beta, v_lo=v_lo, v_hi=v_hi)
        fcfs = np.repeat(np.arange(data.n_products), data.demand).astype(int)
        optimized_sequence, sequence_info = optimize_sequence(data, seed=42, max_iter=1500)
        setup_opt = _sequence_setup_total(optimized_sequence, data.setup_matrix)
        fastest_load = data.load_base / v_hi + setup_opt
        if np.max(fastest_load) > t_max + 1e-9:
            return {"infeasible": True}

        penalty = exterior_penalty_opt(optimized_sequence, data)
        continuous = slsqp_opt(optimized_sequence, data)
        if not bool(continuous["success"]):
            return {"error": f"连续速度求解未收敛：{continuous['message']}"}
        speeds_opt = np.asarray(continuous["speeds"], dtype=float)
        kkt = verify_kkt(optimized_sequence, speeds_opt, data)

        speeds_fcfs = np.ones(data.n_stations, dtype=float)
        speeds_sequence_only = np.ones(data.n_stations, dtype=float)
        cmax_fcfs = calc_makespan(fcfs, data.processing_times, speeds_fcfs, data.setup_matrix)
        cmax_sequence = calc_makespan(optimized_sequence, data.processing_times, speeds_sequence_only,
                                      data.setup_matrix)
        cmax_optimized = calc_makespan(optimized_sequence, data.processing_times, speeds_opt, data.setup_matrix)

        setup_fcfs = _sequence_setup_total(fcfs, data.setup_matrix)
        green_fcfs = calc_green_kpis(speeds_fcfs, data.load_base, setup_fcfs, beta, elec_price, carbon_factor)
        green_sequence = calc_green_kpis(speeds_sequence_only, data.load_base, setup_opt, beta,
                                         elec_price, carbon_factor)
        green_optimized = calc_green_kpis(speeds_opt, data.load_base, setup_opt, beta,
                                          elec_price, carbon_factor)
        base_energy = green_fcfs["baseline_energy_kwh"]
        optimized_energy = green_optimized["optimized_energy_kwh"]
        energy_saved = base_energy - optimized_energy
        relative_green = {
            "baseline_energy_kwh": base_energy,
            "optimized_energy_kwh": optimized_energy,
            "energy_saved_kwh": energy_saved,
            "energy_saving_rate_pct": 100.0 * energy_saved / base_energy if base_energy else 0.0,
            "cost_saved_yuan": energy_saved * elec_price,
            "carbon_reduced_kg": energy_saved * carbon_factor,
        }

        schedule_a = pd.DataFrame(schedule_details(fcfs, data.processing_times, speeds_fcfs,
                                                   data.setup_matrix, data.product_ids))
        schedule_b = pd.DataFrame(schedule_details(optimized_sequence, data.processing_times,
                                                   speeds_sequence_only, data.setup_matrix, data.product_ids))
        schedule_c = pd.DataFrame(schedule_details(optimized_sequence, data.processing_times,
                                                   speeds_opt, data.setup_matrix, data.product_ids))
        schedules = []
        for label, frame in (("策略 A（FCFS + 全速）", schedule_a),
                             ("策略 B（序列优化 + 全速）", schedule_b),
                             ("策略 C（两阶段序列与速度优化）", schedule_c)):
            copy = frame.copy()
            copy.insert(0, "strategy", label)
            schedules.append(copy)
        schedule_all = pd.concat(schedules, ignore_index=True)

        robustness = monte_carlo_eval(optimized_sequence, speeds_opt, data.processing_times,
                                     data.setup_matrix, t_max, noise_level=noise_level,
                                     n_sim=500, seed=42)
        kpi_table = pd.DataFrame([
            {"策略": "A：FCFS + 全速", "Cmax（h）": cmax_fcfs,
             "耗电（kWh）": green_fcfs["optimized_energy_kwh"], "相对 A 节电率（%）": 0.0},
            {"策略": "B：序列优化 + 全速", "Cmax（h）": cmax_sequence,
             "耗电（kWh）": green_sequence["optimized_energy_kwh"],
             "相对 A 节电率（%）": 100.0 * (base_energy - green_sequence["optimized_energy_kwh"]) / base_energy
             if base_energy else 0.0},
            {"策略": "C：两阶段序列与速度优化", "Cmax（h）": cmax_optimized,
             "耗电（kWh）": optimized_energy, "相对 A 节电率（%）": relative_green["energy_saving_rate_pct"]},
        ])
        station_table = pd.DataFrame({
            "工位": [f"M{i + 1}" for i in range(data.n_stations)],
            "全速加工负荷（h）": data.load_base,
            "优化速度": speeds_opt,
            "优化后有效负荷（h）": data.load_base / speeds_opt + setup_opt,
            "班次上限（h）": np.full(data.n_stations, t_max),
            "班次约束影子价格估计": np.asarray(kkt["constraint_multipliers"]),
        })
        return {
            "data": data,
            "fcfs": fcfs,
            "optimized_sequence": optimized_sequence,
            "sequence_info": sequence_info,
            "speeds_opt": speeds_opt,
            "cmax_fcfs": cmax_fcfs,
            "cmax_sequence": cmax_sequence,
            "cmax_optimized": cmax_optimized,
            "schedule_a": schedule_a,
            "schedule_c": schedule_c,
            "schedule_all": schedule_all,
            "penalty_trace": penalty["penalty_trace"],
            "robustness": robustness,
            "green": relative_green,
            "kpi_table": kpi_table,
            "station_table": station_table,
            "kkt": kkt,
            "t_max": t_max,
        }
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        if "可行" in message or "上限" in message or "工时约束" in message:
            return {"infeasible": True}
        return {"error": message}


def _load_case_bytes(selection: str, uploaded_file: Any) -> tuple[bytes | None, str, float | None]:
    """读取内置或上传算例，并返回对应班次上限默认值。"""
    if selection == "默认课程算例（3 产品 × 3 工位）":
        return DEFAULT_CASE.read_bytes(), "default", 24.0
    if selection == "扩展 SDST 算例（24 件）":
        return LARGE_CASE.read_bytes(), "large", 65.0
    if uploaded_file is None:
        return None, "custom", None
    raw = uploaded_file.getvalue()
    try:
        preview = load_problem(io.BytesIO(raw))
    except Exception as exc:
        st.error(f"无法读取上传的 CSV：{exc}")
        return None, "custom", None
    suggested = float(max(24, int(np.ceil(1.15 * float(np.max(preview.load_base))))))
    key = hashlib.sha1(raw).hexdigest()[:10]
    return raw, f"custom_{key}", suggested


def main() -> None:
    """渲染侧边栏、三策略对比、图表和 CSV 下载。"""
    st.title("🏭 混流装配线排产与绿色制造决策驾驶舱")
    st.caption("决策支持仿真原型 · 确定性流水车间 · 两阶段序列与速度协同优化")
    with st.sidebar:
        st.header("算例与设备参数")
        selection = st.selectbox("数据源", [
            "默认课程算例（3 产品 × 3 工位）",
            "扩展 SDST 算例（24 件）",
            "上传自定义 CSV",
        ])
        uploaded = st.file_uploader("上传 CSV（product_id、demand、工位列；可含 setup_* 列）",
                                    type=["csv"]) if selection == "上传自定义 CSV" else None
        raw, case_key, t_default = _load_case_bytes(selection, uploaded)
        if raw is None or t_default is None:
            st.info("选择内置算例，或上传有效 CSV 后即可开始分析。")
            return

        beta = st.slider("能耗权重 β", 0.0, 20.0, 8.0, 0.5)
        v_lo = st.slider("速度下界 v_lo", 0.50, 1.00, 0.85, 0.01)
        v_hi = st.slider("速度上界 v_hi", float(v_lo), 1.50, max(float(v_lo), 1.25), 0.01)
        if case_key == "default":
            t_min, t_max_slider = 15.0, 40.0
        elif case_key == "large":
            t_min, t_max_slider = 45.0, 90.0
        else:
            t_min = max(1.0, float(np.floor(t_default * 0.5)))
            t_max_slider = max(t_min + 1.0, float(np.ceil(t_default * 2.0)))
        t_default = float(np.clip(t_default, t_min, t_max_slider))
        t_max = st.slider("单班可用工时 T_max（h）", min_value=float(t_min), max_value=float(t_max_slider),
                          value=float(t_default), step=1.0, key=f"tmax_{case_key}")
        elec_price = st.slider("工业电价（元/kWh）", 0.10, 2.00, 0.85, 0.05)
        carbon_factor = st.slider("碳排放因子（kg CO₂/kWh）", 0.00, 1.00, 0.5703, 0.01)
        noise_level = st.slider("工时扰动幅度（±）", 0.00, 0.20, 0.08, 0.01)

    with st.spinner("正在优化投产序列、工位速度并运行鲁棒性仿真…"):
        result = _run_analysis(raw, float(t_max), float(beta), float(v_lo), float(v_hi),
                               float(elec_price), float(carbon_factor), float(noise_level))
    if result.get("infeasible"):
        st.warning(WARNING_TEXT)
        return
    if "error" in result:
        st.warning(f"本次分析未完成：{result['error']}")
        return

    green = result["green"]
    robust = result["robustness"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("完工周期缩短率", f"{100 * (result['cmax_fcfs'] - result['cmax_optimized']) / result['cmax_fcfs']:.2f}%",
              f"{result['cmax_fcfs']:.2f} → {result['cmax_optimized']:.2f} h")
    c2.metric("单班节电率", f"{green['energy_saving_rate_pct']:.2f}%", f"节电 {green['energy_saved_kwh']:.2f} kWh")
    c3.metric("单班节约电费", f"¥{green['cost_saved_yuan']:.2f}")
    c4.metric("单班碳减排", f"{green['carbon_reduced_kg']:.2f} kg CO₂")
    c5.metric("工时波动准时率", f"{100 * float(robust['on_time_rate']):.1f}%",
              f"500 次模拟 · P95 {float(robust['p95_cmax']):.2f} h")

    st.subheader("三策略 KPI 对比")
    st.dataframe(result["kpi_table"].style.format({"Cmax（h）": "{:.2f}", "耗电（kWh）": "{:.2f}",
                                                  "相对 A 节电率（%）": "{:.2f}"}),
                 use_container_width=True, hide_index=True)
    sequence_text = " → ".join(result["data"].product_ids[i] for i in result["optimized_sequence"])
    st.caption(f"策略 C 使用两阶段主从分解：先求序列 σ*，再在工时约束下求速度 v*。优化序列：{sequence_text}；"
               f"SA/穷举方式：{result['sequence_info']['method']}。")

    tab_gantt, tab_solver, tab_risk, tab_export = st.tabs([
        "排产甘特图", "工位负荷与求解过程", "等值线与鲁棒性", "排程明细下载",
    ])
    with tab_gantt:
        left, right = st.columns(2)
        with left:
            st.pyplot(plot_gantt_chart(result["schedule_a"], "策略 A · FCFS + 全速"), clear_figure=True)
        with right:
            st.pyplot(plot_gantt_chart(result["schedule_c"], "策略 C · 两阶段序列与速度优化"), clear_figure=True)
    with tab_solver:
        st.dataframe(result["station_table"].style.format({
            "全速加工负荷（h）": "{:.2f}", "优化速度": "{:.4f}",
            "优化后有效负荷（h）": "{:.2f}", "班次上限（h）": "{:.1f}",
            "班次约束影子价格估计": "{:.4f}",
        }), use_container_width=True, hide_index=True)
        st.pyplot(plot_convergence_curve(result["penalty_trace"]), clear_figure=True)
        st.caption(f"KKT 互补松弛误差：{result['kkt']['complementarity_error']:.3e}；"
                   f"驻点残差无穷范数：{result['kkt']['stationarity_inf_norm']:.3e}。")
    with tab_risk:
        left, right = st.columns(2)
        data: ProblemData = result["data"]
        with left:
            st.pyplot(plot_objective_contour(result["optimized_sequence"], data,
                                             result["speeds_opt"]), clear_figure=True)
        with right:
            st.pyplot(plot_robustness_hist(np.asarray(robust["cmax_samples"]), float(t_max)),
                      clear_figure=True)
    with tab_export:
        st.dataframe(result["schedule_all"], use_container_width=True, hide_index=True)
        csv_data = result["schedule_all"].to_csv(index=False).encode("utf-8-sig")
        st.download_button("下载完整三策略排程明细 CSV", data=csv_data,
                            file_name="mixed_model_schedule_details.csv", mime="text/csv")
        st.caption("CSV 使用 UTF-8-SIG 编码，便于 Excel 直接打开并正确显示中文。")


if __name__ == "__main__":
    main()
