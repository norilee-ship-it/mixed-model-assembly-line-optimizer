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
from src.optimizer import optimize_energy, optimize_sequence, sequence_feasibility
from src.robustness import calc_green_kpis, monte_carlo_eval
from src.scheduler import calc_makespan, schedule_details
from src.visualizer import plot_gantt_chart, plot_objective_contour, plot_robustness_hist

ROOT = Path(__file__).resolve().parent
DEFAULT_CASE = ROOT / "data" / "default_case.csv"
LARGE_CASE = ROOT / "data" / "large_case_sdst.csv"
WARNING_TEXT = "当前参数下工位可用工时 H 不足，即使全工位最高速运行仍无法完成订单，请调大 H。"

st.set_page_config(page_title="混流装配线决策驾驶舱", page_icon="🏭", layout="wide")


def _sequence_setup_total(sequence: np.ndarray, setup_matrix: np.ndarray | None) -> float:
    """累计指定序列相邻产品在单个工位上的换型时间。"""
    if setup_matrix is None:
        return 0.0
    return float(sum(setup_matrix[a, b] for a, b in zip(sequence[:-1], sequence[1:])))


@st.cache_data(show_spinner=False)
def _run_analysis(
    csv_bytes: bytes,
    available_hours: float,
    due_date: float,
    beta: float,
    v_lo: float,
    v_hi: float,
    elec_price: float,
    carbon_factor: float,
    noise_level: float,
) -> dict[str, Any]:
    """缓存相同输入与参数下的三策略排产、能耗和鲁棒性结果。"""
    try:
        data = load_problem(io.BytesIO(csv_bytes), available_hours=available_hours,
                             due_date=due_date, beta=beta, v_lo=v_lo, v_hi=v_hi)
        fcfs = np.repeat(np.arange(data.n_products), data.demand).astype(int)
        speeds_fcfs = np.ones(data.n_stations, dtype=float)
        sequence_b, sequence_info_b = optimize_sequence(data, seed=42, max_iter=1500,
                                                         speeds=speeds_fcfs)
        optimized = optimize_energy(data, due_date=due_date, seed=42, max_iter=1500)
        if not optimized["feasible"]:
            return {"optimization": optimized}
        optimized_sequence = np.asarray(optimized["sequence"], dtype=int)
        sequence_info = optimized["sequence_info"]
        setup_opt = _sequence_setup_total(optimized_sequence, data.setup_matrix)
        speeds_opt = np.asarray(optimized["speeds"], dtype=float)

        speeds_sequence_only = np.ones(data.n_stations, dtype=float)
        cmax_fcfs = calc_makespan(fcfs, data.processing_times, speeds_fcfs, data.setup_matrix)
        cmax_sequence = calc_makespan(sequence_b, data.processing_times, speeds_sequence_only,
                                      data.setup_matrix)
        cmax_optimized = calc_makespan(optimized_sequence, data.processing_times, speeds_opt, data.setup_matrix)

        setup_fcfs = _sequence_setup_total(fcfs, data.setup_matrix)
        green_fcfs = calc_green_kpis(speeds_fcfs, data.load_base, setup_fcfs, beta, elec_price, carbon_factor)
        setup_b = _sequence_setup_total(sequence_b, data.setup_matrix)
        green_sequence = calc_green_kpis(speeds_sequence_only, data.load_base, setup_b, beta,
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
        schedule_b = pd.DataFrame(schedule_details(sequence_b, data.processing_times,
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
                                     data.setup_matrix, deadline=due_date, noise_level=noise_level,
                                     n_sim=500, seed=42)
        checks = [sequence_feasibility(seq, data, speeds, due_date) for seq, speeds in (
                             (fcfs, speeds_fcfs), (sequence_b, speeds_sequence_only), (optimized_sequence, speeds_opt))]
        kpi_table = pd.DataFrame([
            {"策略": "A：FCFS + 全速", "Cmax（h）": cmax_fcfs, "可行": checks[0]["feasible"],
             "耗电（kWh）": green_fcfs["optimized_energy_kwh"], "相对 A 节电率（%）": 0.0},
            {"策略": "B：序列优化 + 全速", "Cmax（h）": cmax_sequence, "可行": checks[1]["feasible"],
             "耗电（kWh）": green_sequence["optimized_energy_kwh"],
             "相对 A 节电率（%）": 100.0 * (base_energy - green_sequence["optimized_energy_kwh"]) / base_energy
             if base_energy else 0.0},
            {"策略": "C：两阶段序列与速度优化", "Cmax（h）": cmax_optimized, "可行": checks[2]["feasible"],
             "耗电（kWh）": optimized_energy, "相对 A 节电率（%）": relative_green["energy_saving_rate_pct"]},
        ])
        station_table = pd.DataFrame({
            "工位": [f"M{i + 1}" for i in range(data.n_stations)],
            "全速加工负荷（h）": data.load_base,
            "优化速度": speeds_opt,
            "优化后有效负荷（h）": data.load_base / speeds_opt + setup_opt,
            "可用工时 H（h）": np.full(data.n_stations, available_hours),
            "容量残差（h）": np.asarray(optimized["capacity_residuals"]),
        })
        return {
            "data": data,
            "fcfs": fcfs,
            "optimized_sequence": optimized_sequence,
            "sequence_info": sequence_info,
            "sequence_info_b": sequence_info_b,
            "speeds_opt": speeds_opt,
            "cmax_fcfs": cmax_fcfs,
            "cmax_sequence": cmax_sequence,
            "cmax_optimized": cmax_optimized,
            "schedule_a": schedule_a,
            "schedule_c": schedule_c,
            "schedule_all": schedule_all,
            "robustness": robustness,
            "green": relative_green,
            "kpi_table": kpi_table,
            "station_table": station_table,
            "optimization": optimized,
            "due_date": due_date,
            "available_hours": available_hours,
        }
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        return {"error": message}


def _load_case_bytes(selection: str, uploaded_file: Any) -> tuple[bytes | None, str, float | None, float | None]:
    """读取算例并返回 H、D 的建议默认值。"""
    if selection == "默认课程算例（3 产品 × 3 工位）":
        return DEFAULT_CASE.read_bytes(), "default", 24.0, 29.5
    if selection == "扩展 SDST 算例（24 件）":
        return LARGE_CASE.read_bytes(), "large", 65.0, 75.0
    if uploaded_file is None:
        return None, "custom", None, None
    raw = uploaded_file.getvalue()
    try:
        preview = load_problem(io.BytesIO(raw))
    except Exception as exc:
        st.error(f"无法读取上传的 CSV：{exc}")
        return None, "custom", None, None
    suggested = float(max(24, int(np.ceil(1.15 * float(np.max(preview.load_base))))))
    key = hashlib.sha1(raw).hexdigest()[:10]
    return raw, f"custom_{key}", suggested, suggested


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
        raw, case_key, h_default, d_default = _load_case_bytes(selection, uploaded)
        if raw is None or h_default is None or d_default is None:
            st.info("选择内置算例，或上传有效 CSV 后即可开始分析。")
            return

        beta = st.slider("能耗权重 β", 0.0, 20.0, 8.0, 0.5)
        v_lo = st.slider("速度下界 v_lo", 0.50, 1.00, 0.85, 0.01)
        v_hi = st.slider("速度上界 v_hi", float(v_lo), 1.50, max(float(v_lo), 1.25), 0.01)
        if case_key == "default":
            h_min, h_max = 15.0, 40.0
            d_min, d_max = 20.5, 30.0
        elif case_key == "large":
            h_min, h_max = 45.0, 90.0
            d_min, d_max = 60.0, 100.0
        else:
            h_min = max(1.0, float(np.floor(h_default * 0.5)))
            h_max = max(h_min + 1.0, float(np.ceil(h_default * 2.0)))
            d_min, d_max = max(1.0, 0.5 * d_default), 2.0 * d_default
        h_default = float(np.clip(h_default, h_min, h_max))
        d_default = float(np.clip(d_default, d_min, d_max))
        available_hours = st.slider("工位可用工时 H（h）", float(h_min), float(h_max), h_default,
                                    step=1.0, key=f"hours_{case_key}")
        due_date = st.slider("订单交付期限 D（h）", float(d_min), float(d_max), d_default,
                             step=0.5, key=f"deadline_{case_key}")
        st.caption("能耗假设：加工与换型期间按 β·v³ 计电，忽略空载待机；各工位暂共享同一换型矩阵。")
        elec_price = st.slider("工业电价（元/kWh）", 0.10, 2.00, 0.85, 0.05)
        carbon_factor = st.slider("碳排放因子（kg CO₂/kWh）", 0.00, 1.00, 0.5703, 0.01)
        noise_level = st.slider("工时扰动幅度（±）", 0.00, 0.20, 0.08, 0.01)

    with st.spinner("正在优化投产序列、工位速度并运行鲁棒性仿真…"):
        result = _run_analysis(raw, float(available_hours), float(due_date), float(beta), float(v_lo), float(v_hi),
                               float(elec_price), float(carbon_factor), float(noise_level))
    if "optimization" in result and not result["optimization"]["feasible"]:
        status = result["optimization"]["status"]
        message = result["optimization"]["message"]
        if status == "capacity_infeasible":
            st.warning(WARNING_TEXT)
        elif status == "deadline_infeasible":
            st.warning("当前工位负荷满足 H，但整单完工时间超过订单交期 D；请放宽 D 或调整速度范围。")
        else:
            st.warning(message)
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
    c5.metric("工时波动按期率（按 D）", f"{100 * float(robust['on_time_rate']):.1f}%",
              f"500 次模拟 · P95 {float(robust['p95_cmax']):.2f} h")

    st.subheader("三策略 KPI 对比")
    st.dataframe(result["kpi_table"].style.format({"Cmax（h）": "{:.2f}", "耗电（kWh）": "{:.2f}",
                                                  "相对 A 节电率（%）": "{:.2f}"}),
                 width="stretch", hide_index=True)
    sequence_text = " → ".join(result["data"].product_ids[i] for i in result["optimized_sequence"])
    st.caption(f"策略 C 使用两阶段主从分解：先求序列 σ*，再在 H 与 D 约束下求速度 v*。优化序列：{sequence_text}；"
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
            "优化后有效负荷（h）": "{:.2f}", "可用工时 H（h）": "{:.1f}",
            "容量残差（h）": "{:.3e}",
        }), width="stretch", hide_index=True)
        opt = result["optimization"]
        st.info(f"能耗优化状态：{opt['status']} · {opt['message']} · "
                f"交期残差 Cmax−D={float(opt['deadline_residual']):.3e} h；"
                f"最大容量残差={float(np.max(opt['capacity_residuals'])):.3e} h。")
    with tab_risk:
        left, right = st.columns(2)
        data: ProblemData = result["data"]
        with left:
            st.pyplot(plot_objective_contour(result["optimized_sequence"], data,
                                             result["speeds_opt"]), clear_figure=True)
        with right:
            st.pyplot(plot_robustness_hist(np.asarray(robust["cmax_samples"]), float(due_date)),
                      clear_figure=True)
    with tab_export:
        st.dataframe(result["schedule_all"], width="stretch", hide_index=True)
        csv_data = result["schedule_all"].to_csv(index=False).encode("utf-8-sig")
        st.download_button("下载完整三策略排程明细 CSV", data=csv_data,
                            file_name="mixed_model_schedule_details.csv", mime="text/csv")
        st.caption("CSV 使用 UTF-8-SIG 编码，便于 Excel 直接打开并正确显示中文。")


if __name__ == "__main__":
    main()
