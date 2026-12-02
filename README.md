# 混流装配线排产与绿色制造决策支持原型

这是一个面向工业工程学习与决策展示的混流装配线仿真原型。项目把课程中的 MATLAB 算例扩展为可变产品数和工位数的 Python 工具，支持投产顺序优化、工位调速、序列依赖换型时间（SDST）、工时扰动评估和能耗指标分析。

项目采用**两阶段序列与速度协同优化**，以满足工位可用工时和订单交期为前提最小化实际能耗。小规模算例枚举投产序列，大规模算例以模拟退火生成候选序列，再对有竞争力的候选优化连续工位速度。它是确定性流水车间的决策支持仿真原型，不宣称对离散序列和连续速度进行全局联合求解。

## 应用截图

![混流装配线决策驾驶舱](docs/images/dashboard.png)

## 功能

- 小规模订单使用去重全排列精确搜索；较大订单使用固定随机种子的模拟退火。
- 流水车间递推排程支持 CSV 工时矩阵和可选 SDST 换型矩阵。
- 连续速度层包含黄金分割、随机方向搜索、复合形、外点罚函数、SLSQP 和数值 KKT 检查。
- 绿色 KPI 按工位立方功率模型估算能耗、电费节约和碳减排。
- 分别设置工位可用工时 `H` 与订单交期 `D`，区分容量可行和按期交付。
- 使用均匀工时扰动进行蒙特卡洛按期完工率评估，按 `Cmax ≤ D` 判断。
- Streamlit 驾驶舱提供三策略对比、交互图表和 UTF-8-SIG 编码的完整排程 CSV 下载。

## 基准结果

默认课程算例在全速下的顺序基准已由 Sprint 1 自动化验收确认：

| 对照 | 投产序列 | 全速 Cmax | 结果 |
| --- | --- | ---: | --- |
| 策略 A：FCFS | `AAABBCC` | 26.00 h | 基准 |
| 策略 B：序列优化 | `AABABCC` | 25.00 h | 比策略 A 缩短约 3.85% |
| 策略 C：两阶段序列与速度优化 | 满足 H、D 的能耗优化序列与速度 | 由当前参数计算 | 驾驶舱实时显示 |

电量、电费、碳排和鲁棒性指标受 H、D、速度范围、电价、碳因子及扰动幅度影响，由驾驶舱对当前参数实时计算。策略 A、B、C 各自使用对应序列的累计换型时间计算能耗。

## 算例文件格式

CSV 前两列依次为 `product_id`、`demand`，后续普通列为工位加工工时（小时）。可选的 `setup_A`、`setup_B` 等列按产品顺序组成 N×N 换型时间矩阵；缺少这些列时，系统按无换型时间处理。当前输入规模限制为 1–20 种产品、1–15 个串联工位、1–100 件工件。

- `data/default_case.csv`：3 种产品、3 个工位、7 件工件，默认 H=24 h、D=29.5 h。
- `data/large_case_sdst.csv`：4 种产品、4 个工位、24 件工件，含非零 SDST，驾驶舱默认 H=65 h、D=75 h。

## 本地安装与运行

建议使用 Python 3.10 或更高版本。

```bash
cd E:\myfrist
python -m pip install -r requirements.txt
python -m pytest -v
python -m streamlit run app.py
```

自定义 CSV 需包含规定的首两列及至少一个工位工时列。对上传的自定义算例，驾驶舱建议 `H = max(24, ceil(1.15 × 最大全速工位负荷))`，并提供独立的 D 交期滑块。若容量或交期约束不可行，页面会分别提示。

## 目录结构

```text
.
├── app.py
├── data/
│   ├── default_case.csv
│   └── large_case_sdst.csv
├── docs/
│   ├── images/
│   │   └── dashboard.png
│   └── model_contract.md
├── matlab_legacy/
│   └── mixed_model_opt.m
├── src/
│   ├── data_loader.py
│   ├── optimizer.py
│   ├── robustness.py
│   ├── scheduler.py
│   └── visualizer.py
├── tests/
│   ├── test_benchmark.py
│   └── test_visualizer_smoke.py
├── README.md
└── requirements.txt
```

## 数学口径

加工时间按工位速度缩放：`t_act[i,j] = T[i,j] / v[j]`。对每个工件沿工位递推，工序开始时间为前一工位完工时间与本工位可用时间（含换型准备）的较大者。每工位有效负荷为全速加工负荷除以该工位速度，再加上该序列的相邻品种换型时间总和；每个工位需满足 `load_j ≤ H`，整单完工时间需满足 `Cmax ≤ D`。新主接口最小化实际能耗 `E(σ,v)`；旧加权目标 `objective_f0` 仅用于兼容历史基准测试。

单班耗电口径为：

```text
E(σ, v) = Σ_j β · v_j³ · (load_base_j / v_j + setup_total(σ))
```

其中基准和优化方案分别使用各自序列的 `setup_total`。电费节约和减排量分别为节电量乘以电价和碳排放因子。该功率模型用于方案比较，具体结果依赖输入参数。

## English overview

This repository is an industrial-engineering decision-support simulation prototype for mixed-model flow-shop scheduling. It supports exhaustive sequence evaluation for small orders, seeded simulated-annealing candidates for larger orders, sequence-dependent setup times, station-speed optimization under separate capacity H and order-deadline D constraints, Monte Carlo on-time assessment by D, green KPIs, and a Streamlit dashboard. The V1.1 energy interface minimizes estimated operating energy for competitive sequence candidates. It does not claim a globally joint optimum over all discrete sequences and continuous speeds.

Install with `python -m pip install -r requirements.txt`, run checks with `python -m pytest -v`, and launch the dashboard with `python -m streamlit run app.py`. The dashboard exports the complete three-strategy schedule as UTF-8-SIG CSV.

## 许可证 / License

本项目采用 [MIT License](LICENSE)。使用、修改或分发本项目时，请保留许可证中的版权声明和许可文本。

This project is licensed under the [MIT License](LICENSE). Please retain the copyright and permission notices when using, modifying, or distributing the software.
