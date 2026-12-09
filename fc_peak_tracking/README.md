# PG-RPT — 基于电化学物理约束与跨配方全局追踪的 Fc 峰识别

本包实现 `Fc_Peak_Identification_Algorithm_Specification.md` 中的算法设计（P0–P2）：
原始 CV 读取与扫描分割、噪声/背景估计、候选峰检测与特征提取、物理约束局部评分、
跨配方动态规划追踪、置信度与拒识、以及完整的输出协议（CSV/JSON/图/报告）。

> **这不是一个已验证的化学归属工具。** 所有阈值和权重都是**初始启发式参数**，
> 尚未在独立实验真值上校准。`accepted` 只表示“在当前配置下、与单电子可逆峰对自洽”，
> 不构成化学证明；未经空白、浓度梯度、扫速、EIS 与重复性实验验证前，
> 不得把输出电位当作绝对标定值。

## 快速开始

```bash
pip install -e .            # 或： pip install -e ".[pdf,dev]"

# 1) 用合成数据跑通全流程（生成数据 + 分析 + 出图 + 报告）
fc-peak-tracking demo -o demo_output

# 2) 分析自己的数据
fc-peak-tracking run -m manifest.yaml -o results/ \
    --set scoring.composition_continuity=0.25

# 3) 校验配置（未知键、类型、范围、非法组合都会报错）
fc-peak-tracking validate-config -c configs/default.yaml

# 4) 查看 PDF 中的候选曲线与坐标标定（PDF 输入为实验性功能）
fc-peak-tracking inspect-pdf all-families.pdf --pages 1 2 -o pdf_report.json
```

不安装也可运行：`PYTHONPATH=src python -m fc_peak_tracking demo -o demo_output`。

### 用真实 CHI 数据跑一遍

```bash
# 1) 扫描实验目录树生成清单（扫描速率与窗口以文件表头为准，文件名仅作标签）
python3 tools/build_manifest.py --root ../20250827 --out manifests/20250827_all.yaml \
    --report manifests/20250827_inventory.json

# 2) 只保留"同一体系、同一扫速、同一电位窗口"的配方对比（跨配方连续性才可比）
python3 tools/build_manifest.py --root ../20250827 --out manifests/20250827_wide5mV.yaml \
    --rate-mV 5 --require-identical-window

# 3) 分析
PYTHONPATH=src python3 -m fc_peak_tracking run -m manifests/20250827_all.yaml -o ../real_data_output

# 4) 独立交叉核对 + 中文汇总
python3 tools/validate_real.py --run ../real_data_output --manifest manifests/20250827_all.yaml \
    --legacy ../20250827/Origin_Figures/00_Electrochemical_Parameters_Summary.csv \
    --out ../real_data_output/validation_report.md --json ../real_data_output/validation.json
python3 tools/summarize_run.py --run ../real_data_output --out ../real_data_output/汇总报告.md
```

## 输入

### 原始仪器数据（推荐）

清单 YAML：

```yaml
defaults:
  input_type: csv
  columns: { potential: potential_V, current: current_A, time: time_s }
  units:   { potential: V, current: A }     # 或 mV / mA / uA / nA / pA
  current_sign: anodic_positive             # 或 cathodic_positive
  reference_id: Ag/Ag+
samples:
  - sample_id: CV010
    family_id: DME-PC
    file: data/CV010.csv
    composition_label: "0:4"
    composition_x: 0.0                      # 名义 DME 分数，族内必须同一基准
    composition_basis: molar                # molar | volume | mass
    scan_rate_V_s: 0.005
    temperature_K: 298.15                   # 缺失时记录“假设”，不伪造测量值
    reference_id: Ag/Ag+
    uncompensated_resistance_ohm: 120       # 可选
    ru_compensated_fraction: 0.8            # 可选，已补偿比例
    ru_source: EIS
    blank_sample_id: BLANK010               # 可选，用于匹配空白背景
```

单位必须显式给出，**不会**根据数值大小推断；电位参比不明时保留 `as_exported`。

### CHI760E 文本导出（推荐用于本项目的实验数据）

`input_type: chi`。读取仪器头信息（扫描速率、段数、电位窗口、段峰记录）与两列数据表；
单位取自列名（`Potential/V, Current/A`），不从数值大小推断。文件里的 `Ep/ip` 是仪器自带的
逐段极值，只作为**辅助证据**保存在 `meta.extra['instrument_peaks']`，不参与算法。

```yaml
defaults:
  input_type: chi
  reference_id: unknown        # 导出文件不写参比；写了才会标定
samples:
  - sample_id: CV_DME-PC_0-4_5mV
    family_id: DME-PC@5mV
    file: DME-PC/0-4/3-5mvs-2.9-3.5.txt
    composition_label: "0:4"
```

清单可带顶层 `root:` 指定数据根目录（相对清单文件），否则按清单所在目录解析相对路径。

### PDF 矢量提取（兼容入口，实验性）

`input_type: pdf`，需给出 `page`，可选 `curve_index` / `bbox` / `x_calibration`
/ `y_calibration` / `current_unit`。刻度标签无法可靠解析时**不会猜测坐标**：
当前值退化为“任意轴单位”并打上 `CURRENT_UNIT_UNKNOWN`，该样品不能进入标定。
所有 PDF 结果都带 `PDF_DIGITIZED`，噪声估计默认视为不可信。

## 输出

| 文件 | 内容 |
|---|---|
| `summary.csv` | 每样品一行：状态、E_pa/E_pc/E_half、ΔEp、启发式分值、覆盖率、区分度、QC |
| `peak_candidates.csv` | 全部候选峰及其特征、缺失原因、原始点索引、标志 |
| `pair_candidates.csv` | 全部峰对（含非传统组合）的分项得分、L、q、L_eff、排名 |
| `results.json` | 每样品的完整记录：峰归属依据、备选、QC、分支诊断、审计日志 |
| `qc_report.json` / `global_paths.json` | 汇总 QC 与族级 DP 路径（含 λ 敏感性） |
| `assignment_report.md` | 人工可读的逐样品归属依据与竞争候选 |
| `anomaly_report.md` | 未接受样品的异常说明与建议复测动作 |
| `figures/*.png|*.svg` | 正式标注图（红=氧化峰，绿=还原峰；复核/单峰用空心）与诊断图 |
| `config_snapshot.yaml` / `processing_log.txt` | 配置快照（含 hash）与处理日志 |

`E_half_V` 仅在 `accepted` 且无标定阻断标志时写入；其余情况保留
`candidate_midpoint_V`（暂定中点）并 `calibration_eligible=false`。

## 算法概要（P0–P2）

1. **预处理**：按电位极值点分割扫描分支（单分支内按电位排序，绝不整体排序），
   循环按“氧化扫描 + 其后还原扫描”配对，保持点保持原始索引；可选 iR 校正
   （`E - I·Ru,eff`，使用总电流，避免重复补偿）；2 mV 网格重采样（PCHIP/线性，跨缺口不外推）；
   Savitzky–Golay 平滑；MAD 噪声估计（二阶差分，含仪器下限/诊断下限分级）。
2. **背景**：AsLS（默认）或掩膜多项式；可用匹配空白；另用“更硬的 AsLS”做基线敏感性检查，
   超阈值即 `BASELINE_SENSITIVE`（阻断自动接受）。
3. **候选峰**：`find_peaks` 等价实现（纯 NumPy），阈值 `max(min_prominence, min_snr·σ)`；
   转折点附近不搜索，靠边界的峰保留并标 `EDGE_TRUNCATED`；肩峰只输出导数**提示**，
   不生成拟合候选（P3 未实现，明确不伪造）。
4. **局部评分**：峰间距（高斯）、峰电流比（对数高斯）、峰形（可逆理论模板，宽度伸缩有界）、
   显著性（饱和型）。缺失特征不填默认值：`L` 只在可用特征上归一化，`q` 为覆盖率，
   `L_eff = L·q`，因此缺失特征不会抬高有效得分。
5. **全局追踪**：每配方一个阶段，含显式 `NULL`；`J = ΣU + λΣV`，
   `U = W_local·(L_eff − τ_pair)`，`V` 为对 E1/2 与 ΔEp 的 Huber 平滑惩罚（对正负漂移对称，
   不强制单调/线性）；涉及 NULL 的转移贡献 0，缺失处连续性中断，绝不插值造峰。
   前向/后向 DP 给出节点条件区分度 `M_global`。
6. **QC 与拒识**：`accepted / review / single_peak / rejected` 四态；标志分
   `info/warning/blocker`，blocker 阻断自动接受；`E_half` 仅在可标定时输出。

## 可运行功能 vs 计划功能

| 已实现（P0–P2） | 未实现 / 计划 |
|---|---|
| 原始 CSV/TSV/CHI760E 文本读取、单位与符号转换、扫描分割、多圈、停留段 | Parquet 输入、`.bin` 二进制直读 |
| iR 校正（元数据）、重采样、平滑、噪声、AsLS/多项式背景、匹配空白 | 等效电路 / 频域噪声模型 |
| 极值候选、特征表、峰对、物理评分、缺失特征处理、峰形模板 | 肩峰/重叠峰**分离拟合**（P3） |
| 跨配方 DP、NULL 状态、区分度、λ 敏感性 | 多维配方空间近邻图优化 |
| 置信度、QC、拒识、CSV/JSON/图/报告、批处理与失败隔离 | 概率校准（Brier/ECE）、主动学习 |
| PDF 矢量兼容入口（实验性） | 激光/多扫速自动配准 |

## 参数状态

`configs/default.yaml` 中每个参数都带 `[SPEC] / [IMPL] / [PHYS]` 标注，
`parameter_status.validated` 默认为空，输出中会写明 `initial_heuristic_unvalidated`。
详见 `PARAMETER_STATUS.md`。

## 测试与验证

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -t .
# 或： pytest -q        （tests/ 各层需为包，仓库中已含空的 __init__.py）
PYTHONPATH=src python tools/validate_synthetic.py --out validation_output
```

- `tests/unit`：数值原语（与 SciPy 交叉校验，若可用）、配置校验、扫描分割、检测、评分、DP 与穷举一致。
- `tests/integration`：可逆峰、电位平移、单位等价、强背景、竞争双峰、iR、非单调族、缺失中间配方、
  批处理失败隔离、可复现性。
- `tests/regression`：规范第 11 节历史盲判表作为**回归对照**（不是真值）；
  并强制生产代码中不得出现历史盲判电位字面量。

真实数据（`20250827`，116 条 CHI CV）的运行结果：接受 86、待复核 30；与仪器自带逐段峰位相比，
氧化/还原峰位差值中位数 0 / 1 mV，≤5 mV 的比例 105/112 与 101/111（仅位置核对）。
与历史标注表相比 27 条全部在 8 mV 以内。这些都不是参数验证：见 `PARAMETER_STATUS.md`。

## 限制

- 参数未经实验真值验证；`tests/regression` 中的历史表只用于回归对照。
- 峰形评分使用理论可逆模板：合成数据上接近 1.0 是**同源**造成的，不代表真实数据表现。
- 与 Fc 相隔约 150 mV 以内、强度相当的非 Fc 峰可能合并为一个极值，峰位被拉偏，此时仅能给出 `review`。
- 无空白/无可信噪声下限/参比不明时，样品不会进入 `accepted`。
- PDF 提取的极值不等于仪器原始采样极值；负号等字形可能丢失，坐标标定失败时不会猜测。
