# 基于电化学物理约束与跨配方全局追踪的 Fc 峰识别算法

**英文暂定名称：** Physics-constrained Global Redox Peak Tracking (PG-RPT)  
**文档类型：** 算法设计规范 / 开发实施说明  
**版本：** v0.1.0-draft  
**适用对象：** 非水电解液 CV 数据中的 Fc/Fc⁺ 氧化还原峰识别、半波电位提取与自动质量控制  
**依据：** 本次对 `all-families.pdf` 的理论盲判、候选峰提取与后续算法讨论。

> **证据边界：** 本文区分 A（此前对话所报告的实际处理流程）、B（基于电化学原理的判断依据）和 C（拟开发的自动化算法）。此前的峰归属包含 AI 定性判断，并非由固定评分函数或动态规划自动生成；本文提出的参数、评分及优化方案尚未通过实验真值验证。本文件不是已运行的软件，也不是原始执行脚本的存档。原始 PDF 与标注 PDF 是回归测试输入，而非化学归属真值。

## 目录

1. [目标与范围](#1-目标与范围)
2. [输入输出与基本约定](#2-输入输出与基本约定)
3. [此前实际处理流程](#3-此前实际处理流程)
4. [电化学物理约束](#4-电化学物理约束)
5. [正式算法总体架构](#5-正式算法总体架构)
6. [数据预处理与背景估计](#6-数据预处理与背景估计)
7. [候选峰检测及特征提取](#7-候选峰检测及特征提取)
8. [峰对构造与局部评分](#8-峰对构造与局部评分)
9. [跨配方全局优化](#9-跨配方全局优化)
10. [置信度、拒识与质量控制](#10-置信度拒识与质量控制)
11. [典型案例与盲判基准](#11-典型案例与盲判基准)
12. [配置文件建议](#12-配置文件建议)
13. [软件架构与输出协议](#13-软件架构与输出协议)
14. [验证、测试与性能评价](#14-验证测试与性能评价)
15. [实施路线与验收标准](#15-实施路线与验收标准)

---

## 1. 目标与范围

### 1.1 科学问题

在含有 Fc 内标的非水电解液中，循环伏安（Cyclic Voltammetry, CV）曲线可能同时包含 Fc/Fc⁺ 的氧化还原响应、其他法拉第反应、电容电流、溶剂或盐的分解电流以及电极界面演化所产生的背景。局部极值的存在只能证明信号具有峰状形貌，不能单独证明反应的化学身份。

本算法将任务分成三个层次：

- **检测（Detection）**：确定哪些位置存在局部峰、肩峰或可能被背景掩盖的反应特征。
- **配对（Pairing）**：寻找符合电化学物理约束的氧化峰与还原峰组合。
- **归属（Assignment）**：利用单曲线证据、相邻配方的信息和可选实验对照，判断哪一对最可能对应 Fc/Fc⁺，并在证据不足时拒绝识别。

### 1.2 目标

1. 自动识别不同电解液中的 Fc 氧化峰电位 `E_pa` 和 Fc⁺ 还原峰电位 `E_pc`。
2. 输出峰间距 `delta_Ep`、表观半波电位 `E_half` 及峰形、电流、信噪比等特征。
3. 处理双峰、肩峰、峰重叠、强背景、较大极化、单峰缺失等异常情况。
4. 利用同系列电解液配方的连续性，但不强制电位线性或单调变化。
5. 保留全部合理备选结果、质量控制标记及决策依据，支持人工复核。
6. 生成红色氧化峰、绿色还原峰的原曲线标注图。
7. 兼容高通量自动化平台的批处理、复测与后续数据分析。

### 1.3 非目标与限制

- 不假设所有曲线均存在可识别的 Fc 峰对，也不根据配方趋势凭空补全峰位。
- 不使用某一固定绝对电位作为所有溶剂体系的 Fc 真值。
- 不将观察到的半波电位变化直接解释为 Li⁺ 溶剂化自由能变化。
- 不保证仅凭单一 CV 曲线即可唯一确定化学归属；必要时需空白、浓度梯度或扫速验证。
- 初版不要求训练神经网络，也不以 LLM 作为常规寻峰的唯一依赖。

## 2. 输入输出与基本约定

### 2.1 推荐输入

以仪器原始 CSV/TSV/Parquet 为主，PDF 矢量提取作为兼容入口。

| 字段 | 单位/类型 | 要求 |
|---|---|---|
| `potential_V` | V | 必需，保持原始采样顺序 |
| `current_A` | A | 必需，统一为阳极电流为正的约定 |
| `time_s` | s | 推荐，用于扫描方向和循环识别 |
| `cycle_id` | integer | 推荐，多圈数据优先使用仪器标签 |
| `sample_id` | string | 必需，唯一标识 |
| `family_id` | string | 批处理必需，同一化学系列标识 |
| `composition` | object | 推荐，包含各组分比例、比例基准与单位 |
| `scan_rate_V_s` | V/s | 推荐 |
| `temperature_K` | K | 推荐，缺失时记录假设而非伪造测量值 |
| `reference_id` | string | 推荐，电位参考与标定方法 |
| `fc_concentration_mol_L` | mol/L | 可选 |
| `uncompensated_resistance_ohm` | Ω | 可选，需说明来源及已有补偿比例 |
| `electrode_area_cm2` | cm² | 可选 |
| `blank_sample_id` | string | 可选，与空白对照关联 |

电流可能原以 μA、mA 输出，输入适配器必须显式转换。不得凭数值大小推断单位。电位参比不明时保留 `as_exported`，不得擅自标为 vs. Li/Li⁺。

### 2.2 主要输出

- `E_pa_V`、`E_pc_V`：所选候选峰的电位。
- `E_half_V = (E_pa_V + E_pc_V)/2`：表观半波电位（只有可靠峰对才进入正式标定结果）。
- `delta_Ep_V = E_pa_V - E_pc_V`。
- `I_pa_A`、`I_pc_A`：原始峰处总电流；另存背景扣除后的峰电流。
- `assignment_status`：`accepted` / `review` / `single_peak` / `rejected`。
- `confidence_level`、`confidence_score`（未校准时不是概率）、候选排名、QC flags、配置与算法版本。
- 原始与处理曲线、候选峰表、峰对表、全局路径和可视化标注。

### 2.3 符号与数据约定

CV 为参数曲线 `(E(t), I(t))`，而非单值函数 `I(E)`。任何处理前均不得将整圈数据按电位排序。阳极分支一般为电位增加，阴极分支为电位降低；实际电流符号和扫描程序需从元数据确认。还原峰的总电流可能大于零，不能据此否认还原过程。

## 3. 此前实际处理流程

本节记录此前对话所报告的处理方案（A），其目的在于可追溯地说明历史盲判结果。以下代码为核心逻辑的整理，并非逐字恢复原始脚本；不声称本节代码在当前文档编制过程中被重新运行。

### 3.1 PDF 矢量路径提取

使用 PyMuPDF (`fitz`) 的 `page.get_drawings()` 提取曲线。利用 `items`、`color`、`rect`、`width`、`dashes` 等属性定位实验曲线及所属子图。历史方法以约 50 个绘图元素为候选曲线的经验阈值，不适用于任意 PDF。

```python
import fitz
import numpy as np
from scipy.signal import find_peaks

doc = fitz.open('all-families.pdf')
for page in doc:
    curves = [d for d in page.get_drawings() if len(d['items']) >= 50]
```

对于由连续直线段组成的路径，可提取起点与各段终点：

```python
points = np.array([tuple(d['items'][0][1])] +
                  [tuple(item[2]) for item in d['items']])
```

正式适配器必须验证路径类型、连续性、裁剪、子路径和绘制顺序；贝塞尔曲线或断开的虚线子路径不能直接套用该代码。PDF 可能简化原始采样点，因此其极值不一定等同于仪器原始数据的极值。

### 3.2 坐标标定

以横坐标刻度电位 `E_j` 和文字中心页面坐标 `x_j` 拟合：

$$x_j=mE_j+b,\qquad E_i=(x_i-b)/m$$

```python
m, b = np.polyfit(tick_potentials, tick_x_positions, 1)
potential = (points[:, 0] - b) / m
```

历史脚本利用同一页面的左右子图偏移约 `252.28346 pt`。正式实现应分别标定每个子图，而非依赖固定偏移。纵坐标向下增加，故页面 `y` 与电流方向相反。历史处理只需要极值位置和 PDF pt 显著性；正式实现应从纵轴刻度恢复真实电流单位并记录拟合残差。

### 3.3 单圈扫描分离

历史方法使用全局最低、最高电位点切分一条闭合路径，并拼接跨起点的反向扫描片段：

```python
lo, hi = np.argmin(potential), np.argmax(potential)
if lo < hi:
    forward = points[lo:hi+1]
    reverse = np.concatenate([points[hi:], points[:lo+1]])
```

仅适用于符合特定顺序的单圈曲线。若 `lo > hi`、存在多个循环、初始扫描不完整或路径不连续，应转入通用分割逻辑，不能简单跳过后声称处理完整。

### 3.4 局部极值检测

```python
ox_idx, ox_props = find_peaks(-forward[:, 1], prominence=0.7)
red_idx, red_props = find_peaks(reverse[:, 1], prominence=0.7)
```

历史报告参数：

| 项目 | 取值 |
|---|---|
| 初步峰显著性 | 1.3 PDF pt |
| 精细峰显著性 | 0.7 PDF pt |
| 候选峰报告范围 | 2.75–3.70 V（仅本批数据） |
| 最小峰宽 / 峰距 | 未设置 |
| 平滑、重采样、背景扣除 | 未进行 |
| iR 校正 | 未进行 |
| 峰电流比、模板拟合 | 未定量实现 |
| 峰归属与跨配方判断 | AI 定性判断 |
| PDF 标注匹配容差 | 3 mV（匹配容差，不是测量误差） |

显著性单位为页面 pt，不是 μA，不能直接在不同纵轴范围的图之间比较。此前报告的三位小数是坐标显示精度，不代表测量准确度。

### 3.5 实际与拟开发功能边界

| 功能 | 历史盲判 | 正式模块（拟） |
|---|---|---|
| 数据提取与局部寻峰 | 数值处理 | 通用输入、自动检测 |
| 基线、噪声、肩峰 | 未实现或定性观察 | 定量特征与不确定性 |
| 物理配对 | 定性判断 | 显式评分与约束 |
| 跨配方分析 | 定性判断 | 动态规划 / 全局图优化 |
| 置信度 | 定性等级 | 得分、区分度、实验校准 |
| 实验准确率 | 未验证 | 独立标注集和对照实验 |

## 4. 电化学物理约束

### 4.1 单电子反应与峰间距

$$\mathrm{Fc}\rightleftharpoons\mathrm{Fc}^{+}+e^-$$

对于理想可逆、平面电极、半无限扩散、适当扫描窗口的单电子反应：

$$\Delta E_p=E_{pa}-E_{pc}\approx\frac{2.218RT}{nF}$$

在 298.15 K、`n=1` 时约为 57 mV，教材中也常近似写为 59 mV。标准条件下 `E_pa > E_pc`；实测偏离可能来自有限动力学、背景重叠、参比漂移、吸附及欧姆极化。57 mV 是理论参照而非固定阈值。

如电流符号正确且无既有补偿，近似有：

$$E_{\mathrm{corr}}(t)=E_{\mathrm{obs}}(t)-I(t)R_u$$

$$\Delta E_{p,\mathrm{obs}}\approx\Delta E_{p,\mathrm{intrinsic}}+R_u(I_{pa}-I_{pc})$$

`I` 必须使用 A、`R_u` 使用 Ω。校正需使用总电流并避免重复补偿；校正后应重新检测峰，不能仅从峰间距扣去一个固定量。强背景或形貌畸变时此关系只是近似。缺少可靠 `R_u` 时保留原始电位并加 QC 标记。

### 4.2 表观半波电位

$$E_{1/2,\mathrm{app}}=\frac{E_{pa}+E_{pc}}{2}$$

这是常用的 Fc 标定估计量，不一定严格等于形式电位 `E°′`。氧化态与还原态扩散系数差异、非可逆动力学、液接电位和未补偿电阻均可能造成偏差。没有可靠峰对时不得输出正式半波电位；候选中点可保存在诊断表中并明确标为暂定。

### 4.3 峰电流、扫速与浓度

兰德尔斯–塞夫奇克方程（Randles–Ševčík Equation）：

$$|I_p|=0.4463nFAC\sqrt{\frac{nFDv}{RT}}$$

其中面积、浓度、扩散系数应采用一致单位制，例如 `A` 用 m²、`C` 用 mol/m³、`D` 用 m²/s。理想条件下峰电流与浓度 `C` 和扫速平方根 `sqrt(v)` 成正比。适当的反向扫描窗口、扩散行为与背景修正条件下，氧化、还原峰电流绝对值之比应接近 1，但不能在强背景下直接使用总电流比。

$$I_{\mathrm{total}}=I_{\mathrm{Fc}}+I_{\mathrm{background}}+I_{\mathrm{other}}$$

峰电荷 `Q = integral(I_faradic dt)` 可作为辅助特征，但受扫描窗口与扩散尾部截断影响，不强制氧化、还原积分电荷严格相等。

### 4.4 峰形与配方连续性

典型扩散峰常有快速上升与较缓慢衰减的尾部；持续上升背景、尖锐瞬态或多峰不直接等于 Fc。相邻配方往往有相近的形式电位及峰形，但盐浓度、配位结构、离子缔合、参比电位、液接电位及相变可能导致真实突变。因此连续性仅作软约束，不强制线性、单调或跨化学系列共享同一个绝对电位。

## 5. 正式算法总体架构

```mermaid
flowchart TD
    A[原始 CV 与元数据] --> B[输入校验与扫描分割]
    B --> C[可选 iR 校正与重采样]
    C --> D[噪声与背景估计]
    D --> E[局部峰与肩峰候选检测]
    E --> F[特征提取与峰对构造]
    F --> G[局部物理评分]
    G --> H[跨配方全局优化]
    H --> I[置信度与 QC]
    I --> J[自动接受]
    I --> K[人工或 AI 复核]
    I --> L[单峰或拒绝识别]
    J --> M[JSON CSV 图像与审计记录]
    K --> M
    L --> M
```

推荐三级架构：一级确定性数值处理（NumPy/SciPy）；二级物理约束与全局优化；三级仅对异常调用人工或 AI 复核，并保存其结论与修改记录。一级、二级在无 LLM 环境下仍应完整运行。

## 6. 数据预处理与背景估计

本节为拟实现规范（C）。所有处理步骤均保留原始数据，并记录参数。

### 6.1 输入校验与循环分割

- 检查单位、有限数值、采样顺序、时间单调性及重复数据点。
- 依据仪器循环标签或 `dE/dt` 的稳健符号识别正反向扫描；用最小持续点数抑制转折处抖动。
- 对连续电位平台、保持段、预处理段、缺失分支、多个循环分别标记；不得跨循环拼接峰对。
- 优先选择预先指定的循环；如选择稳定循环，应记录选择规则。多圈结果可单独输出并比较重复性。
- 只在单个分支内按电位方向整理数据；反向分支可反转为升序用于计算，仍需保留真实扫描方向与原始索引。

### 6.2 重采样与平滑

初始建议使用 2 mV 等间距网格，单分支内采用线性插值或保形插值（PCHIP）；不跨大缺口，不外推。原始步长过粗时不得将插值后的密集网格误认为新信息。

Savitzky–Golay 滤波初始物理窗口 15 mV、三阶多项式。窗口必须换算成奇数点数，且大于多项式阶数；分支过短时关闭或缩短窗口并记录。对不同窗口做敏感性测试；平滑后检测到的峰位应回到原始曲线附近进行确认。

### 6.3 噪声估计

从去趋势残差或无峰区域估计噪声：

$$\hat\sigma=1.4826\,\mathrm{median}(|r_i-\mathrm{median}(r)|)$$

其中 MAD 为中位数绝对偏差（Median Absolute Deviation）。强反应区不宜用于估计仪器噪声；若无可靠无峰区，则记录噪声估计不可信，降低自动接受权限。采用独立的仪器噪声下限避免零噪声导致阈值失效。

### 6.4 背景估计

建议按证据质量依次使用：

| 方法 | 场景 | 注意事项 |
|---|---|---|
| 匹配空白 CV 差分 | 有无 Fc 的相同配方、扫速、循环和参比 | 需检查参比漂移和 Fc 对界面过程的影响 |
| 局部稳健线性/低阶多项式 | 独立峰、缓慢变化的背景 | 排除峰区，避免拟合吞掉峰尾 |
| 平滑样条或迭代非对称基线 | 宽背景且多个候选峰 | 阳极/阴极分别拟合，限制过拟合 |
| 无可靠基线 | 强重叠、持续分解 | 保留原始信号候选，特征标记缺失，不伪造峰电流 |

对各分支定义 `I_res(E) = I_raw(E) - B(E)`。可先检测显著峰，屏蔽峰区后拟合基线，再迭代检测。背景结果须保存，且不得仅凭某种基线产生的峰就自动确定化学归属。不同基线方案造成峰位或峰电流明显变化时，添加 `BASELINE_SENSITIVE`。

## 7. 候选峰检测及特征提取

### 7.1 局部极值

对背景修正后的电流，阳极方向寻找 `I_res` 的极大值，阴极方向寻找 `-I_res` 的极大值。原始信号同时保留一套候选用于交叉检查。

```python
from scipy.signal import find_peaks

p_min = max(config.min_prominence_A, config.min_snr * noise_A)
ox, ox_props = find_peaks(I_forward_res, prominence=p_min)
red, red_props = find_peaks(-I_reverse_res, prominence=p_min)
```

峰显著性（Peak Prominence）为峰顶与左右基底中较高者的高度差：

$$P=h_{\mathrm{peak}}-\max(h_L,h_R)$$

初始信噪比阈值 3，仅作候选生成阈值而非化学身份阈值。搜索时屏蔽转折点附近约 20 mV；若目标峰接近边界，保留截断警告而非直接认定不存在。

### 7.2 肩峰与重叠峰

`find_peaks` 只能找到局部极值。对于无显著极值但疑似存在肩峰的曲线，建议：

1. 在平滑后的单分支上计算一阶与二阶导数，寻找持续的斜率变化与曲率异常。
2. 联合背景扣除、多尺度窗口和相邻配方候选，生成肩峰搜索区间。
3. 必要时使用扩散峰模板或电化学数值模型进行局部拟合，并与仅背景模型比较残差和模型复杂度。
4. 仅当肩峰在多个合理处理参数下稳定时，保留为 `shoulder` 或 `fitted` 候选；不得将拟合峰描述为原始局部极值。

若背景斜率始终抵消 Fc 峰下降段的斜率，则总电流可保持单调，局部寻峰无法发现 Fc。此时允许拒绝识别。

### 7.3 候选特征

| 字段 | 定义 |
|---|---|
| `candidate_id`, `branch`, `cycle_id` | 峰唯一标识、方向及循环 |
| `peak_type` | `observed` / `shoulder` / `fitted` |
| `E_peak_V` | 指定信号上的峰位置 |
| `raw_index`, `raw_E_V`, `raw_I_A` | 与原始点对应关系 |
| `I_res_A` | 背景修正电流，未知则 null |
| `prominence_A`, `snr` | 峰显著性和信噪比 |
| `width_V` | 以半显著性高度等明确规则得到的峰宽 |
| `left_width_V`, `right_width_V` | 峰两侧宽度与不对称性 |
| `shape_score` | 模板或形貌一致性 |
| `Q_C` | 可选背景修正积分电荷 |
| `E_uncertainty_V` | 可估计时提供，缺失不得填 0 |
| `flags` | 截断、重叠、基线敏感等 |

峰宽以 V 为单位，而非点数。检测结果应去重，但不得合并未经验证的相邻反应。对于处理后的峰，标注时可显示原始曲线对应电位及拟合位置的区别。

## 8. 峰对构造与局部评分

### 8.1 候选空间

对第 `k` 个配方：

$$O_k=\{o_{k,1},\ldots,o_{k,m}\},\qquad R_k=\{r_{k,1},\ldots,r_{k,n}\}$$

$$C_k=O_k\times R_k$$

仅在相同循环、参比和适当分支之间配对；不允许混配来自不同实验的峰。常规 Fc 峰对要求 `E_pa > E_pc`，否则标记为不符合常规配对条件。单峰与空状态作为独立状态保存，禁止虚构缺失一侧。

### 8.2 峰间距评分

$$S_{\Delta E}=\exp\left[-\frac{(\Delta E_p-\mu)^2}{2\sigma^2}\right]$$

初始建议 `mu=0.080 V`，`sigma=0.060 V`；仅用于本批 5 mV/s 数据的初始测试。有可靠 iR 或动力学模型时按体系修正预期中心，避免统一假定动力学完全相同。

| 峰间距 | 初始诊断解释（非硬阈值） |
|---|---|
| ≤ 0 mV | 常规配对不成立 |
| 0–40 mV | 可能异常，也可能受非理想过程影响 |
| 40–90 mV | 强支持 |
| 90–150 mV | 较合理 |
| 150–200 mV | 需复核 |
| 200–300 mV | 显著异常 |
| > 300 mV | 极低置信度 |

### 8.3 峰电流比评分

$$r=\frac{|I_{pa,\mathrm{res}}|}{|I_{pc,\mathrm{res}}|},\qquad S_r=\exp\left[-\frac{(\ln r)^2}{2\sigma_r^2}\right]$$

建议 `sigma_r=0.7` 作为待验证起点。对数形式使 `r=2` 和 `r=0.5` 获得相同惩罚。如果背景不可靠、电流近零或背景修正后方向不符，则该项标记缺失或无效，不直接计算。

### 8.4 显著性评分

为避免强背景大峰主导，用饱和型得分：

$$S_P=1-\exp(-P/P_0),\qquad S_{P,\mathrm{pair}}=\sqrt{S_{P,a}S_{P,c}}$$

`P0` 建议以噪声的倍数设定（初始 5 倍），而不是不同图共享同一个页面显著性。弱峰一侧会降低整个峰对得分。

### 8.5 峰形评分

对可靠的实验 Fc 模板或理论 CV 模板，在峰位对齐、适当尺度归一化并保留宽度特征后计算余弦相似度：

$$s=\frac{\boldsymbol I\cdot\boldsymbol T}{\|\boldsymbol I\|\,\|\boldsymbol T\|}$$

可将 `s` 裁剪至 `[0,1]`，两侧取几何平均。模板允许合理宽度、动力学及扫描窗口变化；不得利用过度自由的伸缩让任意峰拟合成功。没有可靠模板时该项缺失，不给默认满分。

### 8.6 局部综合评分与缺失特征

继承上一轮建议的权重：峰间距 0.30、峰电流比 0.20、峰形 0.15、显著性 0.10、跨配方连续性 0.25。前四项构成局部评分，总权重为 0.75；连续性放入全局转移，避免重复计算。

定义特征可用性 `a_j ∈ {0,1}`，分值 `s_j ∈ [0,1]`：

$$L=\frac{\sum_j w_j a_j s_j}{\sum_j w_j a_j},\qquad q=\frac{\sum_j w_j a_j}{0.75}$$

若分母为零则不评分。`q` 为证据覆盖率。推荐有效局部得分 `L_eff = L × q`，等价于按原始四项权重归一化且缺失项不提供支持；同时保留 `L` 与 `q` 供审计。这样不会因缺失不利特征而提高得分。缺失项不应被解释为化学反证；需通过置信度或复核处理。参数需根据验证集调整。

### 8.7 单曲线候选排序

```python
for a in oxidation_candidates:
    for c in reduction_candidates:
        if a.cycle_id != c.cycle_id or a.E_peak_V <= c.E_peak_V:
            continue
        gap = a.E_peak_V - c.E_peak_V
        midpoint = (a.E_peak_V + c.E_peak_V) / 2
        scores, available = compute_physical_features(a, c, metadata)
        save_pair(a, c, gap, midpoint, scores, available)
```

保留所有合理候选或按明确规则裁剪，记录裁剪原因；必须防止一侧最高峰独占所有配对。对于可能的多个可逆反应，只选一个 Fc 主归属并保存竞争候选，不把全部可逆峰自动视为 Fc。

## 9. 跨配方全局优化

### 9.1 化学系列与邻接关系

同系列样品按已知组成变量 `x` 排序。例如 DME:共溶剂为 0:4、1:3、2:2、3:1 时，可以在确认比例基准一致的前提下使用 `x = 0, 0.25, 0.5, 0.75` 作为名义 DME 分数。若比例是摩尔比，则该值是摩尔分数；若为体积比，则为体积分数，不能混用。纯 DME 对照只有在盐浓度、温度、参比及其他关键条件可比时才可作为同一系列端点；否则仅作弱参考。

每个配方是一个阶段，候选峰对是该阶段的节点。边表示相邻配方的候选转移，允许缺失和不连续。没有组成信息的样品仅运行局部模型；多维配方空间可在后续版本采用近邻图或因子图优化，不将一维动态规划直接用于任意图。

### 9.2 连续性评分

对候选峰对 `u` 和 `v`，设 `d_x = |x_v-x_u|`，定义归一化残差：

$$z_E=\frac{E_{1/2,v}-E_{1/2,u}}{\sqrt{s_{E,0}^2+(s_{E,x}d_x)^2+u_{E,u}^2+u_{E,v}^2}}$$

$$z_D=\frac{\Delta E_{p,v}-\Delta E_{p,u}}{\sqrt{s_{D,0}^2+(s_{D,x}d_x)^2+u_{D,u}^2+u_{D,v}^2}}$$

其中 `s` 表示经验转移尺度，`u` 表示峰位估计不确定度；未知不确定度使用明确配置的保守估计并标记。转移尺度需与配比单位一致。

使用胡贝尔损失（Huber Loss）：

$$\rho_\delta(z)=\begin{cases}\tfrac12 z^2,& |z|\le\delta\\ \delta(|z|-\tfrac12\delta),&|z|>\delta\end{cases}$$

可将惩罚映射为有界转移分值：

$$T(u,v)=\exp[-\alpha\rho_\delta(z_E)-(1-\alpha)\rho_\delta(z_D)]$$

初始建议 `alpha=0.7`，`delta=1.5`。该得分对电位变化方向对称，不强制正移。必要时为峰形连续性增加独立项，但应避免与局部峰形评分重复计权。对重复配方应先比较重复性，不能将 `d_x=0` 当作导数除数。

### 9.3 全局目标函数

历史讨论采用局部得分减去相邻电位与峰间距的鲁棒惩罚。为使局部项和转移项量纲一致、避免缺失状态获得无条件优势，本文给出如下可执行版本（属于新增实现细化）：

$$J(c_1,\ldots,c_N)=\sum_{k=1}^{N}U_k(c_k)+\lambda\sum_{k=2}^{N}V_k(c_{k-1},c_k)$$

- 对完整峰对：`U = 0.75 × (L_eff - tau_pair)`；`tau_pair` 是接受峰对的基准成本，初始 0.45。
- 对拒识状态 `NULL`：`U = 0`，不生成峰电位。
- 对单峰状态：初版仅作为局部诊断输出，暂不参与全局峰对搜索，避免用缺失中点进行伪连续性计算。
- 对两个完整峰对：`V = T - tau_transition`，初始 `tau_transition=0.5`，可正可负。
- 对任何涉及 `NULL` 的转移：`V = 0`，不赠送连续性奖励；连续性在缺失处中断。可在后续版本加入跨空缺连接，前提是按实际组成间隔计算并记录。
- `lambda=0.25` 为初始连续性权重。参数是工程起点而非实验确定值；局部得分极差、缺失特征或峰形不可信时不得仅靠连续性被自动接受。

这一形式与前述 75% 局部证据、25% 连续性权重的设计思想相对应，但并不声称这些权重具有统计概率含义。必须验证拒识成本与转移奖励对不同候选数量、缺失比例的影响。

### 9.4 动态规划求解

每个阶段令 `C'_k = C_k ∪ {NULL}`。初始化与递推：

$$D_1(j)=U_1(j)$$

$$D_k(j)=U_k(j)+\max_{i\in C'_{k-1}}[D_{k-1}(i)+\lambda V_k(i,j)]$$

保存每个状态的最优前驱，末端选择最高得分状态并回溯。复杂度 `O(sum(M_{k-1} M_k))`，若每阶段最多 M 个状态，则为 `O(N M²)`。

```python
# states[k] contains pair states and a NULL state
D = [{s.id: unary(s) for s in states[0]}]
back = [{}]
for k in range(1, len(states)):
    dk, bk = {}, {}
    for s in states[k]:
        options = [
            (D[k-1][p.id] + lam * transition(p, s), p.id)
            for p in states[k-1]
        ]
        best_score, best_id = max(options, key=lambda item: item[0])
        dk[s.id] = unary(s) + best_score
        bk[s.id] = best_id
    D.append(dk)
    back.append(bk)
# Recover final path through stored predecessors.
```

代码为伪实现，需补充空输入处理、稳定 tie-break、数值检查与回溯。相同得分应使用固定候选 ID 规则以确保可复现。

### 9.5 防止过度依赖配方趋势

- 同时保留 `local_best` 与 `global_best`，若不同，记录改选原因。
- 将 `lambda=0` 的局部模型作为基线，比较不同连续性权重下的稳定性。
- 若高质量局部候选显著偏离相邻配方，不应直接删除，标记 `COMPOSITION_OUTLIER` 并优先复测。
- 缺少直接峰证据的配方不得通过插值生成一个已确认峰。趋势预测只能作为待测试的搜索区间。
- 不将未经验证的历史盲判值作为硬锚点；使用经实验确认的峰时记录锚点来源与误差。

## 10. 置信度、拒识与质量控制

### 10.1 局部与全局区分度

局部区分度为最佳与第二候选的得分差：

$$M_{\mathrm{local}}=S_1-S_2$$

全局区分度建议使用“固定当前节点后的最优路径分值”：

$$G_k(c)=\max_{\mathbf c:c_k=c}J(\mathbf c)$$

$$M_{\mathrm{global},k}=G_k(c_k^*)-\max_{c\neq c_k^*}G_k(c)$$

可用前向与后向动态规划得到各节点的 `G_k`，避免对每个节点重算全路径；计算时需包含 `NULL` 作为竞争者。如果只有一个完整候选，仍须比较拒识状态；唯一候选不代表可靠。全局区分度以目标函数单位表示，不是概率。

### 10.2 决策规则（初始工程配置）

| 输出 | 条件（建议初始值，待验证） | 后续动作 |
|---|---|---|
| `accepted` | 完整峰对，`L_eff >= 0.65`，`q >= 0.75`，`M_global >= 0.10`，无阻断 QC | 输出可用于后续计算的表观半波电位 |
| `review` | 存在合理峰对，但未满足自动接受条件或竞争候选接近 | 输出暂定峰位、备选与原因，不自动写入标定值 |
| `single_peak` | 只有一侧峰具有支持证据 | 输出该侧峰，`E_half_V=null` |
| `rejected` | 无可靠峰对，或全局最优为 NULL 且无合理单峰 | 输出缺失及复测建议 |

以上阈值不是此次历史实际使用的参数。若无全局信息，则使用局部区分度及单曲线专用阈值（初始同样设 0.10），并注明 `LOCAL_ONLY`。对于极低质量、参比不明或仅由拟合推断的候选，默认不能自动接受。配置应支持不同实验条件的阈值覆盖，但每次覆盖须可追溯。

置信度等级 `high/medium/low/unresolved` 与决策状态分开；例如一个表观得分较高但缺乏必要的实验验证的候选仍可处于 `review`。若需要输出 `confidence_score`，初版可使用 `L_eff`（命名为 `heuristic_score` 更清晰），同时单独输出证据覆盖率与区分度。只有在独立真值集上验证并校准后，才能将某个分值解释为概率。

### 10.3 质量控制标记

| QC Flag | 说明 |
|---|---|
| `HIGH_CONFIDENCE` | 满足配置中的高可信条件，不等于化学确证 |
| `LARGE_PEAK_SEPARATION` | 峰间距异常，初始建议 >150 mV 触发复核 |
| `SMALL_PEAK_SEPARATION` | 峰间距异常小，需检查机制或错配 |
| `MULTIPLE_OXIDATION_PEAKS` | 存在竞争性阳极候选 |
| `MULTIPLE_REDUCTION_PEAKS` | 存在竞争性阴极候选 |
| `BACKGROUND_DOMINATED` | 背景过强，峰可能被掩盖 |
| `BASELINE_SENSITIVE` | 候选对基线参数敏感 |
| `LOW_SNR` | 峰信噪比不足 |
| `NOISE_ESTIMATE_UNRELIABLE` | 缺少可信噪声估计 |
| `POSSIBLE_PEAK_OVERLAP` | 疑似反应峰重叠 |
| `SHOULDER_ONLY` | 仅肩峰或拟合证据 |
| `EDGE_TRUNCATED` | 峰靠近扫描转折点或窗口边缘 |
| `MISSING_OXIDATION_PEAK` | 缺少可靠氧化峰 |
| `MISSING_REDUCTION_PEAK` | 缺少可靠还原峰 |
| `COMPOSITION_OUTLIER` | 偏离系列演化趋势 |
| `GLOBAL_LOCAL_DISAGREEMENT` | 全局选择与局部最优不同 |
| `AMBIGUOUS_ASSIGNMENT` | 峰归属存在竞争解释 |
| `NO_RELIABLE_PAIR` | 无可靠完整峰对 |
| `IR_UNCORRECTED` | 未进行可靠 iR 校正 |
| `REFERENCE_UNKNOWN` | 原始电位参考不明 |
| `LOCAL_ONLY` | 无可用跨配方信息 |
| `PDF_DIGITIZED` | 来源为 PDF 矢量提取而非原始仪器数据 |
| `INCOMPLETE_CYCLE` | 缺少可配对的完整扫描 |

应配置 `info/warning/blocker` 级别；例如无法确认参比的结果仍可在原标尺上报告候选，但不能作为绝对电位标定直接使用。标记触发原因、阈值和相关候选 ID 均应写入结果。

## 11. 典型案例与盲判基准

以下为此前对话中报告的 29 条不同配方 CV 的候选归属，沿用原图电位标尺，未经背景扣除、iR 校正和独立化学验证。数值用于历史结果回归对照，不应作为训练真值。左右重复子图不是独立实验；FEC 页使用包含全部配方的面板。

### 11.1 全部历史候选

| 体系 | 配比 | CV ID | Epa / V | Epc / V | E1/2 / V | ΔEp / mV | 历史定性置信度 |
|---|---|---|---:|---:|---:|---:|---|
| LiFSI/DME | 1:4 | CV002 | 3.389 | 3.320 | 3.355 | 69 | 高 |
| LiFSI/DME | 1:8.9 | CV007 | 3.431 | 3.374 | 3.403 | 57 | 高 |
| DME–PC | 0:4 | CV010 | 3.157 | 3.069 | 3.113 | 88 | 高 |
| DME–PC | 1:3 | CV013 | 3.231 | 3.139 | 3.185 | 92 | 高 |
| DME–PC | 2:2 | CV016 | 3.279 | 3.203 | 3.241 | 76 | 高 |
| DME–PC | 3:1 | CV019 | 3.339 | 3.263 | 3.301 | 76 | 高 |
| DME–DX | 1:3 | CV022 | 3.383 | 3.007 | 3.195 | 376 | 低 |
| DME–DX | 2:2 | CV031 | 3.278 | 3.040 | 3.159 | 238 | 低 |
| DME–DX | 3:1 | CV035 | 3.347 | 3.239 | 3.293 | 108 | 高 |
| DME–EMC | 0:4 | CV038 | 3.213 | 3.119 | 3.166 | 94 | 高 |
| DME–EMC | 1:3 | CV041 | 3.267 | 3.151 | 3.209 | 116 | 高 |
| DME–EMC | 2:2 | CV044 | 3.295 | 3.213 | 3.254 | 82 | 高 |
| DME–EMC | 3:1 | CV047 | 3.365 | 3.265 | 3.315 | 100 | 高 |
| DME–FEC | 0:4 | CV051 | 2.999 | — | — | — | 低 |
| DME–FEC | 1:3 | CV055 | 3.091 | 3.019 | 3.055 | 72 | 中 |
| DME–FEC | 2:2 | CV058 | — | — | — | — | 无法确定 |
| DME–FEC | 3:1 | CV064 | 3.329 | 3.247 | 3.288 | 82 | 中 |
| DME–FEMC | 0:4 | CV068 | 3.073 | 2.957 | 3.015 | 116 | 高 |
| DME–FEMC | 1:3 | CV072 | 3.171 | 3.023 | 3.097 | 148 | 中 |
| DME–FEMC | 2:2 | CV075 | 3.248 | 3.158 | 3.203 | 90 | 中 |
| DME–FEMC | 3:1 | CV079 | 3.328 | 3.254 | 3.291 | 74 | 高 |
| DME–SFL | 0:4 | CV086 | 3.237 | 3.165 | 3.201 | 72 | 高 |
| DME–SFL | 1:3 | CV089 | 3.269 | 3.189 | 3.229 | 80 | 高 |
| DME–SFL | 2:2 | CV093 | 3.301 | 3.219 | 3.260 | 82 | 高 |
| DME–SFL | 3:1 | CV096 | 3.335 | 3.257 | 3.296 | 78 | 高 |
| DME–THF | 0:4 | CV099 | 3.389 | 3.221 | 3.305 | 168 | 中 |
| DME–THF | 1:3 | CV103 | 3.321 | 3.245 | 3.283 | 76 | 高 |
| DME–THF | 2:2 | CV106 | 3.429 | 3.233 | 3.331 | 196 | 中 |
| DME–THF | 3:1 | CV114 | 3.363 | 3.291 | 3.327 | 72 | 高 |

历史表格的等级计数：高 19、中 6、低 3、无法确定 1；完整候选峰对 27 组、独立氧化候选 1 个、未归属 1 条。这里的覆盖率或高置信度比例不是识别准确率。

### 11.2 SFL 0:4：最高峰不是唯一选择

历史候选：阳极 3.237 V（6.3 PDF pt）与 3.457 V（29.0 PDF pt）；阴极主要候选 3.165 V（22.4 PDF pt），另有 3.139 V（1.7 PDF pt）。

- 3.237/3.165 V：峰间距 72 mV，中点 3.201 V，与相邻配方 3.229、3.260、3.296 V 连续。
- 3.457/3.165 V：峰间距 292 mV，中点 3.311 V；氧化峰更强，但配对与趋势支持较弱。

历史优先选择前者。软件回归测试应保留两套候选，避免“取最高峰”策略。

### 11.3 FEC 1:3：多组竞争性峰对

| 阳极候选 / V | 显著性 / PDF pt | 阴极候选 / V | 显著性 / PDF pt |
|---:|---:|---:|---:|
| 2.827 | 13.5 | 2.789 | 0.8 |
| 3.091 | 6.2 | 3.019 | 17.1 |
| 3.373 | 32.1 | 3.203 | 5.8 |

完整组合的峰间距矩阵（mV）：

| 阳极 \ 阴极 | 2.789 | 3.019 | 3.203 |
|---|---:|---:|---:|
| 2.827 | 38 | -192 | -376 |
| 3.091 | 302 | 72 | -112 |
| 3.373 | 584 | 354 | 170 |

历史优先 3.091/3.019 V，但 2.827/2.789 V 的弱还原峰方案和 3.373/3.203 V 方案不能被严格排除。应标记竞争峰与复核，不依靠单一峰间距或显著性自动确证。

### 11.4 FEMC 2:2：双氧化峰

3.248 V（7.5 PDF pt）与 3.364 V（39.6 PDF pt）竞争 3.158 V 的阴极峰，间距分别为 90 和 206 mV。历史优先 3.248 V，但必须保存第二候选；该实例检验饱和显著性评分及全局约束是否能避免强峰支配。

### 11.5 DX 1:3 与 2:2：大峰间距

376 mV 和 238 mV 的历史候选可能受动力学、未补偿电阻、重叠或错配影响。初版不应自动输出用于校准的正式半波电位，应请求原始数据、EIS 电阻或空白对照。

### 11.6 FEC 2:2：拒识

历史判断未发现可信完整峰对；持续上升背景可能掩盖信号。该条数据用于验证拒识路径：输出 null、明确 QC，禁止从邻近配方直接插值并标为已识别峰。后续可用独立背景扣除与肩峰模型重新评估。

### 11.7 跨配方趋势

PC、EMC、FEMC、SFL 历史候选中点整体随 DME 比例增加而正移，THF 不表现为严格单调变化。此现象只用于解释历史盲判的软约束，不能作为普适规律写入硬规则。

## 12. 配置文件建议

以下 YAML 汇总历史讨论与本文新增实施参数。所有初始数值均为待验证默认值，不能以历史盲判准确率为依据声称最优。电位单位统一为 V、电流为 A；名称以 `_mV` 结尾的参数由读取层转换。

```yaml
algorithm:
  name: physics_constrained_fc_tracking
  version: '0.1.0'
  deterministic: true

input:
  potential_unit: V
  current_unit: A
  current_sign: anodic_positive
  prefer_instrument_raw: true
  allow_pdf_vector: true

preprocessing:
  split_scan_direction: true
  cycle_selection: configured_or_all
  ir_correction: metadata_only
  resample_uniform_potential: true
  potential_step_mV: 2.0
  smoothing:
    enabled: true
    method: savitzky_golay
    window_mV: 15.0
    polyorder: 3
  noise:
    method: robust_mad
    noise_floor_A: null  # instrument-specific; required if estimate invalid
  baseline:
    enabled: true
    method: adaptive
    prefer_matched_blank: true
    preserve_raw_signal: true

peak_detection:
  adaptive_prominence: true
  min_prominence_A: null  # derive from noise unless calibrated
  min_snr: 3.0
  min_width_mV: null     # configure from validation
  min_distance_mV: null
  detect_shoulder_peaks: true
  exclude_turning_points: true
  edge_exclusion_mV: 20.0
  absolute_search_window_V: null  # no universal fixed window
  prominence_saturation_snr: 5.0

physical_constraints:
  electron_number: 1
  temperature_K_default: 298.15
  peak_separation:
    ideal_mV: 57.0
    expected_mV: 80.0
    tolerance_mV: 60.0
    review_above_mV: 150.0
  current_ratio:
    expected: 1.0
    log_sigma: 0.7

scoring:
  peak_separation: 0.30
  current_ratio: 0.20
  peak_shape: 0.15
  prominence: 0.10
  composition_continuity: 0.25
  missing_feature_policy: coverage_penalty
  pair_acceptance_cost: 0.45

global_optimization:
  enabled: true
  method: dynamic_programming
  continuity_loss: huber
  huber_delta: 1.5
  half_wave_transition_weight: 0.70
  transition_center: 0.50
  # initial scales only; validate per composition convention
  midpoint_floor_mV: 25.0
  midpoint_scale_mV_per_fraction: 250.0
  separation_floor_mV: 25.0
  separation_scale_mV_per_fraction: 200.0
  unknown_peak_uncertainty_mV: 10.0  # assumed, not measured
  enforce_monotonicity: false
  enforce_linearity: false
  allow_missing_states: true
  connect_across_missing: false

quality_control:
  min_effective_score_for_acceptance: 0.65
  min_evidence_coverage: 0.75
  min_global_margin: 0.10
  min_local_margin: 0.10
  allow_ambiguous_assignment: true
  allow_single_peak_output: true
  allow_rejection: true
  retain_alternative_candidates: true
  require_review_for_shoulder_only: true

output:
  oxidation_potential: true
  reduction_potential: true
  half_wave_potential: true
  peak_separation: true
  heuristic_score: true
  qc_flags: true
  annotated_cv: true
  save_raw_and_processed: true
  save_all_candidates: true
  save_config_snapshot: true
  oxidation_color: '#E81018'
  reduction_color: '#05A81F'
  use_hollow_for_review: true
```

`null` 参数必须由配置验证器明确处理。例如未知噪声阈值不能被自动转换为 0；若噪声无效且无仪器阈值，候选仍可用于诊断，但不得自动接受。温度默认值只用于理论比较，输出中应标明 `temperature_assumed=true`。

## 13. 软件架构与输出协议

### 13.1 推荐项目结构

```text
fc_peak_tracking/
├── pyproject.toml
├── README.md
├── configs/
│   └── default.yaml
├── src/fc_peak_tracking/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── models.py
│   ├── io/
│   │   ├── raw_cv.py
│   │   └── pdf_vector.py
│   ├── preprocessing/
│   │   ├── cycles.py
│   │   ├── ir_correction.py
│   │   ├── resampling.py
│   │   ├── noise.py
│   │   └── baseline.py
│   ├── detection/
│   │   ├── extrema.py
│   │   ├── shoulders.py
│   │   └── features.py
│   ├── assignment/
│   │   ├── pairing.py
│   │   ├── scoring.py
│   │   ├── tracking.py
│   │   └── confidence.py
│   ├── qc.py
│   ├── plotting.py
│   └── reporting.py
└── tests/
    ├── unit/
    ├── integration/
    ├── synthetic/
    └── regression/
```

建议 Python 3.10+、NumPy、SciPy、pandas、Matplotlib、PyYAML、pytest；PyMuPDF 为可选 PDF 输入和标注依赖。配置、数据模型、数学算法、文件 I/O 与绘图分离；核心模块不应依赖 UI 或商业模型 API。

### 13.2 核心接口（设计示例）

```python
def analyze_cv(trace, config, *, blank=None):
    """Return local candidates, pair scores, diagnostics and trace metadata."""
    ...

def track_family(local_results, composition, config):
    """Return global assignments and node-conditioned path margins."""
    ...

def finalize_assignment(local_result, global_result, config):
    """Apply QC, confidence, abstention and calibration eligibility."""
    ...
```

单样品、批次及重跑模式均应使用相同的核心接口。异常样品不得导致整个批次中断；输入损坏应有独立错误状态及可追踪日志。

### 13.3 输出 JSON 示例

下例仅说明字段结构。峰位借用历史 SFL 0:4 候选，非自动算法实测输出；分值保留 null 以避免虚构。

```json
{
  "sample_id": "CV086",
  "family_id": "DME-SFL",
  "composition_label": "0:4",
  "algorithm_version": "0.1.0-draft",
  "source_type": "pdf_vector",
  "reference_scale": "as_exported",
  "assignment_status": "review",
  "confidence_level": "unresolved",
  "selected_candidate": {
    "E_pa_V": 3.237,
    "E_pc_V": 3.165,
    "candidate_midpoint_V": 3.201,
    "delta_Ep_V": 0.072,
    "heuristic_score": null,
    "evidence_coverage": null,
    "global_margin": null
  },
  "E_half_V": null,
  "calibration_eligible": false,
  "alternatives": [
    {"E_pa_V": 3.457, "E_pc_V": 3.165, "delta_Ep_V": 0.292}
  ],
  "qc_flags": ["PDF_DIGITIZED", "IR_UNCORRECTED", "REFERENCE_UNKNOWN", "MULTIPLE_OXIDATION_PEAKS"],
  "decision_reason": "Historical illustrative candidate; automated scoring not executed.",
  "config_hash": null
}
```

正式输出中 `E_half_V` 仅在满足标定使用条件时写入；若需要保留已接受但尚未确定参比的相对标尺中点，可使用 `candidate_midpoint_V` 并保留 `calibration_eligible=false`。推荐同时生成 `summary.csv`、`peak_candidates.csv`、`pair_candidates.csv`、`global_paths.json`、`qc_report.json`、配置快照和处理日志。

### 13.4 原图标注规范

- 红色实心圆：接受的 Fc 氧化峰；绿色实心圆：接受的 Fc⁺ 还原峰。
- 对复核、单峰或低置信度候选使用对应颜色空心圆，并加图例；多个备选可另绘诊断图，避免正式图中产生歧义。
- 拒识状态不标注虚构峰位，可在图例或状态栏写明 `No reliable Fc pair`。
- 原始局部峰标记应落在原始曲线对应坐标。背景校正峰、肩峰或拟合峰使用不同符号，并明确与原始极值的区别。
- 保留坐标轴、配方、CV ID、扫描速率、循环及参比标识；PDF 同一曲线重复展示时保持标注一致。
- 优先输出矢量 PDF/SVG 和 PNG；保留原始文件不覆盖。

## 14. 验证、测试与性能评价

### 14.1 实验真值建立

历史 AI 盲判只能作为对照。可靠真值需要人工审阅及实验支持，优先包括：

| 验证 | 目的 | 关键控制 |
|---|---|---|
| 不含 Fc 的空白 CV | 确定背景反应和候选是否与 Fc 添加相关 | 相同配方、电极、扫速、窗口、循环与参比 |
| Fc 浓度梯度 | 验证候选峰随 Fc 浓度变化 | 控制配方变化及电极界面状态 |
| 多扫速 CV | 检验扩散控制 `Ip ∝ sqrt(v)`、动力学与极化 | 同配方、温度及可比电极状态 |
| 多圈/重复实验 | 评估重复性、峰漂移和界面演化 | 独立重复与批次记录 |
| EIS 测定 Ru | 检查峰间距的欧姆贡献 | 区分测量频段、电路模型及既有补偿 |
| 人工复核 | 保存明确标签及歧义 | 至少记录标注者、证据与分歧 |

若两种可逆过程在给定实验条件下不可区分，则真值可以为 `ambiguous`，不应迫使标注者选定一对。峰不存在、未检测到和无法归属应分别记录。

### 14.2 单元测试与合成数据

| 测试 | 期望 |
|---|---|
| 单圈正扫起始、反扫起始 | 分支识别正确，不丢失采样顺序 |
| 多圈、保持段与转折点抖动 | 不跨循环配对，不把保持段当作新扫描 |
| 理想单电子可逆峰 | 正确配对并计算峰位、中点及间距 |
| 整体电位平移 | 在搜索窗口允许时归属不变，输出同步平移 |
| 电流单位 A/μA 转换 | 单位一致，候选峰位置与评分保持等价 |
| 强线性/曲线背景 | 不将持续上升末端强行视为峰；必要时拒识 |
| 双氧化峰与单还原峰 | 保存竞争候选，不机械选择最高峰 |
| 无氧化/还原峰 | 输出单峰或拒识，正式中点为 null |
| 单调曲线 | 允许无候选；不产生虚构极值 |
| 已知 Ru 与模拟欧姆降 | 校正逻辑与符号正确，不重复补偿 |
| 非单调配方趋势 | 不强制单调选择 |
| 配方缺失、中间 NULL | 路径不会生成不存在的峰 |
| 候选得分平局 | 固定 tie-break，结果可复现 |
| DP 对比穷举 | 小规模随机状态图得到相同最优值与路径（平局规则一致） |
| 缺失评分特征 | 证据覆盖率下降，不因删除不利特征提高有效分值 |
| 异常输入与空批次 | 明确报错或空输出，不崩溃、不伪造值 |

合成数据可包含理想扩散 CV 数值模拟、多个反应叠加、背景漂移、白噪声/相关噪声、采样粗化和参比偏移。单纯高斯峰适合信号处理单元测试，但不等同于真实扩散控制 CV。

### 14.3 回归测试与独立测试集

- 将本次 PDF 及历史候选表作为回归 fixture，检查程序是否能生成关键候选；不要求新方法机械复现错误或低置信度的历史归属。
- 真值集划分应按化学系列、批次或实验日期分组，避免同一配方的重复 CV 同时进入训练/调参与测试集。
- 使用留一化学系列验证或独立新溶剂体系评估外推能力。
- 对候选检测、峰对归属、拒识和标定输出分别进行评价。

### 14.4 性能指标

| 指标 | 定义/说明 |
|---|---|
| Candidate recall | 真实峰在候选集合中的比例，采用预先声明的电位容差 |
| Pair assignment accuracy | 已有可靠真值的完整峰对归属正确率，两侧均需匹配 |
| Acceptance coverage | 自动接受样品数 / 全部可评估样品数 |
| Accepted precision | 自动接受中正确的峰对比例 |
| False acceptance rate | 不存在可靠峰对或归属错误却自动接受的比例，须明确分母 |
| Rejection recall | 应拒识的样品被正确拒识的比例 |
| Epa/Epc/Ehalf MAE | 与独立真值的平均绝对电位误差（mV） |
| Risk–coverage curve | 随接受阈值变化的错误率与覆盖率关系 |
| Calibration metrics | 仅在输出概率并完成校准时使用 Brier score/ECE 等 |
| Runtime / memory | 每样品、每批次计算耗时及资源占用 |

单峰识别可单独计算精度与召回率。峰位容差应依据仪器采样步长、实验重复性和标注不确定度预先确定，而非直接采用历史 PDF 的 3 mV 标注匹配容差。

### 14.5 消融与敏感性分析

至少比较：局部最高峰基线、仅峰间距模型、完整局部模型、加入跨配方模型、背景与肩峰扩展模型。分别扫描平滑窗口、噪声阈值、基线参数、峰间距中心与容忍度、连续性权重、拒识成本，并分析配方异常是否被过度平滑。应报告误识与拒识样例，而不仅报告平均值。

## 15. 实施路线与验收标准

| 阶段 | 实施内容 | 验收条件 |
|---|---|---|
| P0：最小可运行模块 | 原始数据读取、扫描分割、局部峰、峰对、历史图回归、QC | 单元测试通过；输出所有候选；支持单峰与拒识 |
| P1：局部物理评分 | 噪声、基线、峰电流比、显著性、峰形、可选 iR | 特征与单位可追踪；缺失特征处理正确；人工可复核 |
| P2：全局追踪 | 组成关系、DP、局部/全局比较、空状态、区分度 | 小规模穷举验证通过；不强制单调；异常和缺失保留 |
| P3：复杂信号处理 | 肩峰、多峰分离、物理模板、敏感性分析 | 合成与实验案例中区分观测峰与拟合峰，不产生无依据的接受 |
| P4：实验验证 | 空白、浓度、扫速、重复性、独立数据集及阈值优化 | 报告候选召回、误识率、接受覆盖率、峰位误差和拒识性能 |
| P5：自动化平台集成 | CLI/API、批处理、图表、复测建议、版本与日志 | 同一输入和配置可复现；失败隔离；仅合格结果进入标定计算 |

### 15.1 交给开发 Agent 的执行要求

1. 优先实现 P0–P2，确保项目可以独立安装、运行与测试；复杂肩峰模块可先返回未实现标记，不以虚假实现替代。
2. 先定义数据模型、单位、配置验证和公开接口，再实现算法；不要把历史候选电位硬编码进生产寻峰函数。
3. 在 README 提供命令行示例、输入格式、输出字段、默认参数和限制；区分可运行功能和计划功能。
4. 每个样品保存原始输入索引、特征分值、缺失原因、配对理由和 QC。所有权重和阈值由配置读取。
5. 提供 `pytest` 单元与集成测试，尤其验证扫描方向、缺失值、拒识状态、动态规划回溯和量纲一致性。
6. 不因复现历史 AI 结果而调参至过拟合；将独立实验验证置于最终验收之前。
7. 禁止将启发式置信分数解释为统计概率，禁止将未经实验确证的峰身份描述为已经证实。

### 15.2 核心结论

本算法的价值不在于找到所有局部峰，而在于将 Fc 峰识别建模为**具有电化学物理约束、跨配方软连续性、竞争候选和显式拒识状态的全局峰归属问题**。其输出应包含峰位、证据与不确定性，并允许复测推翻原归属。只有经过独立实验真值验证，才能进一步用于可靠的电位标定及高通量电解液筛选。

---

**文件说明：** 本文整理自本轮对话，未额外检索外部文献，未重新执行历史识别脚本，也未在本次文档编制中实现或运行所提出的完整算法。新增的全局状态定义、缺失证据处理、阈值、输入输出协议及测试规范是工程设计建议；需要在实际原始 CV 数据和实验对照上验证。
