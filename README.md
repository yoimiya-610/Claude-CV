# Claude-CV — Fc/Fc⁺ 循环伏安峰识别

按 `Fc_Peak_Identification_Algorithm_Specification.md` 实现的 PG-RPT
（Physics-constrained Global Redox Peak Tracking）软件包：原始 CV 读取与扫描分割、
背景与噪声估计、候选峰检测、物理约束评分、跨配方动态规划追踪、置信度与拒识，
以及 CSV/JSON/图/报告输出。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `Fc_Peak_Identification_Algorithm_Specification.md` | 算法设计与开发规范（本仓库的规格来源） |
| `fc_peak_tracking/` | 可安装的 Python 包（`src/` 布局）、默认配置、清单、测试、工具脚本 |
| `fc_peak_tracking/PARAMETER_STATUS.md` | 全部参数及其来源标签与验证状态 |
| `fc_peak_tracking/README.md` | 安装、输入格式、输出协议、算法概要、已知限制 |

## 快速开始

```bash
pip install -e "fc_peak_tracking[dev]"

cd fc_peak_tracking
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -t .   # 110 项
PYTHONPATH=src python3 -m fc_peak_tracking demo -o ../demo_output           # 合成数据全流程

# 真实 CHI760E 数据（原始数据不在仓库内，需自行放置到 data 根目录）
python3 tools/build_manifest.py --root ../20250827 --out manifests/20250827_all.yaml
PYTHONPATH=src python3 -m fc_peak_tracking run -m manifests/20250827_all.yaml -o ../real_data_output
```

## 重要提示

原始实验数据目录 `20250827/`、各输出目录与生成的图片均被 `.gitignore` 排除，
不会被提交。清单文件中的 `root:` 指向该数据目录，克隆后需自行放置原始数据。

**所有算法参数都是初始启发式参数，未经独立实验真值校准**（`parameter_status.validated` 为空）。
输出中的 `accepted` 只表示“在当前配置下与单电子可逆峰对自洽”，不是化学归属证明；
在完成空白、Fc 浓度序列、扫速序列、EIS 与参比电极记录等实验前，
不得把输出电位当作绝对标定值。
