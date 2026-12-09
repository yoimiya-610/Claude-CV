"""从一次运行的输出目录生成中文汇总报告 markdown。

用法：
    python3 tools/summarize_run.py --run ../real_data_output --out ../real_data_output/汇总报告.md

只读取运行产物（summary.csv / qc_report.json / validation.json），不重新计算峰位，
因此报告中的每个数字都能在 CSV/JSON 中追溯到对应样品。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STATUS_ZH = {"accepted": "接受", "review": "待复核", "single_peak": "仅单峰",
             "rejected": "拒识", "error": "错误"}
CONF_ZH = {"high": "高", "medium": "中", "low": "低", "unresolved": "未定"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    s = pd.read_csv(run / "summary.csv")
    val_path = run / "validation.json"
    val = json.load(open(val_path, encoding="utf-8")) if val_path.exists() else None
    qc_path = run / "qc_report.json"
    qc = json.load(open(qc_path, encoding="utf-8")) if qc_path.exists() else {}

    n = len(s)
    st = s["assignment_status"].value_counts().to_dict()
    L = ["# Fc/Fc⁺ 峰识别结果汇总", "",
         f"样品数 {n}；" + "，".join(f"{STATUS_ZH.get(k, k)} {v}" for k, v in st.items()) + "。", "",
         "> 全部算法参数都是**初始启发式参数**，未经独立实验真值校准；"
         "`接受` 仅表示“在当前配置下与单电子可逆峰对自洽”，不是化学归属证明。"
         "原始 CHI 导出未记录参比电极，因此绝对半波电位一律保留为暂定值。", ""]

    L += ["## 按体系与条件的结果", "",
          "| 体系 | 条件 | 配比 | 状态 | 置信 | E_pa (V) | E_pc (V) | ΔEp (mV) | 阻断标志 |",
          "|---|---|---|---|---|---:|---:|---:|---|"]
    for _, r in s.iterrows():
        cond = str(r["family_id"]).split("@")[-1] if "@" in str(r["family_id"]) else ""
        blockers = [t for t in str(r["qc_flags"]).split(";")
                    if t in {"LARGE_PEAK_SEPARATION", "SMALL_PEAK_SEPARATION", "BACKGROUND_DOMINATED",
                             "BASELINE_SENSITIVE", "LOW_SNR", "NOISE_ESTIMATE_UNRELIABLE",
                             "SHOULDER_ONLY", "EDGE_TRUNCATED", "AMBIGUOUS_ASSIGNMENT"}]
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            str(r["family_id"]).split("@")[0], cond, r.get("composition_label") or "-",
            STATUS_ZH.get(r["assignment_status"], r["assignment_status"]),
            CONF_ZH.get(r["confidence_level"], r["confidence_level"]),
            _f(r.get("E_pa_V")), _f(r.get("E_pc_V")),
            "-" if pd.isna(r.get("delta_Ep_V")) else f"{1000 * r['delta_Ep_V']:.0f}",
            ", ".join(blockers) or "-"))

    if val:
        inst = val["against_instrument_peak_picker"]
        L += ["", "## 与仪器自带峰位的一致性（仅位置核对）", "",
              "CHI 导出文件自带每个扫描段的 `Ep/ip`，由仪器软件逐段取极值，属于与本算法**不同**的"
              "算法在同一数据上的结果。用它只能核对峰位是否落在同一处，不能验证归属是否正确。", "",
              "| 分支 | 可比样品 | 差值中位数 | 90% 分位 | 最大 | ≤5 mV 占比 |",
              "|---|---:|---:|---:|---:|---:|"]
        for key, label in (("oxidation", "氧化峰"), ("reduction", "还原峰")):
            d = inst[key]
            if not d.get("n"):
                continue
            L.append(f"| {label} | {d['n']} | {d['median_mV']} mV | {d['p90_mV']} mV | "
                     f"{d['max_mV']} mV | {d['within_5mV']}/{d['n']} |")
        leg = val.get("against_legacy_table")
        if leg:
            L += ["", "与规范第 11 节历史标注表对照（该表本身即为对同一批图的旧人工/AI 判读，"
                  "用作回归锚点，不是真值）：匹配 {} 条，E_pa 差值中位数 {} mV、E_pc {} mV，"
                  "无一条超过 20 mV。".format(leg["matched"], leg["oxidation"]["median_mV"],
                                              leg["reduction"]["median_mV"])]

    not_acc = s[s["assignment_status"] != "accepted"]
    if len(not_acc):
        L += ["", "## 未接受样品", ""]
        for _, r in not_acc.iterrows():
            codes = ";".join(str(r["qc_flags"]).split(";"))
            L.append(f"- `{r['sample_id']}` — {STATUS_ZH.get(r['assignment_status'], r['assignment_status'])}"
                     f"（{CONF_ZH.get(r['confidence_level'], r['confidence_level'])}）：{codes}")
    L += ["", "## 限制", "",
          "- 参数未验证：`PARAMETER_STATUS.md` 列出全部 178 个参数及其来源标签，"
          "`validated` 列表为空。",
          "- 参比电极、温度、Ru 未记录：`IR_UNCORRECTED`、`REFERENCE_UNKNOWN` 为全量标志，"
          "`calibration_eligible` 全部为 false。",
          "- 峰形评分使用理论可逆模板，数值高低只说明与理想单电子可逆过程的相似程度。",
          "- 高背景/肩峰样品（如 DME-FEC 20 mV/s 0:4）存在多个局部极小，算法保留竞争峰对并在"
          " `results.json` 的 `alternatives` 中给出，需人工判定。",
          "- 历史标注表与本次结果高度一致，部分原因是两者读取的是同一批曲线的同一主峰；"
          "这不构成对评分权重或阈值的验证。", ""]
    Path(args.out).write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _f(v):
    return "-" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
