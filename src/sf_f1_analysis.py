# -*- coding: utf-8 -*-
"""双分离实证：路径总熵降同时与「答案精确匹配(EM)」和「支撑事实 F1(SF-F1)」的相关性对照。

目的：检验熵降是否只携带证据质量信息而不携带答案正确性信息。
输入: results/experiment_bm25.json, results/experiment_tfidf.json
输出: results/sf_f1_analysis.json

统计口径:
- 熵降 drop = hops[0].h_before - baseline.h（首跳前到路径末的条件熵降）。
- EM 取 baseline.em（二值），SF-F1 取 baseline.sf_f1（连续）。
- Pearson 相关及 p 值、Fisher z 95% CI: z=atanh(r), SE=1/sqrt(n-3)。
- Spearman 秩相关作为非参数复核。
- 稳健性：剔除熵降最低与最高各 5% 的样本后重算 Pearson。
- 双检索器(bm25/tfidf)分别计算，方向一致方视为稳健。
"""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def fisher_ci(r, n):
    if n <= 3 or abs(r) >= 1:
        return (None, None)
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se))


def analyze(fname):
    data = json.load(open(os.path.join(RES, fname), encoding="utf-8"))
    recs = [r for r in data["records"] if r["hops"]]
    drop = np.array([r["hops"][0]["h_before"] - r["baseline"]["h"] for r in recs])
    em = np.array([r["baseline"]["em"] for r in recs], dtype=float)
    sf = np.array([r["baseline"]["sf_f1"] for r in recs], dtype=float)
    n = len(recs)

    out = {"n": n}
    # 熵降 vs EM（对照，报告已有）
    r_em, p_em = stats.pearsonr(drop, em)
    out["drop_em"] = {"pearson_r": r_em, "p": p_em}
    # 熵降 vs SF-F1（新增）
    r_sf, p_sf = stats.pearsonr(drop, sf)
    lo, hi = fisher_ci(r_sf, n)
    rs, ps = stats.spearmanr(drop, sf)
    out["drop_sf1"] = {
        "pearson_r": r_sf, "p": p_sf, "ci_low": lo, "ci_high": hi,
        "spearman_r": rs, "spearman_p": ps,
    }
    # 稳健性：剔除两端各 5%
    q05, q95 = np.percentile(drop, [5, 95])
    mask = (drop >= q05) & (drop <= q95)
    rt, pt = stats.pearsonr(drop[mask], sf[mask])
    out["trimmed_5pct"] = {"n": int(mask.sum()), "pearson_r": rt, "p": pt}
    # 重排前后 SF-F1 变化（对照，报告已有方向）
    sf_imp = np.array([r["improved"]["sf_f1"] for r in recs], dtype=float)
    out["sf1_reorder"] = {
        "baseline_mean": sf.mean(), "improved_mean": sf_imp.mean(),
        "delta_mean": (sf_imp - sf).mean(),
    }
    return out


if __name__ == "__main__":
    result = {
        "bm25": analyze("experiment_bm25.json"),
        "tfidf": analyze("experiment_tfidf.json"),
    }
    path = os.path.join(RES, "sf_f1_analysis.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for k, v in result.items():
        d = v["drop_sf1"]
        t = v["trimmed_5pct"]
        print("%s: n=%d  drop-SF1 r=%.4f p=%.4f CI=[%.3f,%.3f] "
              "spearman=%.4f p=%.4f  trimmed r=%.4f p=%.4f"
              % (k, v["n"], d["pearson_r"], d["p"], d["ci_low"], d["ci_high"],
                 d["spearman_r"], d["spearman_p"], t["pearson_r"], t["p"]))
    print("written:", path)
