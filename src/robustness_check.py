# -*- coding: utf-8 -*-
"""审稿答复配套：点二列相关在区间极端不平衡下的稳健性复核与功效分析。

输入: results/experiment_bm25.json, results/experiment_tfidf.json
输出: results/robustness_check.json

统计口径:
- r 的点估计用 Pearson（EM 二值 => 等价于点二列相关）。
- Fisher z 区间: z=atanh(r), SE=1/sqrt(n-3), 95% CI = tanh(z +/- 1.96*SE)。
- 分层 bootstrap: 按 EM 取值分层、每层内有放回重采样、保持各层样本数不变，
  固定种子 default_rng(42)，20000 次，取 percentile 2.5/97.5。
- 功效: 双尾 alpha=0.05 的 Fisher z 正态近似。
  MDE(80% power): r = tanh((z_0.975 + z_0.80)/sqrt(n-3))。
  power(r) = Phi(|atanh(r)|*sqrt(n-3) - z_0.975) + Phi(-|atanh(r)|*sqrt(n-3) - z_0.975)。
"""
import json
import math
import os

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

N_BOOT = 20000
SEED = 42


def get_arrays(name):
    with open(os.path.join(RES, "experiment_%s.json" % name), encoding="utf-8") as f:
        recs = json.load(f)["records"]
    recs = [r for r in recs if r.get("hops")]
    drops = np.array([r["hops"][0]["h_before"] - r["baseline"]["h"] for r in recs])
    ems = np.array([r["baseline"]["em"] for r in recs], dtype=int)
    return drops, ems


def fisher_ci(r, n):
    z = np.arctanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return float(math.tanh(z - 1.96 * se)), float(math.tanh(z + 1.96 * se))


def stratified_bootstrap_ci(drops, ems, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = np.where(ems == 1)[0]
    neg = np.where(ems == 0)[0]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        boots.append(np.corrcoef(drops[idx], ems[idx])[0, 1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def power_analysis(n, alpha=0.05):
    zcrit = norm.ppf(1 - alpha / 2)
    z80 = norm.ppf(0.80)
    mde = float(math.tanh((zcrit + z80) / math.sqrt(n - 3)))
    powers = {}
    for r in (0.1, 0.2, 0.3):
        zr = abs(np.arctanh(r)) * math.sqrt(n - 3)
        powers[str(r)] = float(norm.cdf(zr - zcrit) + norm.cdf(-zr - zcrit))
    return mde, powers


def main():
    out = {"n_boot": N_BOOT, "seed": SEED, "alpha": 0.05}
    for name in ("bm25", "tfidf"):
        drops, ems = get_arrays(name)
        n = len(ems)
        r = float(np.corrcoef(drops, ems)[0, 1])
        fz_lo, fz_hi = fisher_ci(r, n)
        bs_lo, bs_hi = stratified_bootstrap_ci(drops, ems)
        mde, powers = power_analysis(n)
        out[name] = {
            "n": n,
            "n_correct": int(ems.sum()),
            "r": r,
            "fisher_ci": [fz_lo, fz_hi],
            "bootstrap_ci": [bs_lo, bs_hi],
            "mde_80power": mde,
            "power_r0.1": powers["0.1"],
            "power_r0.2": powers["0.2"],
            "power_r0.3": powers["0.3"],
        }
        print("[%s] n=%d n_correct=%d r=%.4f" % (name, n, ems.sum(), r))
        print("  Fisher z  CI=[%.4f, %.4f]" % (fz_lo, fz_hi))
        print("  Bootstrap CI=[%.4f, %.4f] (stratified, B=%d, seed=%d)" % (bs_lo, bs_hi, N_BOOT, SEED))
        print("  MDE(80%%)=%.4f  power(0.1)=%.3f  power(0.2)=%.3f  power(0.3)=%.3f"
              % (mde, powers["0.1"], powers["0.2"], powers["0.3"]))

    path = os.path.join(RES, "robustness_check.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
