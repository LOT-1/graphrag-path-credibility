"""Rebuttal analysis (TF-IDF retriever): recompute C4 cross-retriever numbers.

Mirrors rebuttal_analysis.py + verify_math_framework.py EXACTLY, but reads
results/experiment_tfidf.json. Coverage is rebuilt with the SAME predicate
(answer space depends only on the question entities, not the retriever), so it
should again be 0.6825. Every statistic printed here is REAL recomputation.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from common import load_bridge_questions, build_nodes_and_entities

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
tf = json.load(open(os.path.join(ROOT, "results", "experiment_tfidf.json"), encoding="utf-8"))
recs = tf["records"]

qs = load_bridge_questions(n=400, seed=42)


def covered(q):
    _, answer_space = build_nodes_and_entities(q)
    return int(any(w in " ".join(answer_space).lower()
                   for w in q["answer"].lower().split()))


cov = {q["id"]: covered(q) for q in qs}

rows = []
for r in recs:
    qid = r["qid"]
    if qid not in cov or not r["hops"]:
        continue
    h_full = r["baseline"]["h"]
    h0 = r["hops"][0]["h_before"]
    rows.append({"qid": qid, "drop": h0 - h_full, "em": r["baseline"]["em"],
                 "cov": cov[qid]})

em_all = np.array([x["em"] for x in rows])
drop_all = np.array([x["drop"] for x in rows])
cov_all = np.array([x["cov"] for x in rows])
in_mask = cov_all == 1
out_mask = cov_all == 0


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0 or len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


print("=" * 72)
print(f"N aligned={len(rows)}  coverage_rebuilt={np.mean(cov_all):.4f} (doc 0.6825)")

# ---- C1: telescoping identity (all edges) ----
devs = []
for r in recs:
    hops = r["hops"]
    if not hops:
        continue
    s = sum(h["ig"] for h in hops)
    tel = hops[0]["h_before"] - hops[-1]["h_after"]
    devs.append(abs(s - tel))
print(f"[C1] telescope n={len(devs)} max_dev={max(devs):.2e}")

# ---- C2: IG vs leave-one-out necessity (all edges) ----
igs, necs = [], []
for r in recs:
    for h, a in zip(r["hops"], r["ablation"]):
        igs.append(h["ig"])
        necs.append(a["delta_h"])
igs, necs = np.array(igs), np.array(necs)
c2_corr = np.corrcoef(igs, necs)[0, 1]
c2_mad = np.mean(np.abs(igs - necs))
c2_eq = np.mean(np.abs(igs - necs) < 1e-6)
c2_dis = np.mean(np.sign(igs) != np.sign(necs))
print(f"[C2] IG-vs-necessity n={len(igs)} corr={c2_corr:.4f} "
      f"mean|diff|={c2_mad:.4f} eq(1e-6)={c2_eq:.3f} sign_disagree={c2_dis:.3f}")

# ---- C3: entropy drop vs EM (point-biserial + CI + high/low gap + AUC) ----
r_all = corr(drop_all, em_all)
r_pb, p_pb = stats.pointbiserialr(drop_all, em_all)
# Fisher z CI for correlation
n = len(rows)
z_f = np.arctanh(r_all)
se_z = 1 / math.sqrt(n - 3)
ci_r = (math.tanh(z_f - 1.96 * se_z), math.tanh(z_f + 1.96 * se_z))
# high/low split
med = float(np.median(drop_all))
hi = drop_all > med
em_hi, em_lo = em_all[hi], em_all[~hi]
n_hi, n_lo = len(em_hi), len(em_lo)
s_hi, s_lo = int(em_hi.sum()), int(em_lo.sum())
table = [[s_hi, n_hi - s_hi], [s_lo, n_lo - s_lo]]
odds, p_fisher = stats.fisher_exact(table)
se_un = math.sqrt(em_hi.mean() * (1 - em_hi.mean()) / n_hi
                  + em_lo.mean() * (1 - em_lo.mean()) / n_lo)
diff = em_hi.mean() - em_lo.mean()
ci_diff = (diff - 1.96 * se_un, diff + 1.96 * se_un)
# Mann-Whitney AUC
u, p_mw = stats.mannwhitneyu(drop_all[em_all == 1], drop_all[em_all == 0],
                             alternative="two-sided")
auc = u / (len(drop_all[em_all == 1]) * len(drop_all[em_all == 0]))
# stratified bootstrap CI for AUC (same as BM25 rebuttal: 5000)
rng = np.random.default_rng(42)
pos = drop_all[em_all == 1]
neg = drop_all[em_all == 0]
boot = []
for _ in range(5000):
    pb = rng.choice(pos, len(pos), replace=True)
    nb = rng.choice(neg, len(neg), replace=True)
    ub = stats.mannwhitneyu(pb, nb, alternative="two-sided").statistic
    boot.append(ub / (len(pb) * len(nb)))
ci_auc = np.percentile(boot, [2.5, 97.5])
print(f"[C3] n={n} r={r_all:+.4f} 95%CI=[{ci_r[0]:+.4f},{ci_r[1]:+.4f}] "
      f"pointbiserial r={r_pb:+.4f} p={p_pb:.4f}")
print(f"     high EM={em_hi.mean():.4f} low EM={em_lo.mean():.4f} diff={diff:+.4f} "
      f"95%CI=[{ci_diff[0]:+.4f},{ci_diff[1]:+.4f}] Fisher p={p_fisher:.4f}")
print(f"     AUC={auc:.4f} 95%CI=[{ci_auc[0]:.3f},{ci_auc[1]:.3f}] MannWhitney p={p_mw:.4f}")

# ---- C3b: coverage stratified ----
r_in = corr(drop_all[in_mask], em_all[in_mask])
r_pb_in, p_pb_in = stats.pointbiserialr(drop_all[in_mask], em_all[in_mask])
print(f"[C3b] covered=1 n={in_mask.sum()} r={r_in:+.4f} pointbiserial r={r_pb_in:+.4f} "
      f"p={p_pb_in:.4f} EM={em_all[in_mask].mean():.4f}")
print(f"      covered=0 n={out_mask.sum()} EM={em_all[out_mask].mean():.4f} "
      f"(all identical -> corr undefined)")

out = {
    "n": n, "coverage_rebuilt": float(np.mean(cov_all)),
    "c1_max_dev": float(max(devs)),
    "c2_n": int(len(igs)), "c2_corr": float(c2_corr),
    "c2_mean_abs_diff": float(c2_mad), "c2_frac_equal": float(c2_eq),
    "c2_sign_disagree": float(c2_dis),
    "r_overall": float(r_all), "ci_r_low": float(ci_r[0]), "ci_r_high": float(ci_r[1]),
    "pointbiserial_r": float(r_pb), "pointbiserial_p": float(p_pb),
    "em_hi": float(em_hi.mean()), "em_lo": float(em_lo.mean()),
    "diff": float(diff), "ci_low": float(ci_diff[0]), "ci_high": float(ci_diff[1]),
    "p_fisher": float(p_fisher),
    "auc": float(auc), "auc_ci_low": float(ci_auc[0]), "auc_ci_high": float(ci_auc[1]),
    "p_mannwhitney": float(p_mw),
    "n_covered_in": int(in_mask.sum()), "n_covered_out": int(out_mask.sum()),
    "r_covered_in": float(r_in), "p_covered_in": float(p_pb_in),
}
json.dump(out, open(os.path.join(ROOT, "results", "rebuttal_analysis_tfidf.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved -> results/rebuttal_analysis_tfidf.json")
print("=" * 72)
