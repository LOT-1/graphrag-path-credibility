"""Rebuttal analysis: address reviewers M1/M2/M3 with REAL recomputation.

M1: split by whether gold answer is in candidate space; recompute entropy-drop
    vs EM correlation within each group (control for the 68.25% coverage confound).
M2: significance test + effect size + CI for the high/low entropy-drop EM gap.
M3: point-biserial correlation (EM is binary) and rank-based AUC-style check.

All numbers are recomputed from the SAME 400 records and the SAME seed=42
sample; coverage is rebuilt with the EXACT predicate used in run_experiment.py.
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
bm = json.load(open(os.path.join(ROOT, "results", "experiment_bm25.json"), encoding="utf-8"))
recs = bm["records"]

# ---- rebuild per-question coverage with the exact predicate from run_experiment.py ----
qs = load_bridge_questions(n=400, seed=42)
q_by_id = {q["id"]: q for q in qs}


def covered(q):
    _, answer_space = build_nodes_and_entities(q)
    return int(any(w in " ".join(answer_space).lower()
                   for w in q["answer"].lower().split()))


cov = {}
for q in qs:
    cov[q["id"]] = covered(q)

# ---- assemble (qid, drop, em, covered) using baseline path ----
rows = []
for r in recs:
    qid = r["qid"]
    if qid not in cov:
        continue
    if not r["hops"]:
        continue
    h_full = r["baseline"]["h"]
    h0 = r["hops"][0]["h_before"]
    drop = h0 - h_full
    em = r["baseline"]["em"]
    rows.append({"qid": qid, "drop": drop, "em": em, "cov": cov[qid],
                 "answer": r["answer"], "pred": r["baseline"]["pred"]})

n = len(rows)
print("=" * 70)
print(f"N aligned = {n}  (records={len(recs)})")
print(f"coverage rebuilt = {np.mean([x['cov'] for x in rows]):.4f}  "
      f"(documented 0.6825)")

em_all = np.array([x["em"] for x in rows])
drop_all = np.array([x["drop"] for x in rows])
cov_all = np.array([x["cov"] for x in rows])


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0 or len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---- M1: coverage-stratified correlation ----
print("\n[M1] coverage-stratified corr(drop, EM)")
r_all = corr(drop_all, em_all)
in_mask = cov_all == 1
out_mask = cov_all == 0
r_in = corr(drop_all[in_mask], em_all[in_mask])
r_out = corr(drop_all[out_mask], em_all[out_mask])
print(f"  overall      n={n:4d} r={r_all:+.4f}")
print(f"  covered=1    n={in_mask.sum():4d} r={r_in:+.4f}  EM={em_all[in_mask].mean():.4f}")
print(f"  covered=0    n={out_mask.sum():4d} r={r_out:+.4f}  EM={em_all[out_mask].mean():.4f}")

# point-biserial (identical to Pearson with binary em) + p-value
r_pb, p_pb = stats.pointbiserialr(drop_all, em_all)
print(f"  point-biserial overall r={r_pb:+.4f} p={p_pb:.4f}")
if in_mask.sum() > 3:
    r_pb_in, p_pb_in = stats.pointbiserialr(drop_all[in_mask], em_all[in_mask])
    print(f"  point-biserial covered=1 r={r_pb_in:+.4f} p={p_pb_in:.4f}")
if out_mask.sum() > 3:
    # if all EM==0 in out group, correlation undefined -> report degenerate
    if em_all[out_mask].std() > 0:
        r_pb_out, p_pb_out = stats.pointbiserialr(drop_all[out_mask], em_all[out_mask])
        print(f"  point-biserial covered=0 r={r_pb_out:+.4f} p={p_pb_out:.4f}")
    else:
        print(f"  point-biserial covered=0 UNDEFINED (all EM identical = "
              f"{em_all[out_mask].mean():.4f})")

# ---- M2: high/low drop group gap + significance + CI ----
print("\n[M2] high vs low entropy-drop group EM gap")
med = float(np.median(drop_all))
hi = drop_all > med
lo = ~hi
em_hi, em_lo = em_all[hi], em_all[lo]
n_hi, n_lo = len(em_hi), len(em_lo)
s_hi, s_lo = int(em_hi.sum()), int(em_lo.sum())
# two-proportion z-test
p_pool = (s_hi + s_lo) / (n_hi + n_lo)
se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_hi + 1 / n_lo))
z = (em_hi.mean() - em_lo.mean()) / se_pool if se_pool > 0 else float("nan")
p_z = 2 * (1 - stats.norm.cdf(abs(z)))
# fisher exact
table = [[s_hi, n_hi - s_hi], [s_lo, n_lo - s_lo]]
odds, p_fisher = stats.fisher_exact(table)
# 95% CI for difference of proportions (unpooled)
se_un = math.sqrt(em_hi.mean() * (1 - em_hi.mean()) / n_hi
                  + em_lo.mean() * (1 - em_lo.mean()) / n_lo)
diff = em_hi.mean() - em_lo.mean()
ci = (diff - 1.96 * se_un, diff + 1.96 * se_un)
print(f"  median_drop={med:.4f}")
print(f"  high n={n_hi} EM={em_hi.mean():.4f} correct={s_hi}   "
      f"low n={n_lo} EM={em_lo.mean():.4f} correct={s_lo}")
print(f"  diff(high-low)={diff:+.4f}  95% CI=[{ci[0]:+.4f}, {ci[1]:+.4f}]")
print(f"  two-proportion z={z:+.3f} p={p_z:.4f}  Fisher p={p_fisher:.4f} odds={odds:.3f}")
print(f"  baseline overall EM={em_all.mean():.4f} (error rate={1-em_all.mean():.4f})")
print(f"  high-drop error rate={1-em_hi.mean():.4f}  low-drop error rate={1-em_lo.mean():.4f}")

# ---- M3: rank-based check (Mann-Whitney: do correct answers have higher drop?) ----
print("\n[M3] rank-based check")
try:
    u, p_mw = stats.mannwhitneyu(drop_all[em_all == 1], drop_all[em_all == 0],
                                 alternative="two-sided")
    auc = u / (len(drop_all[em_all == 1]) * len(drop_all[em_all == 0]))
    print(f"  Mann-Whitney U={u:.1f} p={p_mw:.4f}  AUC(drop->correct)={auc:.4f}")
except ValueError as e:
    print(f"  Mann-Whitney undefined: {e}")
    auc = float("nan")

# ---- C3 reported CIs: Fisher-z CI for r, stratified-bootstrap CI for AUC ----
# These are the two intervals quoted in the report ([−0.105,0.092] and [0.297,0.572]).
z_f = np.arctanh(r_all)
se_z = 1 / math.sqrt(n - 3)
ci_r = (math.tanh(z_f - 1.96 * se_z), math.tanh(z_f + 1.96 * se_z))
try:
    pos_v = drop_all[em_all == 1]
    neg_v = drop_all[em_all == 0]
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(5000):
        pb = rng.choice(pos_v, len(pos_v), replace=True)
        nb = rng.choice(neg_v, len(neg_v), replace=True)
        boot.append(stats.mannwhitneyu(pb, nb, alternative="two-sided").statistic
                    / (len(pb) * len(nb)))
    ci_auc = tuple(np.percentile(boot, [2.5, 97.5]))
except ValueError:
    ci_auc = (float("nan"), float("nan"))
print(f"  r 95%CI(Fisher z)=[{ci_r[0]:+.4f},{ci_r[1]:+.4f}]  "
      f"AUC 95%CI(bootstrap)=[{ci_auc[0]:.3f},{ci_auc[1]:.3f}]")

print("\n" + "=" * 70)
# dump machine-readable summary for downstream report editing
out = {
    "n": n,
    "coverage_rebuilt": float(np.mean(cov_all)),
    "r_overall": r_all,
    "r_covered_in": r_in,
    "r_covered_out": r_out,
    "n_covered_in": int(in_mask.sum()),
    "n_covered_out": int(out_mask.sum()),
    "em_covered_in": float(em_all[in_mask].mean()),
    "em_covered_out": float(em_all[out_mask].mean()),
    "pointbiserial_r": float(r_pb),
    "pointbiserial_p": float(p_pb),
    "median_drop": med,
    "n_hi": n_hi, "n_lo": n_lo,
    "em_hi": float(em_hi.mean()), "em_lo": float(em_lo.mean()),
    "diff": float(diff), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
    "z": float(z), "p_z": float(p_z), "p_fisher": float(p_fisher),
    "odds": float(odds),
    "em_overall": float(em_all.mean()),
    "err_hi": float(1 - em_hi.mean()), "err_lo": float(1 - em_lo.mean()),
    "auc": float(auc),
    "r_ci_low": float(ci_r[0]), "r_ci_high": float(ci_r[1]),
    "auc_ci_low": float(ci_auc[0]), "auc_ci_high": float(ci_auc[1]),
}
json.dump(out, open(os.path.join(ROOT, "results", "rebuttal_analysis.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved -> results/rebuttal_analysis.json")
