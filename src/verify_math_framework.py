"""Verify the mathematical framework claims against REAL experiment data.

Three checks:
  C1 telescope: sum_t IG_t == H(A|Q,empty) - H(A|Q,P_full)   (arithmetic identity)
  C2 IG vs leave-one-out necessity: are they equal? mismatch => redundancy signal
  C3 entropy drop vs answer correctness: does a large drop imply a correct answer?
     (empirical counterpart of formalRAG erasure/substitution distinction)
"""
import json
import numpy as np

from reader import reader_distribution
from info_theory import entropy

BM = json.load(open("results/experiment_bm25.json", encoding="utf-8"))
recs = BM["records"]


def check_c1():
    """telescoping identity on a sample of paths"""
    devs = []
    for r in recs[:60]:
        q = r["question"]
        nodes = r.get("_nodes")
        # nodes are not stored in records; recompute hops from stored h_before/h_after
        hops = r["hops"]
        if not hops:
            continue
        # telescope across hops: sum ig vs first h_before - last h_after
        s = sum(h["ig"] for h in hops)
        tel = hops[0]["h_before"] - hops[-1]["h_after"]
        devs.append(abs(s - tel))
    if devs:
        print(f"C1 telescope: n={len(devs)} max_dev={max(devs):.2e} mean_dev={np.mean(devs):.2e}")
    else:
        print("C1 telescope: no data")


def check_c2():
    """compare per-hop IG (forward) with leave-one-out necessity (ablation)"""
    pairs = []
    for r in recs:
        igs = [h["ig"] for h in r["hops"]]
        necs = [a["delta_h"] for a in r["ablation"]]
        for ig, nec in zip(igs, necs):
            pairs.append((ig, nec))
    pairs = np.array(pairs)
    igs, necs = pairs[:, 0], pairs[:, 1]
    corr = np.corrcoef(igs, necs)[0, 1]
    diff = np.abs(igs - necs)
    print(f"C2 IG-vs-necessity: n={len(pairs)} corr={corr:.4f} "
          f"mean|diff|={np.mean(diff):.4f} frac_equal(1e-6)={np.mean(diff<1e-6):.3f}")
    print(f"    sign_disagree={np.mean(np.sign(igs)!=np.sign(necs)):.3f} "
          f"(IG>0 but removal raises entropy negatively => redundancy)")


def check_c3():
    """large entropy drop but wrong answer: substitution-style failures"""
    rows = []
    for r in recs:
        h_full = r["baseline"]["h"]
        em = r["baseline"]["em"]
        # prior entropy = first hop h_before
        if r["hops"]:
            h0 = r["hops"][0]["h_before"]
            drop = h0 - h_full
        else:
            continue
        rows.append((drop, em))
    rows = np.array(rows)
    drops, ems = rows[:, 0], rows[:, 1]
    # split by drop magnitude
    med = np.median(drops)
    hi = drops > med
    print(f"C3 entropy-drop-vs-correct: n={len(rows)} median_drop={med:.4f}")
    print(f"    high-drop group EM={np.mean(ems[hi]):.4f}  low-drop group EM={np.mean(ems[~hi]):.4f}")
    print(f"    high-drop & wrong frac={np.mean(ems[hi]==0):.3f}")
    corr = np.corrcoef(drops, ems)[0, 1]
    print(f"    corr(drop, EM)={corr:.4f}")


def check_c4_answer_space():
    """coverage: is gold answer in candidate space? structural ceiling"""
    # from probe earlier 68.25%; recompute from records if answer space stored
    print("C4 answer-space coverage: see probe.py (68.25% documented)")


if __name__ == "__main__":
    print("=" * 64)
    check_c1()
    check_c2()
    check_c3()
    check_c4_answer_space()
    print("=" * 64)
