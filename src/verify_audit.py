"""Independent audit: recompute every number quoted in the paper from raw records."""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import load_bridge_questions, build_nodes_and_entities

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

for name in ["bm25", "tfidf"]:
    d = json.load(open(os.path.join(RES, f"experiment_{name}.json"), encoding="utf-8"))
    recs = d["records"]
    print(f"================= {name.upper()} =================")

    # (1) critical-edge fraction: pooled vs question-level-mean
    all_d = [a["delta_h"] for r in recs for a in r["ablation"]]
    print("critical frac POOLED edges  :", round(float(np.mean([x > 0 for x in all_d])), 4),
          " n_edges=", len(all_d))
    print("critical frac QUESTION-mean  :", round(d["summary"]["frac_edges_critical"], 4))
    print("mean delta_h POOLED          :", round(float(np.mean(all_d)), 4))
    print("mean delta_h summary         :", round(d["summary"]["mean_ablation_delta_h"], 4))

    # (2) per-hop counts and means
    by_hop = {}
    for r in recs:
        for h in r["hops"]:
            by_hop.setdefault(h["hop"], []).append(h["ig"])
    hop_counts = {k: len(v) for k, v in sorted(by_hop.items())}
    hop_means = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_hop.items())}
    print("hop counts                   :", hop_counts)
    print("hop means                    :", hop_means)

    # (3) IG-ranking == min-entropy identity check
    # recompute per question: is argmax cum_ig == argmin h ?
    # We cannot recompute paths here, but verify cum_ig=h0-h identity analytically:
    # h0 is constant per question => argmax cum_ig == argmin h necessarily.
    print("NOTE: cum_ig = h0 - h, h0 constant per question => IG ranking == min-entropy selection")

    # (4) candidate-answer-space coverage diagnostic meaning
    print("candidate_space_coverage_diag:", round(d["summary"]["candidate_space_coverage_diag"], 4))

    # (5) case studies: exact question text + numbers
    for r in recs:
        if "Holger Danske" in r["question"]:
            print("---- CASE1 (Holger) ----")
            print("question EXACT:", repr(r["question"]))
            print("answer:", r["answer"], "| pred:", r["baseline"]["pred"], "| EM:", r["baseline"]["em"])
            print("SF-F1:", round(r["baseline"]["sf_f1"], 4))
            print("hops IG:", [round(h["ig"], 3) for h in r["hops"]])
            print("ablation dH:", [round(a["delta_h"], 3) for a in r["ablation"]])
        if "Pacific Games" in r["question"] and "basketball" in r["question"]:
            print("---- CASE2 (Pacific Games) ----")
            print("question EXACT:", repr(r["question"]))
            print("answer:", r["answer"], "| pred:", r["baseline"]["pred"], "| EM:", r["baseline"]["em"])
            print("SF-F1:", round(r["baseline"]["sf_f1"], 4))
            print("hops IG:", [round(h["ig"], 3) for h in r["hops"]])
            print("ablation dH:", [round(a["delta_h"], 3) for a in r["ablation"]])
    print()

# (6) verify gold answer presence in candidate answer space for the two cases
print("================= ANSWER-SPACE CHECK =================")
qs = load_bridge_questions(n=400, seed=42)
for q in qs:
    if "Holger Danske" in q["question"] or ("Pacific Games" in q["question"] and "basketball" in q["question"]):
        nodes, space = build_nodes_and_entities(q)
        ans = q["answer"]
        ans_norm = " ".join(ans.lower().replace(",", " ").split())
        space_norm = [" ".join(a.lower().replace(",", " ").split()) for a in space]
        exact = ans_norm in space_norm
        token_hit = all(w in " ".join(space_norm) for w in ans_norm.split())
        print("Q:", q["question"][:70], "...")
        print("  gold answer:", repr(ans), "| exact-in-space:", exact, "| all-tokens-in-space:", token_hit)
        print("  answer-space size:", len(space))
