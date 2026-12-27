"""Deep analysis on top of the saved experiment records.

Recomputes the exact reader distribution for each recorded path, checks it
against the stored residual entropy, and derives:
  * failure budget and the strict-reachability ceiling,
  * top-1 confidence calibration (Brier, ECE, confidence-accuracy gap),
  * information-gain decomposition by reachability layer and gold surprisal.

All quantities are computed from the already saved paths and the public
HotpotQA distractor development set; no gold information enters the reader.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from common import load_bridge_questions, build_nodes_and_entities
from evaluate import normalize_answer
from info_theory import entropy
from reader import reader_distribution, predict_answer


def brier(conf, correct):
    return float(np.mean((np.asarray(conf, float) - np.asarray(correct, float)) ** 2))


def ece(conf, correct, n_bins=5):
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def boot_ci(vals, n_boot=5000, seed=42):
    x = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(axis=1), [2.5, 97.5])]


def boot_diff_ci(a, b, n_boot=5000, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return [float(v) for v in np.percentile(d[idx].mean(axis=1), [2.5, 97.5])]


def dist_from_path(q, nodes, space, path):
    keys = [(e["title"], int(e["sid"])) if isinstance(e, dict) else e for e in path]
    dist, _ = reader_distribution(q["question"], nodes, space, keys)
    return dist


def main():
    qs = load_bridge_questions()
    spaces = {}
    strict = {}
    prior = {}
    for q in qs:
        _, space = build_nodes_and_entities(q)
        spaces[q["id"]] = space
        ns = {normalize_answer(a) for a in space}
        strict[q["id"]] = int(normalize_answer(q["answer"]) in ns)
        prior[q["id"]] = math.log2(len(space))

    out = {"n": len(qs), "strict_in": int(sum(strict.values())), "retrievers": {}}
    for tag, fname in [("bm25", "experiment_bm25.json"), ("tfidf", "experiment_tfidf.json")]:
        recs = json.load(open(os.path.join(ROOT, "results", fname), encoding="utf-8"))["records"]
        assert len(recs) == len(qs)
        by_id = {r["qid"]: r for r in recs}
        res = {"baseline": {}, "improved": {}}
        max_h_err = 0.0
        for q in qs:
            qid = q["id"]
            nodes, _ = build_nodes_and_entities(q)
            space = spaces[qid]
            rec = by_id[qid]
            for strat in ("baseline", "improved"):
                path = rec[strat]["path"]
                d = dist_from_path(q, nodes, space, path)
                h = entropy(d)
                max_h_err = max(max_h_err, abs(h - rec[strat]["h"]))
                pred = predict_answer(d)
                em = int(normalize_answer(pred) == normalize_answer(q["answer"]))
                assert em == int(rec[strat]["em"]), (qid, strat, pred, q["answer"])
                pt = max(d.values())
                gold_norm = normalize_answer(q["answer"])
                p_gold = sum(v for a, v in d.items() if normalize_answer(a) == gold_norm)
                res[strat][qid] = {
                    "h": h, "ig": prior[qid] - h, "p_top": pt, "em": em,
                    "strict": strict[qid], "p_gold": p_gold,
                    "sf_f1": float(rec[strat]["sf_f1"]),
                }
        assert max_h_err < 1e-8, max_h_err
        res["max_recomputed_entropy_err"] = max_h_err

        # failure budget + calibration + information budget
        summary = {}
        for strat in ("baseline", "improved"):
            rows = [res[strat][q["id"]] for q in qs]
            si = [r for r in rows if r["strict"] == 1]
            so = [r for r in rows if r["strict"] == 0]
            summary[strat] = {
                "em": float(np.mean([r["em"] for r in rows])),
                "em_reachable": float(np.mean([r["em"] for r in si])),
                "em_unreachable": float(np.mean([r["em"] for r in so])),
                "n_correct": int(sum(r["em"] for r in rows)),
                "n_reachable_wrong": int(sum(1 - r["em"] for r in si)),
                "n_unreachable": len(so),
                "mean_h": float(np.mean([r["h"] for r in rows])),
                "mean_h_reachable": float(np.mean([r["h"] for r in si])),
                "mean_h_unreachable": float(np.mean([r["h"] for r in so])),
                "mean_prior": float(np.mean([prior[q["id"]] for q in qs])),
                "mean_ig": float(np.mean([r["ig"] for r in rows])),
                "mean_ig_reachable": float(np.mean([r["ig"] for r in si])),
                "mean_ig_unreachable": float(np.mean([r["ig"] for r in so])),
                "ig_unreachable_share": float(
                    len(so) * np.mean([r["ig"] for r in so]) / (len(rows) * np.mean([r["ig"] for r in rows]))),
                "mean_p_top": float(np.mean([r["p_top"] for r in rows])),
                "mean_p_top_reachable": float(np.mean([r["p_top"] for r in si])),
                "mean_p_top_unreachable": float(np.mean([r["p_top"] for r in so])),
                "brier": brier([r["p_top"] for r in rows], [r["em"] for r in rows]),
                "ece5": ece([r["p_top"] for r in rows], [r["em"] for r in rows]),
                "conf_gap": float(np.mean([r["p_top"] - r["em"] for r in rows])),
                "conf_gap_reachable": float(np.mean([r["p_top"] - r["em"] for r in si])),
                "mean_gold_surprisal_reachable": float(np.mean([-math.log2(max(r["p_gold"], 1e-12)) for r in si])),
                "sf_f1": float(np.mean([r["sf_f1"] for r in rows])),
            }
            summary[strat]["p_top_ci"] = boot_ci([r["p_top"] for r in rows])
            summary[strat]["ig_ci"] = boot_ci([r["ig"] for r in rows])
            summary[strat]["gold_surprisal_ci"] = boot_ci(
                [-math.log2(max(r["p_gold"], 1e-12)) for r in si])

        # paired differences improved - baseline
        diff = {}
        for key in ["h", "p_top", "em", "sf_f1"]:
            a = [res["improved"][q["id"]][key] for q in qs]
            b = [res["baseline"][q["id"]][key] for q in qs]
            diff[key + "_mean"] = float(np.mean(a) - np.mean(b))
            diff[key + "_ci"] = boot_diff_ci(a, b)
        si_ids = [q["id"] for q in qs if strict[q["id"]] == 1]
        a = [-math.log2(max(res["improved"][i]["p_gold"], 1e-12)) for i in si_ids]
        b = [-math.log2(max(res["baseline"][i]["p_gold"], 1e-12)) for i in si_ids]
        diff["gold_surprisal_reachable_mean"] = float(np.mean(a) - np.mean(b))
        diff["gold_surprisal_reachable_ci"] = boot_diff_ci(a, b)

        res["summary"] = summary
        res["paired_diff"] = diff
        out["retrievers"][tag] = res
        print(tag, "max_h_err=", max_h_err)
        for st in ("baseline", "improved"):
            s = summary[st]
            print(" ", st, "EM=", round(s["em"], 4), "EM|reach=", round(s["em_reachable"], 4),
                  "H=", round(s["mean_h"], 4), "IG=", round(s["mean_ig"], 4),
                  "IG|reach=", round(s["mean_ig_reachable"], 4),
                  "IG|unreach=", round(s["mean_ig_unreachable"], 4),
                  "p_top=", round(s["mean_p_top"], 4), "gap=", round(s["conf_gap"], 4),
                  "Brier=", round(s["brier"], 4), "ECE=", round(s["ece5"], 4),
                  "surprisal|reach=", round(s["mean_gold_surprisal_reachable"], 4))
        print("  paired diff H/p_top/gold_surprisal:",
              round(diff["h_mean"], 4), round(diff["p_top_mean"], 4),
              round(diff["gold_surprisal_reachable_mean"], 4),
              "CI:", [round(x, 4) for x in diff["gold_surprisal_reachable_ci"]])

    path = os.path.join(ROOT, "results", "deep_analysis.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", path)


if __name__ == "__main__":
    main()
