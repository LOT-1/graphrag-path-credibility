"""Main experiment orchestration.

Pipeline per question:
  1. build evidence-node graph + fixed candidate answer space
  2. BM25 baseline retrieval -> fixed candidate path set (same for all methods)
  3. fixed reader -> p(a|Q,P) for each path
  4. baseline ranking (BM25 path score) vs info-gain re-ranking
  5. per-hop IG / conditional mutual information; leave-one-edge-out ablation
  6. metrics: EM/F1, SF P/R/F1, path length, tokens, redundancy rate

Outputs a JSON with all per-question records and aggregate metrics.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from common import load_bridge_questions, build_nodes_and_entities, N_SAMPLES
from retriever import build_graph, score_sentences_bm25, score_sentences_tfidf, generate_candidate_paths
from reader import reader_distribution, predict_answer
from info_theory import entropy, hop_analysis, ablation
from evaluate import em_score, f1_score, supporting_fact_prf, mean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def run(retriever="bm25"):
    questions = load_bridge_questions(n=N_SAMPLES)
    records = []
    ans_space_cov = 0

    for qi, q in enumerate(questions):
        nodes, answer_space = build_nodes_and_entities(q)
        # candidate-space coverage check (diagnostic only, never used by reader)
        if predict_answer({a: 1.0 for a in answer_space}) is not None:
            ans_space_cov += int(any(
                w in " ".join(answer_space).lower()
                for w in q["answer"].lower().split()
            ))

        G = build_graph(nodes)
        scores = score_sentences_bm25(q["question"], nodes) if retriever == "bm25" \
            else score_sentences_tfidf(q["question"], nodes)
        paths = generate_candidate_paths(q["question"], nodes, G, scores,
                                         top_k_paths=5, method=retriever)
        if not paths:
            continue

        # ----- fixed reader distributions for every candidate path -----
        path_info = []
        for p in paths:
            dist, _ = reader_distribution(q["question"], nodes, answer_space, p)
            h = entropy(dist)
            pred = predict_answer(dist)
            path_score_bm25 = sum(scores.get(x, 0.0) for x in p)
            # cumulative information gain: total entropy reduction along the path
            h0 = entropy(reader_distribution(q["question"], nodes, answer_space, [])[0])
            cum_ig = h0 - h
            path_info.append({
                "nodes": list(p),
                "h": h,
                "pred": pred,
                "em": em_score(pred, q["answer"]),
                "f1": f1_score(pred, q["answer"]),
                "bm25_score": path_score_bm25,
                "cum_ig": cum_ig,
            })

        # baseline: top path by BM25 score; improved: rank by cumulative info gain
        best_bm25 = max(path_info, key=lambda x: x["bm25_score"])
        best_ig = max(path_info, key=lambda x: x["cum_ig"])  # IG ranking strategy

        chosen = best_bm25["nodes"]
        gold = q["gold_facts"]
        sf_p, sf_r, sf_f = supporting_fact_prf(chosen, gold)

        n_tokens = sum(len(nodes[k]["text"].split()) for k in chosen if k in nodes)
        # redundancy = fraction of chosen edges with negligible info gain
        hops = hop_analysis(q["question"], nodes, answer_space, chosen)
        ab = ablation(q["question"], nodes, answer_space, chosen)
        igs = [abs(h["ig"]) for h in hops]
        redundancy = sum(1 for g in igs if g < 1e-6) / len(igs) if igs else 0.0

        # improved-path metrics for a fair comparison
        imp_nodes = best_ig["nodes"]
        imp_sf_p, imp_sf_r, imp_sf_f = supporting_fact_prf(imp_nodes, gold)
        imp_tokens = sum(len(nodes[k]["text"].split()) for k in imp_nodes if k in nodes)
        imp_hops = hop_analysis(q["question"], nodes, answer_space, imp_nodes)
        imp_igs = [abs(h["ig"]) for h in imp_hops]
        imp_redundancy = sum(1 for g in imp_igs if g < 1e-6) / len(imp_igs) if imp_igs else 0.0

        records.append({
            "qid": q["id"],
            "question": q["question"],
            "answer": q["answer"],
            "level": q["level"],
            "n_paths": len(paths),
            "n_edges_graph": G.number_of_edges(),
            "baseline": {
                "path": [{"title": k[0], "sid": k[1], "text": nodes[k]["text"]} for k in best_bm25["nodes"]],
                "pred": best_bm25["pred"], "h": best_bm25["h"],
                "em": best_bm25["em"], "f1": best_bm25["f1"],
                "sf_precision": sf_p, "sf_recall": sf_r, "sf_f1": sf_f,
                "path_len": len(best_bm25["nodes"]), "tokens": n_tokens,
                "redundancy": redundancy,
            },
            "improved": {
                "path": [{"title": k[0], "sid": k[1], "text": nodes[k]["text"]} for k in imp_nodes],
                "pred": best_ig["pred"], "h": best_ig["h"],
                "em": best_ig["em"], "f1": best_ig["f1"],
                "sf_precision": imp_sf_p, "sf_recall": imp_sf_r, "sf_f1": imp_sf_f,
                "path_len": len(imp_nodes), "tokens": imp_tokens,
                "redundancy": imp_redundancy,
            },
            "hops": hops,
            "ablation": ab,
        })

    # ----- aggregate -----
    def agg(key, field):
        return mean([r[key][field] for r in records])

    summary = {
        "n_questions": len(records),
        "retriever": retriever,
        "candidate_space_coverage_diag": ans_space_cov / len(records) if records else 0,
        "baseline": {
            "em": agg("baseline", "em"),
            "f1": agg("baseline", "f1"),
            "sf_precision": agg("baseline", "sf_precision"),
            "sf_recall": agg("baseline", "sf_recall"),
            "sf_f1": agg("baseline", "sf_f1"),
            "path_len": agg("baseline", "path_len"),
            "tokens": agg("baseline", "tokens"),
            "redundancy": agg("baseline", "redundancy"),
            "mean_entropy": mean([r["baseline"]["h"] for r in records]),
        },
        "improved": {
            "em": agg("improved", "em"),
            "f1": agg("improved", "f1"),
            "sf_precision": agg("improved", "sf_precision"),
            "sf_recall": agg("improved", "sf_recall"),
            "sf_f1": agg("improved", "sf_f1"),
            "path_len": agg("improved", "path_len"),
            "tokens": agg("improved", "tokens"),
            "redundancy": agg("improved", "redundancy"),
            "mean_entropy": mean([r["improved"]["h"] for r in records]),
        },
        "mean_hop_ig": mean([h["ig"] for r in records for h in r["hops"]]),
        "mean_ablation_delta_h": mean([a["delta_h"] for r in records for a in r["ablation"]]),
        "frac_edges_critical": mean([
            sum(1 for a in r["ablation"] if a["delta_h"] > 0) / max(1, len(r["ablation"]))
            for r in records
        ]),
    }
    payload = {"summary": summary, "records": records}
    out_path = os.path.join(OUT_DIR, f"experiment_{retriever}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nSaved ->", out_path)
    return payload


if __name__ == "__main__":
    ret = sys.argv[1] if len(sys.argv) > 1 else "bm25"
    run(ret)
