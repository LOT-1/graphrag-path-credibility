"""Information-theoretic metrics and leave-one-edge-out ablation.

Formulas follow the assignment:
  H(A|Q,P)                 = -sum_a p(a) log2 p(a)
  IG_t                     = H(A|Q,P_before) - H(A|Q,P_after)
  I(A; Z_t | Q, P_<t)      = H(A|Q,P_before) - H(A|Q,P_before + z_t)
  necessity(edge)          = H(A|Q,P_without_edge) - H(A|Q,P)   (positive => edge
                             reduces uncertainty => necessary/关键)
All probabilities come from the SAME fixed reader (reader.py).
"""
import math

from reader import reader_distribution


def entropy(dist):
    h = 0.0
    for p in dist.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


def path_distribution(question, nodes, answer_space, path):
    dist, scores = reader_distribution(question, nodes, answer_space, path)
    return dist, entropy(dist), scores


def hop_analysis(question, nodes, answer_space, path):
    """Sequential addition of each relation z_t; return per-hop IG (bits)."""
    h_before = entropy(reader_distribution(question, nodes, answer_space, [])[0])
    # empty-path prior; reader with empty path still produces a prior-driven dist
    rec = []
    prefix = []
    for t, z in enumerate(path):
        prefix.append(z)
        h_after = entropy(reader_distribution(question, nodes, answer_space, prefix)[0])
        ig = h_before - h_after   # I(A; Z_t | Q, P_<t) == IG_t here
        rec.append({
            "hop": t + 1,
            "node": z,
            "h_before": h_before,
            "h_after": h_after,
            "ig": ig,
        })
        h_before = h_after
    return rec


def ablation(question, nodes, answer_space, path):
    """Delete each single relation; measure conditional-entropy change."""
    h_full = entropy(reader_distribution(question, nodes, answer_space, path)[0])
    rec = []
    for i, z in enumerate(path):
        reduced = path[:i] + path[i + 1:]
        h_wo = entropy(reader_distribution(question, nodes, answer_space, reduced)[0])
        # necessity: positive means removing the edge INCREASES uncertainty
        rec.append({
            "edge": z,
            "h_full": h_full,
            "h_without": h_wo,
            "delta_h": h_wo - h_full,
        })
    return rec
