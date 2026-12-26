"""Deterministic two-hop extractive reader -> answer probability distribution.

The reader maps (question, evidence path P) to p(a | Q, P) over a fixed
candidate answer space A. It NEVER sees the gold answer or supporting_facts.

Two-hop scoring: a candidate answer a scores high when it appears in an
evidence sentence that is itself relevant to the question. This mirrors the
bridge structure of HotpotQA (question entity -> bridge sentence -> answer
entity):

    score(a) = sum_t decay(t) * contain(a, s_t) * (rel(s_t, Q) + eps)
    contain(a,s) = fraction of a's content tokens present in sentence s
    rel(s,Q)     = fraction of sentence tokens that are question tokens

Candidates made only of question tokens are down-weighted (they are typically
the question entity, not the answer). A softmax with temperature T produces
the distribution. Because the reader is fixed and deterministic, the resulting
conditional entropies are a proxy distribution from a FIXED READER, not a
single-sample model confidence -- stated explicitly in the writeup.
"""
import math
from collections import Counter

from common import norm


def _tokens(s):
    return [w for w in norm(s).split() if w]


def reader_distribution(question, nodes, answer_space, path,
                        temperature=0.35, base=0.20, qpenalty=0.25):
    """Return {answer: prob} and the raw score dict for one path P."""
    qtok = set(_tokens(question))
    sent_entries = [(nodes[k]["text"]) for k in path if k in nodes]

    # sentence relevance to the question
    sent_rel = []
    for txt in sent_entries:
        stok = set(_tokens(txt))
        rel = len(stok & qtok) / (len(stok) + 1e-9) if stok else 0.0
        sent_rel.append(rel)

    scores = {}
    for a in answer_space:
        atok = set(_tokens(a))
        if not atok:
            continue
        s = 0.0
        for t, txt in enumerate(sent_entries):
            stok = set(_tokens(txt))
            contain = len(atok & stok) / len(atok)
            decay = 1.0 / (1.0 + t)
            s += decay * contain * (sent_rel[t] + base)
        # down-weight candidates that consist solely of question words
        if atok <= qtok:
            s *= qpenalty
        scores[a] = s

    if not scores or max(scores.values()) <= 0:
        m = len(answer_space) or 1
        return {a: 1.0 / m for a in answer_space}, {a: 0.0 for a in answer_space}

    mx = max(scores.values())
    exps = {a: math.exp((s - mx) / temperature) for a, s in scores.items()}
    z = sum(exps.values())
    dist = {a: e / z for a, e in exps.items()}
    return dist, scores


def predict_answer(dist):
    if not dist:
        return None
    return max(dist.items(), key=lambda x: x[1])[0]
