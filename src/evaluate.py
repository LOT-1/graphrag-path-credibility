"""Evaluation metrics."""
import re
from collections import Counter


def normalize_answer(s):
    def remove_articles(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)
    def white_space_fix(t):
        return " ".join(t.split())
    def remove_punc(t):
        return re.sub(r"[^a-z0-9 ]", " ", t.lower())
    return white_space_fix(remove_articles(remove_punc(s)))


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec = n / len(p)
    rec = n / len(g)
    return 2 * prec * rec / (prec + rec)


def em_score(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def supporting_fact_prf(pred_path, gold_facts):
    """pred_path: list of (title, sid) nodes. gold_facts: set of (title,sid)."""
    pred = set(pred_path)
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold_facts)
    prec = tp / len(pred)
    rec = tp / len(gold_facts) if gold_facts else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0
