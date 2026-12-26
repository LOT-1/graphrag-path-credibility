# -*- coding: utf-8 -*-
"""位置保持替换 / 原位清空消融：严格隔离「位置前移效应」与「内容效应」。

对路径 P=(Z_1,...,Z_L) 的位置 m（0 基），比较三种同/异长度操作：
  1) nec(Z_m)       = H(P 删除 Z_m 并前移) - H(P)           # 既有留一消融
  2) nec_null(Z_m)  = H(P 原位清空 Z_m，其余位置不动) - H(P) # 同长度、零内容
  3) nec_pos(Z_m)   = H(P 原位换入同主题干扰句) - H(P)       # 同长度、替换内容

于是对非末位 m<L-1：
  shift_effect  = nec(Z_m) - nec_null(Z_m)   严格量化删除后位置前移带来的熵变
  content_effect= nec_pos(Z_m) - nec_null(Z_m) 量化同主题替换句的内容贡献
而末位 m=L-1 时删除与原位清空得到完全相同序列 P_{<L}，故
  nec(Z_L) = nec_null(Z_L) = IG_L  （严格恒等，作为核验断言）

替换句选取只用题面与候选段落文本，不接触 answer / supporting_facts：
  从本题 10 段中不在当前路径的句子里，取与 Z_m 词面 Jaccard 相似度最高者。
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import load_bridge_questions, build_nodes_and_entities, norm
from reader import reader_distribution
from info_theory import entropy

RES = os.path.join(ROOT, "results")
NULL_KEY = ("__NULL_POS__", -1)


def jaccard(a, b):
    sa, sb = set(norm(a).split()), set(norm(b).split())
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def pick_replacement(nodes, path, m):
    """路径外、与 Z_m 词面最相似的句子；无候选时返回 NULL_KEY。"""
    text_m = nodes[path[m]]["text"]
    pool = [k for k in nodes if k not in path and k != NULL_KEY]
    if not pool:
        return NULL_KEY
    best = max(pool, key=lambda k: (jaccard(text_m, nodes[k]["text"]),
                                    -abs(len(nodes[k]["text"]) - len(text_m)),
                                    str(k)))
    if jaccard(text_m, nodes[best]["text"]) <= 0.0:
        return NULL_KEY
    return best


def run_one(exp_file):
    d = json.load(open(os.path.join(RES, exp_file), encoding="utf-8"))
    qs = {q["id"]: q for q in load_bridge_questions(400, 42)}
    nec, nec_null, nec_pos, igs, last = [], [], [], [], []
    max_last_null_err = 0.0
    max_pos_decomp_err = 0.0
    n_replaced = 0
    for rec in d["records"]:
        q = qs[rec["qid"]]
        nodes, sp = build_nodes_and_entities(q)
        nodes_aug = dict(nodes)
        nodes_aug[NULL_KEY] = {"text": "", "title": "__NULL_POS__", "sid": -1}
        path = [(p["title"], p["sid"]) for p in rec["baseline"]["path"]]
        L = len(path)
        h_full = entropy(reader_distribution(q["question"], nodes_aug, sp, path)[0])
        qw = set(norm(q["question"]).split())
        for m in range(L):
            rep = pick_replacement(nodes, path, m)
            if rep != NULL_KEY:
                n_replaced += 1
            p_del = path[:m] + path[m + 1:]
            p_null = path[:m] + [NULL_KEY] + path[m + 1:]
            p_pos = path[:m] + [rep] + path[m + 1:]
            h_del = entropy(reader_distribution(q["question"], nodes_aug, sp, p_del)[0])
            h_null = entropy(reader_distribution(q["question"], nodes_aug, sp, p_null)[0])
            h_pos = entropy(reader_distribution(q["question"], nodes_aug, sp, p_pos)[0])
            g = rec["hops"][m]["ig"]
            igs.append(g)
            nec.append(h_del - h_full)
            nec_null.append(h_null - h_full)
            nec_pos.append(h_pos - h_full)
            last.append(m == L - 1)
            if m == L - 1:
                max_last_null_err = max(max_last_null_err, abs((h_del - h_full) - (h_null - h_full)),
                                        abs((h_del - h_full) - g))
            # 验证式(8) 位置保持原始分分解：gamma*(u'_a,m - u_a,m)/(m+1)
            _, s_full = reader_distribution(q["question"], nodes_aug, sp, path)
            _, s_pos = reader_distribution(q["question"], nodes_aug, sp, p_pos)
            st_m = set(norm(nodes[path[m]]["text"]).split())
            rel_m = len(st_m & qw) / (len(st_m) + 1e-9)
            if rep == NULL_KEY:
                u_rep = 0.0
            else:
                st_r = set(norm(nodes[rep]["text"]).split())
                rel_r = len(st_r & qw) / (len(st_r) + 1e-9)
            for a in sp:
                at = set(norm(a).split())
                gam = 0.25 if at.issubset(qw) else 1.0
                u_old = (len(at & st_m) / len(at) if at else 0.0) * (rel_m + 0.20)
                if rep == NULL_KEY:
                    u_new = 0.0
                else:
                    u_new = (len(at & st_r) / len(at) if at else 0.0) * (rel_r + 0.20)
                pred = gam * (u_new - u_old) / (m + 1)
                max_pos_decomp_err = max(max_pos_decomp_err, abs((s_pos[a] - s_full[a]) - pred))

    nec = np.array(nec); nec_null = np.array(nec_null); nec_pos = np.array(nec_pos)
    igs = np.array(igs); last = np.array(last)
    nl = ~last
    shift = nec[nl] - nec_null[nl]
    content = nec_pos[nl] - nec_null[nl]
    flip_shift = np.sign(nec[nl]) != np.sign(nec_null[nl])
    flip_pos = np.sign(nec[nl]) != np.sign(nec_pos[nl])
    return {
        "n_units": int(len(nec)), "n_nonlast": int(nl.sum()), "n_last": int(last.sum()),
        "n_replaced": n_replaced,
        "max_last_nec_null_ig_err": max_last_null_err,
        "max_pos_score_decomp_err": max_pos_decomp_err,
        "shift_effect_mean": float(shift.mean()),
        "shift_effect_mean_abs": float(np.abs(shift).mean()),
        "shift_effect_max_abs": float(np.abs(shift).max()),
        "shift_nonzero_frac": float(np.mean(np.abs(shift) > 1e-6)),
        "shift_sign_flip_n": int(flip_shift.sum()),
        "shift_sign_flip_frac": float(flip_shift.mean()),
        "pos_vs_del_sign_flip_n": int(flip_pos.sum()),
        "pos_vs_del_sign_flip_frac": float(flip_pos.mean()),
        "r_nec_nec_pos": float(np.corrcoef(nec[nl], nec_pos[nl])[0, 1]),
        "r_nec_null_nec_pos": float(np.corrcoef(nec_null[nl], nec_pos[nl])[0, 1]),
        "content_effect_mean_abs": float(np.abs(content).mean()),
        "pos_positive_frac": float(np.mean(nec_pos[nl] > 0)),
        "del_positive_frac": float(np.mean(nec[nl] > 0)),
    }


if __name__ == "__main__":
    out = {}
    for tag, fn in [("bm25", "experiment_bm25.json"), ("tfidf", "experiment_tfidf.json")]:
        out[tag] = run_one(fn)
        print("==", tag)
        for k, v in out[tag].items():
            print(f"  {k}: {v}")
        assert out[tag]["max_last_nec_null_ig_err"] < 1e-12
        assert out[tag]["max_pos_score_decomp_err"] < 1e-11
    path = os.path.join(RES, "pos_replacement_ablation.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", path)
