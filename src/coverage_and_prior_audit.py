# -*- coding: utf-8 -*-
"""覆盖口径、先验熵规模、严格异号与案例机制的复核脚本（第七轮审阅配套）。

目的：把论文第七轮修订中新增或修正的全部统计量从原始实验 JSON 与公开建库代码重算，
      写入 results/coverage_and_prior_audit.json，保证每个引用数字均可重跑追溯。

口径说明：
1. strict_cov（严格候选可达）：normalize_answer(gold) 与候选空间某候选的 normalize_answer 相等，
   normalize_answer 与 evaluate.py 的 EM 判定完全一致（小写、去标点、去冠词、压缩空白）。
2. loose_cov（原 run_experiment.py 的 candidate_space_coverage_diag 口径）：
   gold 任一空白分隔词元作为子串出现在 " ".join(answer_space).lower() 中即记 1。
3. 异号（严格）：IG_t * necessity_t < 0；对照旧脚本 np.sign(igs) != np.sign(necs)（后者把 0 与正/负之差也计入）。
4. 宏平均与合并比例：frac_edges_critical 与 summary.redundancy 为逐题比值的均值（宏平均），
   本脚本同时给出全部证据单元合并计算的比例。
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats
from scipy.stats import norm as scipy_norm

sys.path.insert(0, os.path.dirname(__file__))
import re
from common import (
    load_bridge_questions, build_nodes_and_entities,
    STOP_ENTITIES, norm, MAX_ENTITIES,
)
from evaluate import normalize_answer
from reader import reader_distribution
from info_theory import hop_analysis, entropy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def fisher_ci(r, n):
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]


def strat_boot_ci(x, y, n_boot=20000, seed=42):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), True),
                              rng.choice(neg, len(neg), True)])
        boots.append(np.corrcoef(x[idx], y[idx])[0, 1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]


def partial_r(x, y, covs):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(x))] + [np.asarray(c, float) for c in covs])
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = len(x) - 2 - len(covs)
    t = r * math.sqrt(df / (1.0 - r * r))
    p = float(2 * stats.t.sf(abs(t), df))
    return r, p


def mc_power(n, npos, r_targets=(0.1, 0.14, 0.2, 0.3), B=20000, seed=123):
    """高斯 copula 模拟：X 潜变量与阈值化二值 Y 的潜相关 rho 经正态密度因子映射到点二列 r。"""
    rng = np.random.default_rng(seed)
    p1 = npos / n
    t_cut = scipy_norm.ppf(1.0 - p1)
    factor = scipy_norm.pdf(t_cut) / math.sqrt(p1 * (1.0 - p1))  # rho=1 时可达到的最大点二列 r
    zcrit = scipy_norm.ppf(0.975)
    tcrit = stats.t.ppf(0.975, n - 2)
    out = {"n": n, "n_pos": npos, "max_pb_r_at_rho1": float(factor), "by_target": {}}
    # 预生成正态矩阵加速
    E = rng.standard_normal((B, n))
    for rt in r_targets:
        rho = rt / factor
        Z = rng.standard_normal((B, n))
        x = rho * E + math.sqrt(1.0 - rho * rho) * Z
        y = (E < t_cut).astype(float)
        xc = x - x.mean(axis=1, keepdims=True)
        yc = y - y.mean(axis=1, keepdims=True)
        robs = (xc * yc).sum(axis=1) / np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
        tstat = robs * np.sqrt((n - 2) / (1.0 - robs ** 2))
        mc_pw = float((np.abs(tstat) > tcrit).mean())
        zr = abs(math.atanh(rt)) * math.sqrt(n - 3)
        norm_pw = float(scipy_norm.cdf(zr - zcrit) + scipy_norm.cdf(-zr - zcrit))
        mde_norm = float(math.tanh((zcrit + scipy_norm.ppf(0.8)) / math.sqrt(n - 3)))
        out["by_target"][str(rt)] = {"mc_power": mc_pw, "norm_power": norm_pw,
                                    "mde80_norm": mde_norm}
    return out


SPAN_RE = r"\b(?:[A-Z][a-zA-Z0-9\-\']*\s+){0,3}[A-Z][a-zA-Z0-9\-\']*\b"


def extraction_failure_category(q):
    """把严格不可达题的漏抽原因按候选空间构造流水线的先后顺序做互斥归类。

    顺序：STOP_ENTITIES 精确过滤 -> 正则未产出可归一化匹配的全串 span ->
          句频 > max_df 高频过滤 -> 频次排序后未进前 MAX_ENTITIES 名截断。
    句频与排序规则与 common.build_nodes_and_entities 逐行一致。
    句频匹配的展示形式按 EM 的 normalize_answer 对齐（消除冠词/引号差异）。
    """
    g = q["answer"]
    df = {}
    for ti in range(len(q["titles"])):
        for s in q["sents"][ti]:
            seen = set()
            for m in re.findall(SPAN_RE, s):
                m = m.strip()
                k = norm(m)
                if not k or k in STOP_ENTITIES or k in seen:
                    continue
                seen.add(k)
                disp = " ".join(m.split())
                df[disp] = df.get(disp, 0) + 1
    max_df = max(2, int(0.4 * len(q["titles"])))
    ents = sorted([(e, c) for e, c in df.items() if c <= max_df],
                  key=lambda x: (-x[1], x[0]))
    topk = [e for e, _ in ents[:MAX_ENTITIES]]
    dm = [e for e in df if normalize_answer(e) == normalize_answer(g)]
    stop_norms = {normalize_answer(s) for s in STOP_ENTITIES}
    if norm(g) in STOP_ENTITIES or normalize_answer(g) in stop_norms:
        return "stop_entity_filter", None
    if not dm:
        return "regex_not_span", None
    freq = df[dm[0]]
    if freq > max_df:
        return "max_df_freq_filter", freq
    if dm[0] not in topk:
        return "top40_truncation", freq
    return "unclassified", freq


def auc_and_ci(x, y, n_boot=5000, seed=42):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    pos, neg = x[y == 1], x[y == 0]
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auc = float(u.statistic / (len(pos) * len(neg)))
    p = float(u.pvalue)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pb = rng.choice(pos, len(pos), True)
        nb = rng.choice(neg, len(neg), True)
        boots.append(stats.mannwhitneyu(pb, nb, alternative="two-sided").statistic
                     / (len(pb) * len(nb)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, p, [float(lo), float(hi)]


def high_low_stats(drop, em):
    drop = np.asarray(drop, float)
    em = np.asarray(em, float)
    med = float(np.median(drop))
    hi, lo = drop > med, drop <= med
    n_hi, n_lo = int(hi.sum()), int(lo.sum())
    s_hi, s_lo = int(em[hi].sum()), int(em[lo].sum())
    e_hi, e_lo = float(em[hi].mean()), float(em[lo].mean())
    se = math.sqrt(e_hi * (1 - e_hi) / n_hi + e_lo * (1 - e_lo) / n_lo)
    _, pf = stats.fisher_exact([[s_hi, n_hi - s_hi], [s_lo, n_lo - s_lo]])
    return {
        "median_drop": med, "n_hi": n_hi, "n_lo": n_lo,
        "em_hi": e_hi, "em_lo": e_lo, "diff_hi_minus_lo": e_hi - e_lo,
        "ci_diff": [e_hi - e_lo - 1.96 * se, e_hi - e_lo + 1.96 * se],
        "fisher_p": float(pf),
    }


def case_profile(q, rec, sp):
    nodes, _ = build_nodes_and_entities(q)
    path = [(d["title"], d["sid"]) for d in rec["baseline"]["path"]]
    pref = []
    for L in range(len(path) + 1):
        dist, sc = reader_distribution(q["question"], nodes, sp, path[:L])
        h = entropy(dist)
        top = sorted(dist.items(), key=lambda kv: -kv[1])[:3]
        pref.append({
            "L": L,
            "H": h,
            "top3": [[a, float(p)] for a, p in top],
            "p_gold": float(dist.get(q["answer"], 0.0)),
            "p_pred": float(dist.get(rec["baseline"]["pred"], 0.0)),
            "s_gold": float(sc.get(q["answer"], 0.0)),
            "s_pred": float(sc.get(rec["baseline"]["pred"], 0.0)),
        })
    gold = q["answer"]
    return {
        "qid": q["id"],
        "question": q["question"],
        "gold": gold,
        "pred": rec["baseline"]["pred"],
        "em": rec["baseline"]["em"],
        "answer_f1": rec["baseline"]["f1"],
        "sf_f1": rec["baseline"]["sf_f1"],
        "K_Q": len(sp),
        "log2K": math.log2(len(sp)),
        "H_full": rec["baseline"]["h"],
        "drop": rec["hops"][0]["h_before"] - rec["baseline"]["h"],
        "h_norm_resid": rec["baseline"]["h"] / math.log2(len(sp)),
        "ig": [h["ig"] for h in rec["hops"]],
        "necessity": [a["delta_h"] for a in rec["ablation"]],
        "idx_gold_in_space": sp.index(gold) if gold in sp else -1,
        "prefixes": pref,
    }


def main():
    qs = load_bridge_questions(n=400, seed=42)
    qmap = {q["id"]: q for q in qs}
    strict, loose, exact_str, logK, k_size = {}, {}, {}, {}, {}
    for q in qs:
        _, sp = build_nodes_and_entities(q)
        ns = set(normalize_answer(a) for a in sp)
        strict[q["id"]] = int(normalize_answer(q["answer"]) in ns)
        exact_str[q["id"]] = int(q["answer"] in sp)
        loose[q["id"]] = int(any(w in " ".join(sp).lower()
                                 for w in q["answer"].lower().split()))
        logK[q["id"]] = math.log2(len(sp))
        k_size[q["id"]] = len(sp)

    n_strict_in = sum(strict.values())
    n_loose_in = sum(loose.values())
    n_partial_only = sum(1 for q in qs if loose[q["id"]] == 1 and strict[q["id"]] == 0)
    cross = {
        "strict1_loose1": sum(1 for q in qs if strict[q["id"]] == 1 and loose[q["id"]] == 1),
        "strict1_loose0": sum(1 for q in qs if strict[q["id"]] == 1 and loose[q["id"]] == 0),
        "strict0_loose1": sum(1 for q in qs if strict[q["id"]] == 0 and loose[q["id"]] == 1),
        "strict0_loose0": sum(1 for q in qs if strict[q["id"]] == 0 and loose[q["id"]] == 0),
    }
    qid_strict1_loose0 = {q["id"] for q in qs if strict[q["id"]] == 1 and loose[q["id"]] == 0}

    # 273 道严格不可达题的漏抽分解与原文包含率
    bm_tmp = json.load(open(os.path.join(RES, "experiment_bm25.json"), encoding="utf-8"))["records"]
    tf_tmp = json.load(open(os.path.join(RES, "experiment_tfidf.json"), encoding="utf-8"))["records"]
    bm_by_q = {r["qid"]: r for r in bm_tmp}
    tf_by_q = {r["qid"]: r for r in tf_tmp}
    cat_counts = {"regex_not_span": 0, "top40_truncation": 0,
                  "max_df_freq_filter": 0, "stop_entity_filter": 0, "unclassified": 0}
    cat_examples = {k: [] for k in cat_counts}
    containment = {"context_norm_sub": 0, "context_raw_sub": 0,
                   "bm25_path_norm_sub": 0, "tfidf_path_norm_sub": 0,
                   "bm25_path_raw_sub": 0, "tfidf_path_raw_sub": 0}
    for q in qs:
        if strict[q["id"]] == 1:
            continue
        c, _ = extraction_failure_category(q)
        cat_counts[c] += 1
        if len(cat_examples[c]) < 5:
            cat_examples[c].append(q["answer"])
        g = q["answer"]
        ctx = " ".join(s for para in q["sents"] for s in para)
        bp = " ".join(d["text"] for d in bm_by_q[q["id"]]["baseline"]["path"])
        tp = " ".join(d["text"] for d in tf_by_q[q["id"]]["baseline"]["path"])
        if norm(g) in norm(ctx):
            containment["context_norm_sub"] += 1
        if g.lower() in ctx.lower():
            containment["context_raw_sub"] += 1
        if norm(g) in norm(bp):
            containment["bm25_path_norm_sub"] += 1
        if norm(g) in norm(tp):
            containment["tfidf_path_norm_sub"] += 1
        if g.lower() in bp.lower():
            containment["bm25_path_raw_sub"] += 1
        if g.lower() in tp.lower():
            containment["tfidf_path_raw_sub"] += 1

    k_arr = np.array(list(k_size.values()), dtype=float)
    out = {
        "seed": 42,
        "n_questions": len(qs),
        "coverage_counts": {
            "strict_in": n_strict_in,
            "strict_out": len(qs) - n_strict_in,
            "strict_in_frac": n_strict_in / len(qs),
            "exact_string_in": sum(exact_str.values()),
            "exact_string_frac": sum(exact_str.values()) / len(qs),
            "loose_in": n_loose_in,
            "loose_out": len(qs) - n_loose_in,
            "loose_in_frac": n_loose_in / len(qs),
            "partial_token_only": n_partial_only,
            "cross_strict_loose": cross,
        },
        "strict_out_extraction_diagnosis": {
            "n_strict_out": len(qs) - n_strict_in,
            "categories": cat_counts,
            "examples": cat_examples,
            "containment_in_10_context_paragraphs_or_baseline_path": containment,
            "containment_note": "norm_sub 指对文本与答案统一做 common.norm（小写、非字母数字转空格、压缩空白，不去冠词）后判连续子串；raw_sub 指小写原文子串。",
        },
        "candidate_size_K": {
            "min": int(k_arr.min()), "max": int(k_arr.max()),
            "mean": float(k_arr.mean()), "sd": float(k_arr.std()),
        },
        "retrievers": {},
        "mc_power": {
            "overall_n400_p19": mc_power(400, 19),
            "strict_n127_p19": mc_power(127, 19),
        },
    }

    for name in ("bm25", "tfidf"):
        data = json.load(open(os.path.join(RES, f"experiment_{name}.json"), encoding="utf-8"))
        recs = data["records"]
        drop = np.array([r["hops"][0]["h_before"] - r["baseline"]["h"] for r in recs])
        hfull = np.array([r["baseline"]["h"] for r in recs])
        em = np.array([r["baseline"]["em"] for r in recs])
        sf = np.array([r["baseline"]["sf_f1"] for r in recs])
        lK = np.array([logK[r["qid"]] for r in recs])
        st = np.array([strict[r["qid"]] for r in recs])
        ls = np.array([loose[r["qid"]] for r in recs])
        part = ((ls == 1) & (st == 0)).astype(int)

        strata = {}
        for label, mask in [
            ("strict_in", st == 1), ("strict_out", st == 0),
            ("loose_in", ls == 1), ("loose_out", ls == 0),
            ("partial_token_only", part == 1),
        ]:
            strata[label] = {
                "n": int(mask.sum()),
                "n_correct": int(em[mask].sum()),
                "n_wrong": int((1 - em[mask]).sum()),
                "em": float(em[mask].mean()),
                "mean_H": float(hfull[mask].mean()),
                "sd_H": float(hfull[mask].std()),
                "mean_H0": float(np.mean([r["hops"][0]["h_before"] for r, m in zip(recs, mask) if m])),
                "mean_drop": float(drop[mask].mean()),
                "mean_sf_f1": float(sf[mask].mean()),
            }

        d_in, e_in = drop[st == 1], em[st == 1]
        rin, pin = stats.pearsonr(d_in, e_in)
        r_ls, p_ls = stats.pearsonr(drop[ls == 1], em[ls == 1])
        auc_all, auc_p_all, auc_ci_all = auc_and_ci(drop, em)
        _, mw_p_all = stats.mannwhitneyu(drop[em == 1], drop[em == 0], alternative="two-sided")
        strict_out_mask = st == 0
        strict_out_err_or_diff = {
            "n_wrong": int((1 - em[strict_out_mask]).sum()),
            "frac_wrong_in_strict_out": float((1 - em[strict_out_mask]).mean()),
        }

        ndrop = drop / lK
        nh = hfull / lK
        r_nd, p_nd = stats.pearsonr(ndrop, em)
        rs_nd, ps_nd = stats.spearmanr(ndrop, em)
        r_nd_sf, p_nd_sf = stats.pearsonr(ndrop, sf)

        igs = np.array([h["ig"] for r in recs for h in r["hops"]])
        ncs = np.array([a["delta_h"] for r in recs for a in r["ablation"]])
        ig_last, nec_last, ig_nl, nec_nl = [], [], [], []
        for r in recs:
            Lp = len(r["hops"])
            for i, (h, a) in enumerate(zip(r["hops"], r["ablation"])):
                if i == Lp - 1:
                    ig_last.append(h["ig"])
                    nec_last.append(a["delta_h"])
                else:
                    ig_nl.append(h["ig"])
                    nec_nl.append(a["delta_h"])
        ig_nl, nec_nl = np.array(ig_nl), np.array(nec_nl)
        r_nl, p_nl = stats.pearsonr(ig_nl, nec_nl)
        sr_nl, _ = stats.spearmanr(ig_nl, nec_nl)
        last_pos_info = {
            "n_last": len(ig_last),
            "n_total": int(len(igs)),
            "last_frac": len(ig_last) / len(igs),
            "last_max_abs_diff": float(np.max(np.abs(np.array(ig_last) - np.array(nec_last)))),
            "last_eq_1e6_n": int(sum(abs(x - y) < 1e-6 for x, y in zip(ig_last, nec_last))),
            "nonlast_n": int(len(ig_nl)),
            "nonlast_eq_1e6_n": int((np.abs(ig_nl - nec_nl) < 1e-6).sum()),
            "nonlast_pearson_r": float(r_nl),
            "nonlast_pearson_p": float(p_nl),
            "nonlast_spearman_r": float(sr_nl),
            "nonlast_mad": float(np.mean(np.abs(ig_nl - nec_nl))),
            "nonlast_strict_opp_n": int((ig_nl * nec_nl < 0).sum()),
            "nonlast_strict_opp_frac": float((ig_nl * nec_nl < 0).mean()),
        }
        sig_opp_strict = int((igs * ncs < 0).sum())
        sig_opp_sign_fn = int((np.sign(igs) != np.sign(ncs)).sum())
        zero_nec_nonzero_ig = int(((ncs == 0) & (igs != 0)).sum())
        zero_ig_nonzero_nec = int(((igs == 0) & (ncs != 0)).sum())

        # pooled redundancy for baseline directly from hops; for improved recompute hop_analysis
        red_b_cnt = int(sum(1 for h in igs if abs(h) < 1e-6))
        red_i_cnt, red_i_tot = 0, 0
        for r in recs:
            q = qmap[r["qid"]]
            full_nodes, sp = build_nodes_and_entities(q)
            p = [(d["title"], d["sid"]) for d in r["improved"]["path"]]
            hh = hop_analysis(q["question"], full_nodes, sp, p)
            for x in hh:
                red_i_tot += 1
                if abs(x["ig"]) < 1e-6:
                    red_i_cnt += 1

        cases = {}
        for r in recs:
            q = qmap[r["qid"]]
            if ("Wind in the Door" in q["question"]
                    or ("Bürgerbräukeller" in q["question"] and q["answer"] == "Germany")
                    or (q["answer"] == "Carlos Santana" and r["baseline"]["pred"] == "Santana")
                    or "Tysons Galleria" in q["question"]
                    or "stage name Aladin" in q["question"]):
                _, sp = build_nodes_and_entities(q)
                cp = case_profile(q, r, sp)
                cp["strict_cov"] = strict[q["id"]]
                cp["loose_cov"] = loose[q["id"]]
                if name == "bm25" and "Bürgerbräukeller" in q["question"]:
                    dist, _ = reader_distribution(q["question"],
                                                  build_nodes_and_entities(q)[0],
                                                  sp, [(d["title"], d["sid"]) for d in r["baseline"]["path"]])
                    cp["p_munich"] = float(dist["Munich"])
                    cp["p_germany"] = float(dist["Germany"])
                    cp["idx_munich"] = sp.index("Munich")
                    cp["idx_germany"] = sp.index("Germany")
                cases[q["question"][:45]] = cp

        out["retrievers"][name] = {
            "summary_frac_edges_critical_macro": data["summary"]["frac_edges_critical"],
            "strata": strata,
            "strict_in_corr": {
                "r": float(rin), "p": float(pin), "ci_fisher": fisher_ci(rin, len(d_in)),
                "ci_boot": strat_boot_ci(d_in, e_in),
            },
            "strict_out_em": strict_out_err_or_diff,
            "strict1_loose0_cell": {
                "n": int(sum(r["qid"] in qid_strict1_loose0 for r in recs)),
                "n_correct": int(sum(r["baseline"]["em"] for r in recs if r["qid"] in qid_strict1_loose0)),
                "examples": [(r["answer"], r["baseline"]["pred"]) for r in recs if r["qid"] in qid_strict1_loose0],
            },
            "high_low_drop_overall": high_low_stats(drop, em),
            "high_low_drop_strict_in": high_low_stats(d_in, e_in),
            "auc_overall": {"auc": auc_all, "mannwhitney_p": float(auc_p_all), "ci_boot": auc_ci_all},
            "mannwhitney_p_overall": float(mw_p_all),
            "loose_in_corr": {"r": float(r_ls), "p": float(p_ls)},
            "partial_drop_em_given_log2K": dict(zip(("r", "p"), partial_r(drop, em, [lK]))),
            "partial_drop_em_given_log2K_and_strict": dict(zip(("r", "p"), partial_r(drop, em, [lK, st]))),
            "partial_drop_em_given_strict": dict(zip(("r", "p"), partial_r(drop, em, [st]))),
            "prior_log2K": {
                "min": float(lK.min()), "max": float(lK.max()),
                "mean": float(lK.mean()), "sd": float(lK.std()),
                "r_drop_log2K": float(np.corrcoef(drop, lK)[0, 1]),
                "r_log2K_em": float(np.corrcoef(lK, em)[0, 1]),
            },
            "normalized_drop_vs_em": {
                "r": float(r_nd), "p": float(p_nd), "ci_fisher": fisher_ci(r_nd, len(drop)),
                "spearman_r": float(rs_nd), "spearman_p": float(ps_nd),
            },
            "normalized_H_vs_em": dict(zip(("r", "p"), stats.pearsonr(nh, em))),
            "normalized_drop_vs_sf1": {"r": float(r_nd_sf), "p": float(p_nd_sf)},
            "ablation_counts": {
                "n_units": int(len(igs)),
                "nec_pos": int((ncs > 0).sum()),
                "nec_neg": int((ncs < 0).sum()),
                "nec_zero": int((ncs == 0).sum()),
                "nec_pos_pooled_frac": float((ncs > 0).mean()),
            },
            "last_position_decomposition": last_pos_info,
            "sign_opposite": {
                "strict_product_lt0_n": sig_opp_strict,
                "strict_frac": sig_opp_strict / len(igs),
                "sign_fn_diff_n": sig_opp_sign_fn,
                "sign_fn_diff_frac": sig_opp_sign_fn / len(igs),
                "zero_nec_with_nonzero_ig_n": zero_nec_nonzero_ig,
                "zero_ig_with_nonzero_nec_n": zero_ig_nonzero_nec,
            },
            "redundancy": {
                "baseline_pooled_n": red_b_cnt,
                "baseline_pooled_tot": int(len(igs)),
                "baseline_pooled_frac": red_b_cnt / len(igs),
                "baseline_macro_frac": data["summary"]["baseline"]["redundancy"],
                "improved_pooled_n": red_i_cnt,
                "improved_pooled_tot": red_i_tot,
                "improved_pooled_frac": red_i_cnt / red_i_tot,
                "improved_macro_frac": data["summary"]["improved"]["redundancy"],
            },
            "path_and_tokens": {
                k: {
                    "path_len_mean": float(np.mean([r[k]["path_len"] for r in recs])),
                    "path_len_dist": {str(v): int(sum(r[k]["path_len"] == v for r in recs)) for v in (1, 2, 3)},
                    "tokens_mean": float(np.mean([r[k]["tokens"] for r in recs])),
                } for k in ("baseline", "improved")
            },
            "hop_means": {
                str(hop): {
                    "n": sum(1 for r in recs for h in r["hops"] if h["hop"] == hop),
                    "mean": float(np.mean([h["ig"] for r in recs for h in r["hops"] if h["hop"] == hop])),
                } for hop in (1, 2, 3)
            },
            "mean_ig_pooled": float(igs.mean()),
            "mean_nec_pooled": float(ncs.mean()),
            "c1_max_dev": float(max(abs(sum(h["ig"] for h in r["hops"])
                                        - (r["hops"][0]["h_before"] - r["hops"][-1]["h_after"]))
                                     for r in recs)),
            "c2_r": float(np.corrcoef(igs, ncs)[0, 1]),
            "c2_mad": float(np.mean(np.abs(igs - ncs))),
            "c2_eq_frac": float(np.mean(np.abs(igs - ncs) < 1e-6)),
        }
        if name == "bm25":
            out["bm25_cases"] = cases

    path = os.path.join(RES, "coverage_and_prior_audit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved ->", path)
    print("Coverage counts:", json.dumps(out["coverage_counts"], ensure_ascii=False))
    for name in ("bm25", "tfidf"):
        d = out["retrievers"][name]
        print(name, "strict_in_corr:", d["strict_in_corr"])
        print(name, "ndrop vs em:", d["normalized_drop_vs_em"]["r"], "p=", d["normalized_drop_vs_em"]["p"],
              "ndrop vs sf1:", d["normalized_drop_vs_sf1"])
        print(name, "sign_opp:", d["sign_opposite"])
        print(name, "redundancy:", d["redundancy"])
        print(name, "ablation:", d["ablation_counts"])
    print("MC power overall r=0.1/0.14/0.2/0.3:",
          {k: round(v["mc_power"], 4) for k, v in out["mc_power"]["overall_n400_p19"]["by_target"].items()})
    print("MC power strict127 r=0.1/0.14/0.2/0.3:",
          {k: round(v["mc_power"], 4) for k, v in out["mc_power"]["strict_n127_p19"]["by_target"].items()})


if __name__ == "__main__":
    main()
