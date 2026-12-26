# -*- coding: utf-8 -*-
"""精简版（<=8 页）黑白组合图与理论分解数值核验（v2，修正坐标裁切与版面遮挡）。

所有数据直接来自原始实验 JSON、审计 JSON 与官方建库/阅读器代码重算；
图像按正文实际宽度 16 cm（6.3 英寸）设计字号，300 dpi，纯灰度 RGB 输出。
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from scipy import stats
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
RES = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "figures")
sys.path.insert(0, SRC)

from common import load_bridge_questions, build_nodes_and_entities, norm as cnorm
from evaluate import normalize_answer
from reader import reader_distribution
from info_theory import entropy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 8.4
plt.rcParams["axes.labelsize"] = 7.6
plt.rcParams["xtick.labelsize"] = 7.2
plt.rcParams["ytick.labelsize"] = 7.2
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#000000"
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["text.color"] = "#000000"
plt.rcParams["axes.labelcolor"] = "#000000"
plt.rcParams["xtick.color"] = "#000000"
plt.rcParams["ytick.color"] = "#000000"

INK = "#000000"
DARK = "#2B2B2B"
MID = "#6E6E6E"
PALE = "#EFEFEF"


def fisher_ci(r, n):
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return [math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se)]


def save_gray(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    im = Image.open(path)
    arr = np.array(im.convert("RGB"))
    ng = int(np.sum((arr[:, :, 0] != arr[:, :, 1]) | (arr[:, :, 1] != arr[:, :, 2])))
    assert ng == 0, f"{name} has {ng} non-gray pixels before conversion"
    im.convert("L").convert("RGB").save(path)
    arr2 = np.array(Image.open(path))
    ng2 = int(np.sum((arr2[:, :, 0] != arr2[:, :, 1]) | (arr2[:, :, 1] != arr2[:, :, 2])))
    assert ng2 == 0
    print(f"saved {name}: size={im.size}, non-gray={ng2}")


def load_exp(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


bm = load_exp("experiment_bm25.json")
tf = load_exp("experiment_tfidf.json")
audit = json.load(open(os.path.join(RES, "coverage_and_prior_audit.json"), encoding="utf-8"))
sf_analysis = json.load(open(os.path.join(RES, "sf_f1_analysis.json"), encoding="utf-8"))

qs_list = load_bridge_questions(400, 42)
qmap = {q["id"]: q for q in qs_list}


def extract_records(exp):
    H, H0, drops, ems, sfs, strict, loose, igs, necs, lasts = [], [], [], [], [], [], [], [], [], []
    shift_err = 0.0
    nec_def_err = 0.0
    last_id_err = 0.0
    tele_err = 0.0
    for rec in exp["records"]:
        q = qmap[rec["qid"]]
        nodes, sp = build_nodes_and_entities(q)
        sp_norm = {normalize_answer(a) for a in sp}
        ng = normalize_answer(rec["answer"])
        st = int(ng in sp_norm)
        ls = int(any(tok in " ".join(sp).lower() for tok in rec["answer"].lower().split()))
        strict.append(st)
        loose.append(ls)
        h_end = rec["baseline"]["h"]
        dist0, _ = reader_distribution(q["question"], nodes, sp, [])
        h0_actual = entropy(dist0)
        H0.append(h0_actual)
        H.append(h_end)
        drops.append(h0_actual - h_end)
        ems.append(rec["baseline"]["em"])
        sfs.append(rec["baseline"]["sf_f1"])

        path_keys = [(p["title"], p["sid"]) for p in rec["baseline"]["path"]]
        L = len(path_keys)
        hops = rec["hops"]
        abs_list = rec["ablation"]
        assert len(hops) == L and len(abs_list) == L
        tele_err = max(tele_err, abs(sum(h["ig"] for h in hops) - (h0_actual - h_end)))

        _, scores_full = reader_distribution(q["question"], nodes, sp, path_keys)
        qw = set(cnorm(q["question"]).split())
        u_mat = []
        for a in sp:
            at = set(cnorm(a).split())
            row = []
            for pk in path_keys:
                stok = set(cnorm(nodes[pk]["text"]).split())
                rel = len(stok & qw) / (len(stok) + 1e-9) if stok else 0.0
                contain = len(at & stok) / len(at) if at else 0.0
                row.append(contain * (rel + 0.20))
            u_mat.append(row)
        for m in range(L):
            ig = hops[m]["ig"]
            nec = abs_list[m]["delta_h"]
            h_wo = abs_list[m]["h_without"]
            nec_def_err = max(nec_def_err, abs(nec - (h_wo - rec["baseline"]["h"])))
            igs.append(ig)
            necs.append(nec)
            lasts.append(m == L - 1)
            if m == L - 1:
                last_id_err = max(last_id_err, abs(nec - ig))
            _, s_wo = reader_distribution(q["question"], nodes, sp, path_keys[:m] + path_keys[m + 1:])
            for ai, a in enumerate(sp):
                at = set(cnorm(a).split())
                gam = 0.25 if at.issubset(qw) else 1.0
                ds_actual = s_wo[a] - scores_full[a]
                rem = u_mat[ai][m] / (m + 1)
                shift = sum(u_mat[ai][k] / (k * (k + 1)) for k in range(m + 1, L))
                ds_pred = gam * (-rem + shift)
                shift_err = max(shift_err, abs(ds_actual - ds_pred))

    return {
        "H": np.array(H), "H0": np.array(H0), "drop": np.array(drops),
        "em": np.array(ems), "sf": np.array(sfs),
        "strict": np.array(strict), "loose": np.array(loose),
        "ig": np.array(igs), "nec": np.array(necs), "last": np.array(lasts),
        "max_shift_decomp_err": shift_err,
        "max_nec_def_err": nec_def_err,
        "max_last_identity_err": last_id_err,
        "max_telescoping_err": tele_err,
    }


D_BM = extract_records(bm)
D_TF = extract_records(tf)

for D in (D_BM, D_TF):
    assert D["max_shift_decomp_err"] < 1e-11, D["max_shift_decomp_err"]
    assert D["max_nec_def_err"] < 1e-12, D["max_nec_def_err"]
    assert D["max_last_identity_err"] < 1e-12, D["max_last_identity_err"]
    assert D["max_telescoping_err"] < 1e-12, D["max_telescoping_err"]

assert int(D_BM["strict"].sum()) == 127
assert int(D_BM["loose"].sum()) == 273
cross = audit["coverage_counts"]["cross_strict_loose"]
assert (cross["strict1_loose1"], cross["strict1_loose0"], cross["strict0_loose1"], cross["strict0_loose0"]) == (125, 2, 148, 125)

# Non-last summary statistics (both retrievers)
def nonlast_stats(D):
    m = ~D["last"]
    ig, nec = D["ig"][m], D["nec"][m]
    return {
        "n": int(m.sum()),
        "n_equal_1e6": int(np.sum(np.abs(ig - nec) < 1e-6)),
        "n_strict_opp": int(np.sum(ig * nec < 0)),
        "frac_strict_opp": float(np.mean(ig * nec < 0)),
        "pearson_r": float(np.corrcoef(ig, nec)[0, 1]),
    }


mde400 = math.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) / math.sqrt(400 - 3))
mde127 = math.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) / math.sqrt(127 - 3))

theory_check = {
    "bm25": {
        "max_shift_decomp_abs_err": D_BM["max_shift_decomp_err"],
        "max_nec_def_abs_err": D_BM["max_nec_def_err"],
        "max_last_identity_abs_err": D_BM["max_last_identity_err"],
        "max_telescoping_abs_err": D_BM["max_telescoping_err"],
        "nonlast": nonlast_stats(D_BM),
    },
    "tfidf": {
        "max_shift_decomp_abs_err": D_TF["max_shift_decomp_err"],
        "max_nec_def_abs_err": D_TF["max_nec_def_err"],
        "max_last_identity_abs_err": D_TF["max_last_identity_err"],
        "max_telescoping_abs_err": D_TF["max_telescoping_err"],
        "nonlast": nonlast_stats(D_TF),
    },
    "mde80_fisher_z": {"n400": mde400, "n127": mde127},
}
json.dump(theory_check, open(os.path.join(RES, "compact_theory_check.json"), "w", encoding="utf-8"), indent=2)
print("Theory verification:", json.dumps(theory_check, indent=2))


# ------------------------- 图 1：三层可信度概念框架 -------------------------
# 使用等尺度坐标：1 单位 = 0.72 pt（fig 宽 6.3 in = 630 单位，高 1.53 in = 153 单位）
fig = plt.figure(figsize=(6.3, 1.53))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 630)
ax.set_ylim(0, 153)
ax.set_aspect("equal")
ax.axis("off")

b0 = FancyBboxPatch((6, 56), 104, 97, boxstyle="round,pad=1.5,rounding_size=8",
                    linewidth=0.8, edgecolor=INK, facecolor="#F7F7F7")
ax.add_patch(b0)
ax.text(58, 140, "输入", ha="center", va="center", fontsize=8.2, fontweight="bold")
ax.plot([15, 101], [129, 129], color=INK, lw=0.6)
ax.text(58, 94, "问题 $Q$\n10 段候选文本\n评分与建表\n均不用真值", ha="center", va="center", fontsize=6.9, linespacing=1.38)

stages = [
    (131, "① 候选可达层", "候选集 $\\mathcal{A}_Q$（$K_Q$ 个）\n判据：$\\nu(a)=\\nu(a^*)$\n决定 EM 的理论上限\n失效：正则、截断与过滤"),
    (302, "② 证据覆盖层", "路径 $P=(Z_1,\\dots,Z_L)$\n判据：支撑事实 SF-F1\n反映来源与证据吻合度\n失效：捷径句与干扰句"),
    (473, "③ 分布与裁决层", "代理分布 $\\hat p(a\\mid Q,P)$\n判据：交叉熵与校准误差\n决定概率形状与落点\n失效：部分覆盖与平局"),
]
for x0, title, body in stages:
    box = FancyBboxPatch((x0, 56), 150, 97, boxstyle="round,pad=1.5,rounding_size=8",
                         linewidth=0.85, edgecolor=INK, facecolor="#ECECEC")
    ax.add_patch(box)
    ax.text(x0 + 75, 140, title, ha="center", va="center", fontsize=8.1, fontweight="bold")
    ax.plot([x0 + 9, x0 + 141], [129, 129], color=INK, lw=0.6)
    ax.text(x0 + 75, 94, body, ha="center", va="center", fontsize=6.9, linespacing=1.38)

for xa, xb in [(112, 129), (282, 300), (453, 471)]:
    ax.add_patch(FancyArrowPatch((xa, 104), (xb, 104), arrowstyle="-|>", mutation_scale=6.2,
                                 shrinkA=0.1, shrinkB=0.1, lw=0.85, color=INK))

bx0, bw = 131, 492
band = FancyBboxPatch((bx0, 2), bw, 46, boxstyle="round,pad=1.2,rounding_size=6",
                      linewidth=0.8, edgecolor=INK, linestyle="--", facecolor="white")
ax.add_patch(band)
ax.text(bx0 + bw / 2, 39.5, "路径总熵降 $\\Delta H=\\log_2 K_Q-\\hat H(A\\mid Q,P)$ 的三层解释力",
        ha="center", va="center", fontsize=7.5, fontweight="bold")
col_w = bw / 3.0
centers = [bx0 + (i + 0.5) * col_w for i in range(3)]
ax.text(centers[0], 18.5, "近乎失明\n残余熵均值仅差 0.086 bits", ha="center", va="center", fontsize=6.8, linespacing=1.3)
ax.text(centers[1], 18.5, "弱正相关\nBM25 0.191；TF-IDF 0.124", ha="center", va="center", fontsize=6.8, linespacing=1.3)
ax.text(centers[2], 18.5, "只测集中性\n不含 KL 偏差；Fano 只给下界", ha="center", va="center", fontsize=6.8, linespacing=1.3)
for xd in [bx0 + col_w, bx0 + 2 * col_w]:
    ax.plot([xd, xd], [5, 27], color="#888888", lw=0.6, linestyle=":")
save_gray(fig, "fig_compact_concept.png")


# ------------------------- 图 2：候选可达性实证审计 -------------------------
fig = plt.figure(figsize=(6.3, 2.08))

# (a) 2x2 交叉矩阵（纯色填充 + 粗黑边，避免纹理压字与框线交叉）
axa = fig.add_axes([0.10, 0.235, 0.205, 0.625])
c = cross
cells = [
    (0, 1, c["strict1_loose1"], "EM=0.152", "#CFCFCF"),
    (1, 1, c["strict0_loose1"], "EM=0", "#EFEFEF"),
    (0, 0, c["strict1_loose0"], "EM=0", "#FFFFFF"),
    (1, 0, c["strict0_loose0"], "EM=0", "#FFFFFF"),
]
for col, row, n, emt, fc in cells:
    r = Rectangle((col, row), 1, 1, facecolor=fc, edgecolor=INK, linewidth=0.8)
    axa.add_patch(r)
    axa.text(col + 0.5, row + 0.63, f"{n} 题", ha="center", va="center", fontsize=8.6, fontweight="bold")
    axa.text(col + 0.5, row + 0.28, emt, ha="center", va="center", fontsize=7.4)
axa.set_xlim(0, 2)
axa.set_ylim(0, 2)
axa.set_xticks([0.5, 1.5])
axa.set_xticklabels(["严格可达\n(127)", "严格不可达\n(273)"], fontsize=7.3)
axa.set_yticks([0.5, 1.5])
axa.set_yticklabels(["宽松未中\n(127)", "宽松命中\n(273)"], fontsize=7.3)
axa.tick_params(length=0)
for s in axa.spines.values():
    s.set_visible(False)
axa.set_title("(a) 覆盖口径交叉分组", pad=5, fontweight="bold")

# (b) 漏抽归因横向条形图
axb = fig.add_axes([0.455, 0.235, 0.235, 0.625])
diag = audit["strict_out_extraction_diagnosis"]
ncat = diag["n_strict_out"]
cd = diag["categories"]
assert cd["unclassified"] == 0
cats = ["正则未产全串", "前四十截断", "句频>4 过滤", "停用实体表"]
vals = [cd["regex_not_span"], cd["top40_truncation"], cd["max_df_freq_filter"], cd["stop_entity_filter"]]
assert sum(vals) == ncat
cols_fc = ["#BDBDBD", "#D6D6D6", "#E8E8E8", "#F7F7F7"]
hatches = ["//", "..", "xx", ""]
yp = [3, 2, 1, 0]
for y, v, fc, ht in zip(yp, vals, cols_fc, hatches):
    axb.barh(y, v, height=0.62, color=fc, edgecolor=INK, linewidth=0.7, hatch=ht)
    axb.text(v + 4, y, f"{v} ({v/ncat*100:.1f}%)", va="center", ha="left", fontsize=6.8)
axb.set_yticks(yp)
axb.set_yticklabels(cats, fontsize=7.3)
axb.set_xlim(0, 315)
axb.set_xticks([0, 100, 200])
axb.set_xlabel(f"题数（共 {ncat} 题）", fontsize=7.2, labelpad=3)
axb.spines["top"].set_visible(False)
axb.spines["right"].set_visible(False)
axb.grid(axis="x", color="#DDDDDD", linewidth=0.5, linestyle=":")
axb.set_axisbelow(True)
axb.set_title("(b) 严格不可达层互斥漏抽归因", pad=5, fontweight="bold")

# (c) 末端残余熵分组箱线
axc = fig.add_axes([0.815, 0.235, 0.155, 0.625])
H = D_BM["H"]
st = D_BM["strict"]
data = [H[st == 1], H[st == 0]]
bp = axc.boxplot(data, positions=[1, 2], widths=0.5, patch_artist=True, showfliers=False,
                 medianprops=dict(color=INK, linewidth=1.1),
                 whiskerprops=dict(color=INK, linewidth=0.8),
                 capprops=dict(color=INK, linewidth=0.8),
                 boxprops=dict(edgecolor=INK, linewidth=0.8))
bp["boxes"][0].set_facecolor("#D9D9D9")
bp["boxes"][1].set_facecolor("#FFFFFF")
means = [float(np.mean(d)) for d in data]
for i, m in enumerate(means, 1):
    axc.plot(i, m, marker="D", color=INK, markersize=4.2, zorder=5)
axc.text(1, 5.85, "EM=0.150", ha="center", va="center", fontsize=6.7)
axc.text(2, 5.85, "EM=0", ha="center", va="center", fontsize=6.7)
axc.set_xlim(0.42, 2.58)
axc.set_ylim(4.15, 6.02)
axc.set_xticks([1, 2])
axc.set_xticklabels(["可达\n127", "不可达\n273"], fontsize=7.2)
axc.set_yticks([4.5, 5.0, 5.5])
axc.set_ylabel("末端残余熵 (bits)", fontsize=7.1)
axc.spines["top"].set_visible(False)
axc.spines["right"].set_visible(False)
axc.set_title("(c) 残余熵几乎重合", pad=5, fontweight="bold")
save_gray(fig, "fig_compact_coverage.png")


# ------------------------- 图 3：增益、必要性与熵降双分离 -------------------------
# 总高 3.65 in = 262.8 pt：底边 34 pt + 下排 73 pt + 行间距 53 pt + 上排 78 pt + 顶部 24.8 pt
fig = plt.figure(figsize=(6.3, 3.65))
top_bot, top_h = 160.0 / 262.8, 78.0 / 262.8
bot_bot, bot_h = 34.0 / 262.8, 73.0 / 262.8

# (a) IG vs necessity（全范围绘制，不裁切任何点）
ax = fig.add_axes([0.098, top_bot, 0.355, top_h])
ig, nec, last = D_BM["ig"], D_BM["nec"], D_BM["last"]
xmin, xmax = -0.14, 1.26
ymin, ymax = -0.92, 1.80
assert ig.min() > xmin and ig.max() < xmax and nec.min() > ymin and nec.max() < ymax
ax.add_patch(Rectangle((xmin, 0), -xmin, ymax, facecolor="#F2F2F2", edgecolor="none", zorder=0))
ax.add_patch(Rectangle((0, ymin), xmax, -ymin, facecolor="#F2F2F2", edgecolor="none", zorder=0))
ax.axhline(0, color="#666666", lw=0.6, zorder=1)
ax.axvline(0, color="#666666", lw=0.6, zorder=1)
ax.plot([xmin, xmax], [xmin, xmax], color=INK, lw=0.8, linestyle="--", zorder=1)
ax.scatter(ig[~last], nec[~last], s=6, c="#555555", alpha=0.42, edgecolors="none", label="非末位 (797)", zorder=2)
ax.scatter(ig[last], nec[last], s=18, facecolors="white", edgecolors=INK, linewidths=0.65, label="末位 (400)", zorder=3)
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_xticks([-0.2, 0, 0.4, 0.8, 1.2])
ax.set_xlabel("当跳信息增益 IG (bits)", fontsize=7.4, labelpad=2)
ax.set_ylabel("留一必要性 nec (bits)", fontsize=7.5)
ax.set_title("(a) 增益与必要性（BM25，1197 单元）", fontweight="bold", fontsize=8.3, pad=4)
ax.text(0.03, 0.96, "灰底：异号象限\n虚线：$y=x$", transform=ax.transAxes,
        ha="left", va="top", fontsize=6.6, linespacing=1.28)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#777777",
          fontsize=6.9, handletextpad=0.2, borderpad=0.3, labelspacing=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) 森林图
ax = fig.add_axes([0.635, top_bot, 0.345, top_h])
bm_r_overall = float(np.corrcoef(D_BM["drop"], D_BM["em"])[0, 1])
tf_r_overall = float(np.corrcoef(D_TF["drop"], D_TF["em"])[0, 1])
bm_strict_info = audit["retrievers"]["bm25"]["strict_in_corr"]
tf_strict_info = audit["retrievers"]["tfidf"]["strict_in_corr"]
norm_drop = audit["retrievers"]["bm25"]["normalized_drop_vs_em"]
rows_f = [
    ("BM25 全样本", bm_r_overall, fisher_ci(bm_r_overall, 400), True),
    ("BM25 可达层", bm_strict_info["r"], bm_strict_info["ci_fisher"], True),
    ("归一化熵降", norm_drop["r"], norm_drop["ci_fisher"], True),
    ("TF-IDF 全样本", tf_r_overall, fisher_ci(tf_r_overall, 400), False),
    ("TF-IDF 可达层", tf_strict_info["r"], tf_strict_info["ci_fisher"], False),
]
ypos = list(range(len(rows_f) - 1, -1, -1))
for y, (lbl, r, (lo, hi), filled) in zip(ypos, rows_f):
    ax.errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt="o" if filled else "s",
                color=INK, markerfacecolor=INK if filled else "white", markersize=4.2,
                elinewidth=1.1, capsize=2.5, capthick=0.9, zorder=3)
    ax.text(0.165, y, f"{r:.4f}", va="center", ha="left", fontsize=6.8)
ax.axvline(0, color=INK, lw=0.8)
ax.axvline(0.1397, color="#555555", lw=0.8, linestyle="--")
ax.axvline(-0.1397, color="#555555", lw=0.8, linestyle="--")
ax.text(0.165, len(rows_f) - 0.32, "r", ha="left", va="center", fontsize=7.0, fontweight="bold")
ax.set_xlim(-0.33, 0.345)
ax.set_ylim(-0.62, len(rows_f) + 0.05)
ax.set_yticks(ypos)
ax.set_yticklabels([x[0] for x in rows_f], fontsize=7.2)
ax.set_xticks([-0.2, 0, 0.2])
ax.set_xlabel("与 EM 的相关（95% Fisher CI）", fontsize=7.2, labelpad=2)
ax.set_title("(b) 熵降对 EM 的预测力（虚线为 ±0.14）", fontweight="bold", fontsize=8.0, pad=4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c) 熵降 vs SF-F1
ax = fig.add_axes([0.098, bot_bot, 0.355, bot_h])
dr, s1 = D_BM["drop"], D_BM["sf"]
ax.scatter(dr, s1, s=6, c="#666666", alpha=0.40, edgecolors="none")
k, b = np.polyfit(dr, s1, 1)
x_lo, x_hi = float(dr.min()) - 0.04, float(dr.max()) + 0.04
xs = np.linspace(x_lo, x_hi, 100)
ax.plot(xs, k * xs + b, color=INK, lw=1.25, linestyle="-")
ax.set_xlim(x_lo, x_hi)
ax.set_ylim(-0.03, 1.04)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("路径总熵降 $\\Delta H$ (bits)", fontsize=7.5)
ax.set_ylabel("支撑事实 SF-F1", fontsize=7.5)
ax.set_title("(c) 熵降与证据覆盖（BM25，400 题）", fontweight="bold", fontsize=8.3, pad=4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (d) 功效曲线
ax = fig.add_axes([0.635, bot_bot, 0.345, bot_h])
zcrit = stats.norm.ppf(0.975)
r_grid = np.linspace(0, 0.40, 200)
for n, ls, mk, lbl, mde in [(400, "-", "o", "n=400（全样本）", mde400),
                            (127, "--", "s", "n=127（可达层）", mde127)]:
    zr = np.arctanh(np.clip(r_grid, -0.99, 0.99)) * math.sqrt(n - 3)
    pw = stats.norm.cdf(zr - zcrit) + stats.norm.cdf(-zr - zcrit)
    ax.plot(r_grid, pw, color=INK, linestyle=ls, lw=1.15, label=lbl)
    targets = [0.1, 0.14, 0.2, 0.3]
    key = "overall_n400_p19" if n == 400 else "strict_n127_p19"
    mcp = [audit["mc_power"][key]["by_target"][str(t)]["mc_power"] for t in targets]
    ax.scatter(targets, mcp, marker=mk, s=18, facecolors=INK if n == 400 else "white",
               edgecolors=INK, linewidths=0.8, zorder=4)
    ax.plot([mde], [0.8], marker="D", color=INK, markersize=3.5, zorder=5)
    ax.plot([mde, mde], [0, 0.8], color="#777777", lw=0.7, linestyle=":", zorder=1)
ax.axhline(0.8, color="#666666", lw=0.8, linestyle=":")
ax.set_xlim(0, 0.41)
ax.set_ylim(0, 1.06)
ax.set_xticks([0, round(mde400, 3), 0.2, round(mde127, 3), 0.4])
ax.set_xticklabels(["0", "0.14", "0.2", "0.246", "0.4"], fontsize=6.9)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("真实点二列相关 r", fontsize=7.3, labelpad=2)
ax.set_ylabel("检验功效（双尾 α=0.05）", fontsize=7.3)
ax.set_title("(d) 正类仅 19 例时的检验功效", fontweight="bold", fontsize=8.3, pad=4)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#777777",
          fontsize=6.7, handlelength=1.7, borderpad=0.3, labelspacing=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

save_gray(fig, "fig_compact_dissociation.png")


# ------------------------- 图 4：三条典型路径的机制复原 -------------------------
def find_rec(exp, qid):
    for r in exp["records"]:
        if r["qid"] == qid:
            return r
    raise KeyError(qid)


def prefix_stats(rec):
    q = qmap[rec["qid"]]
    nodes, sp = build_nodes_and_entities(q)
    path_keys = [(p["title"], p["sid"]) for p in rec["baseline"]["path"]]
    out = []
    for L in range(len(path_keys) + 1):
        dist, sc = reader_distribution(q["question"], nodes, sp, path_keys[:L])
        h = entropy(dist)
        out.append({"L": L, "H": h, "dist": dist, "scores": sc})
    assert abs(out[-1]["H"] - rec["baseline"]["h"]) < 1e-9
    return out, rec["answer"], rec["baseline"]["pred"]


c1_info = audit["bm25_cases"]["A Wind in the Door is part of a series writte"]
c2_info = audit["bm25_cases"]["Löwenbräu and Bürgerbräukeller are both locat"]
c3_info = audit["bm25_cases"]["Which musician who first became famous in the"]
c1_rec = find_rec(bm, c1_info["qid"])
c2_rec = find_rec(bm, c2_info["qid"])
c3_rec = find_rec(bm, c3_info["qid"])

p1, gold1, pred1 = prefix_stats(c1_rec)
p2, gold2, pred2 = prefix_stats(c2_rec)
p3, gold3, pred3 = prefix_stats(c3_rec)

for stt in p2:
    assert abs(stt["scores"]["Munich"] - stt["scores"]["Germany"]) < 1e-12

fig = plt.figure(figsize=(6.3, 1.82))

# (a)
ax = fig.add_axes([0.075, 0.225, 0.255, 0.645])
Ls = [s["L"] for s in p1]
pg = [s["dist"][gold1] for s in p1]
rival1 = "A Wrinkle"
pr = [s["dist"].get(rival1, 0.0) for s in p1]
ax.plot(Ls, pg, "-o", color=INK, lw=1.25, markersize=3.8, label="真值（输出）")
ax.plot(Ls, pr, "--s", color="#333333", markerfacecolor="white", lw=1.1, markersize=3.8, label="A Wrinkle")
ax.set_xticks(Ls)
ax.set_ylim(0, 0.16)
ax.set_yticks([0, 0.05, 0.10, 0.15])
ax.set_xlabel("证据单元数 L", fontsize=7.4, labelpad=2)
ax.set_ylabel("候选概率 $\\hat p$", fontsize=7.4)
ax.set_title("(a) 案例一：弱优势答对", fontweight="bold", pad=4)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
          fontsize=6.7, handlelength=1.7, borderpad=0.2, labelspacing=0.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b)
ax = fig.add_axes([0.405, 0.225, 0.255, 0.645])
Ls = [s["L"] for s in p2]
pg = [s["dist"]["Germany"] for s in p2]
pm = [s["dist"]["Munich"] for s in p2]
ax.plot(Ls, pm, "-", color=INK, lw=1.2, zorder=1)
ax.scatter(Ls, pm, marker="o", s=34, facecolors="white", edgecolors=INK, linewidths=0.9, zorder=3, label="Munich（输出，索引 0）")
ax.scatter(Ls, pg, marker="s", s=11, facecolors=INK, edgecolors=INK, linewidths=0.6, zorder=4, label="Germany（真值，索引 6）")
ax.set_xticks(Ls)
ax.set_ylim(0, 0.31)
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_xlabel("证据单元数 L", fontsize=7.4, labelpad=2)
ax.set_ylabel("候选概率 $\\hat p$", fontsize=7.4)
ax.set_title("(b) 案例二：精确平局选错", fontweight="bold", pad=4)
ax.text(0.97, 0.04, "两候选概率逐点重合", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=6.6)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
          fontsize=6.5, handlelength=1.2, handletextpad=0.4, borderpad=0.25, labelspacing=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c)
ax = fig.add_axes([0.735, 0.225, 0.245, 0.645])
Ls = [s["L"] for s in p3]
pg = [s["dist"][gold3] for s in p3]
ps = [s["dist"][pred3] for s in p3]
ax.plot(Ls, ps, "-o", color=INK, lw=1.25, markersize=3.8, label="Santana（输出）")
ax.plot(Ls, pg, "--s", color="#333333", markerfacecolor="white", lw=1.1, markersize=3.8, label="Carlos Santana（真值）")
ax.set_xticks(Ls)
ax.set_ylim(0, 0.63)
ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("证据单元数 L", fontsize=7.4, labelpad=2)
ax.set_ylabel("候选概率 $\\hat p$", fontsize=7.4)
ax.set_title("(c) 案例三：部分覆盖竞争", fontweight="bold", pad=4)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
          fontsize=6.5, handlelength=1.7, borderpad=0.25, labelspacing=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

save_gray(fig, "fig_compact_cases.png")

# Export case summary for LaTeX caption cross-checking
case_summary = {
    "c1": {"K": c1_info["K_Q"], "H_full": p1[-1]["H"], "drop": c1_info["drop"], "nH": c1_info["h_norm_resid"],
           "p_gold_end": p1[-1]["dist"][gold1], "p_rival_end": p1[-1]["dist"][rival1], "sf_f1": c1_info["sf_f1"],
           "em": c1_info["em"], "ig1": c1_info["ig"][0], "nec1": c1_info["necessity"][0]},
    "c2": {"K": c2_info["K_Q"], "H_full": p2[-1]["H"], "drop": c2_info["drop"], "nH": c2_info["h_norm_resid"],
           "p_end": p2[-1]["dist"]["Munich"], "s_end": p2[-1]["scores"]["Munich"],
           "s_at_L1": p2[1]["scores"]["Munich"], "em": c2_info["em"], "sf_f1": c2_info["sf_f1"]},
    "c3": {"K": c3_info["K_Q"], "H_full": p3[-1]["H"], "drop": c3_info["drop"], "nH": c3_info["h_norm_resid"],
           "p_pred_end": p3[-1]["dist"][pred3], "p_gold_end": p3[-1]["dist"][gold3],
           "s_pred_end": p3[-1]["scores"][pred3], "s_gold_end": p3[-1]["scores"][gold3],
           "sf_f1": c3_info["sf_f1"], "em": c3_info["em"]},
}
json.dump(case_summary, open(os.path.join(RES, "compact_case_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("Case summary:", json.dumps(case_summary, ensure_ascii=False, indent=2))
print("ALL COMPACT FIGURES GENERATED (v2).")
