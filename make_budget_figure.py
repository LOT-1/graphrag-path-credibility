# -*- coding: utf-8 -*-
"""生成信息预算、失败预算与校准对照三面板灰度图。

数据全部取自 results/deep_analysis.json；输出纯灰度 RGB PNG，
内嵌一致性断言，确保与正文及附表同源。
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIGDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 7.6
plt.rcParams["axes.titlesize"] = 8.2
plt.rcParams["axes.labelsize"] = 7.4
plt.rcParams["xtick.labelsize"] = 7.0
plt.rcParams["ytick.labelsize"] = 7.0
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#000000"
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["text.color"] = "#000000"
plt.rcParams["axes.labelcolor"] = "#000000"
plt.rcParams["xtick.color"] = "#000000"
plt.rcParams["ytick.color"] = "#000000"

D = json.load(open(os.path.join(RES, "deep_analysis.json"), encoding="utf-8"))
assert D["n"] == 400 and D["strict_in"] == 127
BM, TF = D["retrievers"]["bm25"], D["retrievers"]["tfidf"]
for R in (BM, TF):
    assert R["max_recomputed_entropy_err"] == 0.0
    for st in ("baseline", "improved"):
        s = R["summary"][st]
        assert s["n_correct"] + s["n_reachable_wrong"] + s["n_unreachable"] == 400

INK = "#000000"
DARK = "#555555"
MID = "#a6a6a6"
LIGHT = "#e6e6e6"

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.15), dpi=300,
                         gridspec_kw={"width_ratios": [1.25, 1.0, 1.0], "wspace": 0.34})
fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.28)

# (a) 失败预算
ax = axes[0]
rows = [("基线", BM["summary"]["baseline"]), ("重排", BM["summary"]["improved"])]
for i, (name, s) in enumerate(rows):
    a, b, c = s["n_unreachable"], s["n_reachable_wrong"], s["n_correct"]
    ax.barh(i, a, color=DARK, edgecolor=INK, linewidth=0.5, height=0.56)
    ax.barh(i, b, left=a, color=LIGHT, edgecolor=INK, linewidth=0.5, height=0.56, hatch="///")
    ax.barh(i, c, left=a + b, color="white", edgecolor=INK, linewidth=0.5, height=0.56)
    ax.text(a / 2, i, str(a), ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    ax.text(a + b / 2, i, str(b), ha="center", va="center", color=INK, fontsize=7)
    ax.text(a + b + c / 2, i, str(c), ha="center", va="center", color=INK, fontsize=7)
ax.axvline(273, color=INK, linestyle="--", linewidth=0.8)
ax.text(336.5, 1.52, "可达上限 127", ha="center", va="bottom", fontsize=6.6)
ax.set_yticks([0, 1])
ax.set_yticklabels(["基线", "重排"])
ax.set_xlim(0, 400)
ax.set_ylim(-0.55, 1.85)
ax.set_xlabel("题数")
ax.set_title("(a) 400 题失败预算", fontweight="bold", pad=4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) 熵降按可达层拆分
ax = axes[1]
cfg = [("BM25\n基线", BM["summary"]["baseline"]), ("BM25\n重排", BM["summary"]["improved"]),
       ("TF-IDF\n基线", TF["summary"]["baseline"]), ("TF-IDF\n重排", TF["summary"]["improved"])]
xs = list(range(4))
shares = [s["ig_unreachable_share"] * 100 for _, s in cfg]
for i, sh in enumerate(shares):
    ax.bar(i, sh, color=DARK, edgecolor=INK, linewidth=0.5, width=0.62)
    ax.bar(i, 100 - sh, bottom=sh, color=LIGHT, edgecolor=INK, linewidth=0.5, width=0.62, hatch="///")
    ax.text(i, sh / 2, f"{sh:.1f}%", ha="center", va="center", color="white", fontsize=6.5)
    ax.text(i, sh + (100 - sh) / 2, f"{100 - sh:.1f}%", ha="center", va="center", color=INK, fontsize=6.3)
ax.set_xticks(xs)
ax.set_xticklabels([c[0] for c in cfg], fontsize=6.3)
ax.set_ylim(0, 108)
ax.set_ylabel("占总信息增益比例（%）")
ax.set_title("(b) 熵降来自哪一层", fontweight="bold", pad=4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c) 置信度与准确率
ax = axes[2]
labels = ["BM25", "TF-IDF"]
for gi, (tag, R) in enumerate([("BM25", BM), ("TF-IDF", TF)]):
    b, im = R["summary"]["baseline"], R["summary"]["improved"]
    x0 = gi * 2
    vals = [(x0, b["mean_p_top"], DARK), (x0 + 0.72, im["mean_p_top"], MID),
            (x0 + 1.44, b["em"], "white"), (x0 + 2.16, im["em"], "white")]
    for j, (x, v, col) in enumerate(vals):
        ax.bar(x, v, width=0.62, color=col, edgecolor=INK, linewidth=0.5,
               hatch=None if col != "white" else "///")
        ax.text(x, v + (0.020 if j == 3 else 0.004), f"{v:.3f}",
                ha="center", va="bottom", fontsize=5.6)
ax.set_xticks([0.36, 2.36])
ax.set_xticklabels(labels)
ax.set_ylim(0, 0.165)
ax.set_ylabel("比例")
ax.set_title("(c) 最高候选概率与精确匹配", fontweight="bold", pad=4)
ax.text(1.0, -0.30, "深/浅灰：置信度　斜线白：精确匹配",
        transform=ax.transAxes, fontsize=5.9, ha="right", va="top")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# 图例说明放在 (a) 下方
axes[0].text(0.0, -0.40, "深灰：不可达　斜线浅灰：可达但排错　白：答对",
             transform=axes[0].transAxes, fontsize=6.2, ha="left", va="top")

out = os.path.join(FIGDIR, "fig_compact_budget.png")
fig.savefig(out, dpi=300)
plt.close(fig)
im = Image.open(out).convert("RGB")
px = list(im.getdata())
assert all(r == g == b for r, g, b in px), "non-grayscale pixel"
print("SAVED", out, im.size)
