"""Generate the key figures for the report from real experiment results."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

bm = json.load(open(os.path.join(RES, "experiment_bm25.json"), encoding="utf-8"))
tf = json.load(open(os.path.join(RES, "experiment_tfidf.json"), encoding="utf-8"))

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# ---------- Figure 1: baseline vs improved on BM25 and TF-IDF ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
metrics = ["EM", "F1", "SF-F1"]
for ax, data, title in zip(axes, [bm, tf], ["BM25 检索", "TF-IDF 检索"]):
    b = data["summary"]["baseline"]
    i = data["summary"]["improved"]
    bv = [b["em"], b["f1"], b["sf_f1"]]
    iv = [i["em"], i["f1"], i["sf_f1"]]
    x = np.arange(len(metrics))
    ax.bar(x - 0.18, bv, 0.36, label="BM25 排序基线", color=COLORS[0])
    ax.bar(x + 0.18, iv, 0.36, label="信息增益重排序", color=COLORS[1])
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_title(title); ax.set_ylabel("得分")
    ax.set_ylim(0, max(bv + iv) * 1.25)
    ax.legend(fontsize=8)
    for xi, v in zip(x - 0.18, bv): ax.text(xi, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x + 0.18, iv): ax.text(xi, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
fig.suptitle("基线排序与信息增益重排序的对照", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_compare.png"), dpi=160)
plt.close(fig)

# ---------- Figure 2: per-hop information gain decay ----------
recs = bm["records"]
by_hop = {}
for r in recs:
    for h in r["hops"]:
        by_hop.setdefault(h["hop"], []).append(h["ig"])
hops = sorted(by_hop)
means = [np.mean(by_hop[h]) for h in hops]
meds = [np.median(by_hop[h]) for h in hops]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(hops, means, "o-", color=COLORS[0], label="平均信息增益")
ax.plot(hops, meds, "s--", color=COLORS[3], label="中位信息增益")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("跳数 t"); ax.set_ylabel("IG_t (bits)")
ax.set_title("逐跳信息增益随证据跳数递减")
ax.set_xticks(hops); ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_hop_ig.png"), dpi=160)
plt.close(fig)

# ---------- Figure 3: ablation delta-H distribution (critical vs redundant) ----------
deltas = [a["delta_h"] for r in recs for a in r["ablation"]]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.hist(deltas, bins=40, color=COLORS[2], edgecolor="white")
ax.axvline(0, color="gray", lw=1)
ax.axvline(np.mean(deltas), color=COLORS[3], lw=1.6,
           label=f"均值 = {np.mean(deltas):.3f}")
ax.set_xlabel("删除单条关系后的条件熵变化 ΔH (bits)")
ax.set_ylabel("频次")
ax.set_title(f"逐边删除消融：ΔH>0 为关键证据（占 {np.mean([d>0 for d in deltas])*100:.1f}%）")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_ablation.png"), dpi=160)
plt.close(fig)

# ---------- Figure 4: entropy reduction by IG ranking ----------
labels = ["BM25 基线\n平均条件熵", "IG 重排序\n平均条件熵"]
vals = [bm["summary"]["baseline"]["mean_entropy"], bm["summary"]["improved"]["mean_entropy"]]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
bars = ax.bar(labels, vals, color=[COLORS[0], COLORS[1]], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.3f}", ha="center", fontsize=10)
ax.set_ylabel("平均条件熵 H(A|Q,P) (bits)")
ax.set_title("IG 重排序降低了答案不确定性")
ax.set_ylim(min(vals) - 0.3, max(vals) + 0.3)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_entropy.png"), dpi=160)
plt.close(fig)

print("figures saved to", FIG)
for f in sorted(os.listdir(FIG)):
    print(" -", f)
