import os
"""Data-driven probe to guide the reader design (no assumptions)."""
import re
import pandas as pd
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "data", "hotpot_dev_distractor.parquet")
df = pd.read_parquet(PATH)

def tolist(x):
    return x.tolist() if hasattr(x, "tolist") else x

def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).strip()

stat = Counter()
n = len(df)
for _, r in df.iterrows():
    ans = norm(r["answer"])
    ctx = r["context"]
    titles = [norm(t) for t in tolist(ctx["title"])]
    sents = [tolist(s) for s in tolist(ctx["sentences"])]
    allsent = " ".join(norm(s) for para in sents for s in para)
    typ = r["type"]
    stat[typ + "_total"] += 1
    if ans in titles:
        stat[typ + "_ans_eq_title"] += 1
    if any(ans in t for t in titles):
        stat[typ + "_ans_in_title"] += 1
    if ans and ans in allsent:
        stat[typ + "_ans_in_sent"] += 1

para_counts = [len(tolist(r["context"]["sentences"])) for _, r in df.iterrows()]
sf_counts = [len(tolist(r["supporting_facts"]["title"])) for _, r in df.iterrows()]

print("n =", n)
for k in sorted(stat):
    print(f"{k:28s} {stat[k]:6d}  ({stat[k]/n*100:.1f}% overall)")
print("\nparagraphs per question: min/median/max =", min(para_counts),
      sorted(para_counts)[len(para_counts)//2], max(para_counts))
print("supporting facts count:  min/median/max =", min(sf_counts),
      sorted(sf_counts)[len(sf_counts)//2], max(sf_counts))
