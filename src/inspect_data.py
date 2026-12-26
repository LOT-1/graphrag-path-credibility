import os
"""Inspect the real schema and a few samples of the downloaded HotpotQA dev set."""
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "data", "hotpot_dev_distractor.parquet")

df = pd.read_parquet(PATH)
print("shape:", df.shape)
print("columns:", list(df.columns))
print("dtypes:")
print(df.dtypes)

row = df.iloc[0]
print("\n=== column values of row 0 ===")
for col in df.columns:
    v = row[col]
    if hasattr(v, "tolist"):
        v = v.tolist()
    s = str(v)
    print(f"\n[{col}] ({type(v).__name__}): {s[:900]}")

print("\n=== type/level distribution ===")
print(df["type"].value_counts().to_string() if "type" in df else "no type col")
print(df["level"].value_counts().to_string() if "level" in df else "no level col")
