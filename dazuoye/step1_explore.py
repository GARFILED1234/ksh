import pandas as pd
import numpy as np

# Load the PNAS supplementary CSV — semicolon-separated!
df = pd.read_csv(r"C:\Users\30484\Downloads\pnas.2420334122.sd01.csv", sep=";")

print("=" * 60)
print("STEP 1: Data Exploration")
print("=" * 60)
print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\n--- Columns ---")
for c in df.columns:
    n = df[c].notna().sum()
    u = df[c].nunique()
    print(f"  {c}: dtype={df[c].dtype}, non-null={n}, unique={u}")

print("\n--- First 3 rows ---")
print(df.head(3).to_string())

print("\n--- Describe (numeric, key fields) ---")
key_cols = ["indegree", "outdegree", "popularity", "betweenness", "eigen", "closeness",
            "decile_centrality", "real_decile_centralidad", "GPA", "female", "class"]
key_cols = [c for c in key_cols if c in df.columns]
print(df[key_cols].describe().to_string())

print("\n--- Missing values ---")
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) > 0:
    print(missing.to_string())
else:
    print("  No missing values!")

print("\n--- Class distribution ---")
if "class" in df.columns:
    print(df["class"].value_counts().to_string())

print("\nDone!")
