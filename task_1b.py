import re
import pandas as pd

INPUT_FILE  = "merging_dataset.xlsx"
OUTPUT_FILE = "final_dataset.xlsx"
MAX_IMBALANCE = 0.10   # 10% threshold

# ─── LOAD ─────────────────────────────────────────────────────────────────────
df = pd.read_excel(INPUT_FILE, engine="openpyxl")
print(f"Loaded: {len(df):,} rows")

# ─── CLEAN ────────────────────────────────────────────────────────────────────
df["text"] = df["text"].astype(str).str.strip()
df.replace("", pd.NA, inplace=True)
df.dropna(subset=["text"], inplace=True)
df.drop_duplicates(subset=["text"], inplace=True)

# Remove unnecessary symbols (keep letters, digits, spaces, basic punctuation)
# Preserves Urdu/Arabic Unicode letters too
df["text"] = df["text"].apply(
    lambda t: re.sub(r"[^\w\s\u0600-\u06FF\u0750-\u077F.,!?\"'،؟۔]", " ", t)
)
df["text"] = df["text"].str.replace(r"\s{2,}", " ", regex=True).str.strip()

# Drop any rows that became empty after symbol removal
df.replace("", pd.NA, inplace=True)
df.dropna(subset=["text"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"After cleaning: {len(df):,} rows")

# ─── BALANCE ──────────────────────────────────────────────────────────────────
fake_df = df[df["label"] == 0]
real_df = df[df["label"] == 1]

larger_n  = max(len(fake_df), len(real_df))
smaller_n = min(len(fake_df), len(real_df))
imbalance = (larger_n - smaller_n) / larger_n
print(f"Imbalance before balancing: {imbalance:.1%}")

if imbalance > MAX_IMBALANCE:
    # Undersample the larger class to be at most 110% of the smaller class
    target = int(smaller_n / (1 - MAX_IMBALANCE))   # smaller / 0.90
    target = min(target, larger_n)                   # can't exceed what we have

    if len(fake_df) > len(real_df):
        fake_df = fake_df.sample(n=target, random_state=42)
    else:
        real_df = real_df.sample(n=target, random_state=42)

    df = pd.concat([fake_df, real_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Resampled larger class to {target:,}")

# ─── VOCABULARY SIZE ──────────────────────────────────────────────────────────
vocab = set(word for text in df["text"] for word in text.split())

# ─── SAVE ─────────────────────────────────────────────────────────────────────
df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")

# ─── STATS ────────────────────────────────────────────────────────────────────
fake_n = (df["label"] == 0).sum()
real_n = (df["label"] == 1).sum()
final_imbalance = abs(fake_n - real_n) / max(fake_n, real_n)

print("\n============================================================")
print("              FINAL DATASET STATISTICS                     ")
print("============================================================")
print(f"  Total samples        : {len(df):,}")
print(f"  Fake (label=0)       : {fake_n:,}")
print(f"  Real (label=1)       : {real_n:,}")
print(f"  Class imbalance      : {final_imbalance:.1%}  (target < {MAX_IMBALANCE:.0%})")
print(f"  Vocabulary size      : {len(vocab):,} unique tokens")
print("------------------------------------------------------------")
print("  Breakdown by language & label:")
breakdown = df.groupby(["language", "label"]).size().reset_index(name="count")
breakdown["label"] = breakdown["label"].map({0: "Fake", 1: "Real"})
print(breakdown.to_string(index=False))
print("============================================================")
print(f"  Saved to : {OUTPUT_FILE}")
print("============================================================")