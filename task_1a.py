import os
import pandas as pd

# ─── CONFIG ───────────────────────────────────────────────────────────────────
FILES = [
    {"path": "dataset/urdu/urdu_fake.xlsx",      "label": 0, "lang": "urdu"},
    {"path": "dataset/urdu/urdu_real.xlsx",       "label": 1, "lang": "urdu"},
    {"path": "dataset/english/english_fake.csv",  "label": 0, "lang": "english"},
    {"path": "dataset/english/english_real.csv",  "label": 1, "lang": "english"},
]
# label: 0 = Fake | 1 = Real

OUTPUT_FILE = "final_dataset.xlsx"

# If your files use a different column name, list all candidates here.
# The loader will pick the first one it finds.
TEXT_COLUMN_CANDIDATES = ["text", "Text", "content", "Content", "news", "News", "article"]
# ──────────────────────────────────────────────────────────────────────────────


def detect_text_column(columns: list, candidates: list) -> str:
    """Return the first candidate column that exists, else raise a clear error."""
    for col in candidates:
        if col in columns:
            return col
    raise ValueError(
        f"No text column found. Available columns: {columns}\n"
        f"Add the correct name to TEXT_COLUMN_CANDIDATES."
    )


def read_csv_safe(path: str) -> pd.DataFrame:
    """Read CSV with encoding fallback (handles Urdu/Arabic/UTF-8-BOM files)."""
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} with any supported encoding.")


def load_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = read_csv_safe(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    text_col = detect_text_column(list(df.columns), TEXT_COLUMN_CANDIDATES)
    return df[[text_col]].rename(columns={text_col: "text"})


# ─── LOAD ─────────────────────────────────────────────────────────────────────
all_dfs = []

for item in FILES:
    if not os.path.exists(item["path"]):
        print(f"[SKIP]  File not found : {item['path']}")
        continue
    try:
        df = load_file(item["path"])
        df["label"]    = item["label"]
        df["language"] = item["lang"]
        all_dfs.append(df)
        print(f"[OK]    {len(df):>6} rows  ->  {item['path']}")
    except Exception as e:
        print(f"[ERROR] {item['path']} : {e}")

if not all_dfs:
    raise RuntimeError("No files were loaded. Check your paths and column names.")

final_df = pd.concat(all_dfs, ignore_index=True)

# ─── CLEAN ────────────────────────────────────────────────────────────────────
total_raw = len(final_df)

final_df["text"] = final_df["text"].astype(str).str.strip()
final_df.replace("", pd.NA, inplace=True)          # treat empty strings as NaN

before_dedup = len(final_df)
final_df.drop_duplicates(subset=["text"], inplace=True)
final_df.dropna(subset=["text"], inplace=True)

total_clean = len(final_df)
final_df.reset_index(drop=True, inplace=True)

# ─── SAVE (single, correct save) ──────────────────────────────────────────────
final_df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")

# ─── STATS ────────────────────────────────────────────────────────────────────
print("\n============================================================")
print("                   DATASET STATISTICS                      ")
print("============================================================")
print(f"  Raw rows loaded      : {total_raw:,}")
print(f"  Removed (null/empty) : {total_raw - before_dedup:,}")
print(f"  Removed (duplicates) : {before_dedup - total_clean:,}")
print(f"  Final rows           : {total_clean:,}")
print("------------------------------------------------------------")
print(f"  Fake (label=0)       : {(final_df['label'] == 0).sum():,}")
print(f"  Real (label=1)       : {(final_df['label'] == 1).sum():,}")
print("------------------------------------------------------------")
print("  Breakdown by language & label:")
breakdown = (
    final_df.groupby(["language", "label"])
    .size()
    .reset_index(name="count")
)
breakdown["label"] = breakdown["label"].map({0: "Fake", 1: "Real"})
print(breakdown.to_string(index=False))
print("============================================================")
print(f"  Saved to : {OUTPUT_FILE}")
print("============================================================")