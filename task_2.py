import re
import time
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ─── STOPWORDS ────────────────────────────────────────────────────────────────
EN_STOPS = set(stopwords.words("english"))

# Common Urdu stopwords
UR_STOPS = {
    "کا","کی","کے","میں","ہے","سے","کو","نے","پر","ہی","تو","بھی",
    "یہ","وہ","اور","ایک","لیے","ہوں","تھا","تھی","تھے","ہوا","ہوئی",
    "ہوئے","جو","کہ","اس","ان","مگر","لیکن","یا","جب","تب","اب","پھر",
    "ہم","آپ","مجھ","تم","وہاں","یہاں","کیا","نہیں","ہاں","بس","تک",
}

# ─── REGEX PATTERNS (compiled once) ───────────────────────────────────────────
RE_URL      = re.compile(r"https?://\S+|www\.\S+")
RE_HASHTAG  = re.compile(r"#(\w+)")          # keep the word, drop #
RE_MENTION  = re.compile(r"@\w+")
RE_EMOJI    = re.compile(
    "[\U00010000-\U0010FFFF"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F9FF"
    "\u2600-\u26FF\u2700-\u27BF]+",
    flags=re.UNICODE,
)
RE_PUNCT_EN = re.compile(r"[^\w\s\u0600-\u06FF]")   # strip punct, keep Urdu
RE_SPACES   = re.compile(r"\s{2,}")
RE_REPEAT   = re.compile(r"(.)\1{2,}")               # yessss → yes (max 1 repeat)


def normalize_repeated(text: str) -> str:
    """yessss→yes, hahaha→ha  (collapse 3+ repeats to 1)"""
    return RE_REPEAT.sub(r"\1", text)


def preprocess(text: str, lang: str) -> str:
    # 1. Lowercase (English only — Urdu has no case)
    if lang == "english":
        text = text.lower()

    # 2. URL removal
    text = RE_URL.sub(" ", text)

    # 3. Hashtag handling — keep the word
    text = RE_HASHTAG.sub(r"\1", text)

    # 4. Mention removal
    text = RE_MENTION.sub(" ", text)

    # 5. Emoji removal
    text = RE_EMOJI.sub(" ", text)

    # 6. Normalization — collapse repeated chars (yesss → yes)
    text = normalize_repeated(text)

    # 7. Punctuation removal
    text = RE_PUNCT_EN.sub(" ", text)
    text = RE_SPACES.sub(" ", text).strip()

    # 8. Tokenization
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    # 9. Stopword removal
    stops = UR_STOPS if lang == "urdu" else EN_STOPS
    tokens = [t for t in tokens if t not in stops and len(t) > 1]

    return " ".join(tokens)


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    INPUT_FILE  = "final_dataset.xlsx"
    OUTPUT_FILE = "preprocessed_dataset.xlsx"

    df = pd.read_excel(INPUT_FILE, engine="openpyxl")
    print(f"Loaded: {len(df):,} rows")

    # Benchmark on 1000 samples
    sample = df.head(1000).copy()
    t0 = time.time()
    sample["processed_text"] = sample.apply(
        lambda r: preprocess(str(r["text"]), r["language"]), axis=1
    )
    elapsed = time.time() - t0
    print(f"1,000 samples processed in {elapsed:.2f}s  ({'PASS' if elapsed < 120 else 'FAIL'} < 2 min)")

    # Process full dataset
    t1 = time.time()
    df["processed_text"] = df.apply(
        lambda r: preprocess(str(r["text"]), r["language"]), axis=1
    )
    print(f"Full dataset ({len(df):,} rows) processed in {time.time()-t1:.1f}s")

    # Drop rows that became empty after preprocessing
    before = len(df)
    df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)
    print(f"Dropped {before - len(df)} empty rows after preprocessing")

    df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")

    # ── Quick preview ─────────────────────────────────────────────────────────
    print("\n── Sample output (3 rows) ──────────────────────────────────")
    for _, row in df.head(3).iterrows():
        print(f"  [{row['language']:7}] BEFORE: {str(row['text'])[:80]}")
        print(f"           AFTER : {str(row['processed_text'])[:80]}\n")

    print(f"Saved to: {OUTPUT_FILE}")
