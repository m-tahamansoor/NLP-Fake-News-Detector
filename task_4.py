
import os
import re
import time
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── GPU ───────────────────────────────────────────────────────────────────────
for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_FILE   = "preprocessed_dataset.xlsx"
OUT_DIR     = "task4_outputs"
MAX_VOCAB   = 20000
MAX_SEQ     = 64
EMBED_DIM   = 128
BATCH_SIZE  = 256
EPOCHS      = 3
TEST_SIZE   = 0.2
SEED        = 42
os.makedirs(OUT_DIR, exist_ok=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading data …")
df = pd.read_excel(DATA_FILE, engine="openpyxl")
df = df[["processed_text", "label"]].dropna()
df["processed_text"] = df["processed_text"].astype(str).str.strip()
df = df[df["processed_text"] != ""].reset_index(drop=True)
print(f"  {len(df):,} samples  |  Fake={( df.label==0).sum():,}  Real={(df.label==1).sum():,}")

X = df["processed_text"].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
print(f"  Train={len(X_train):,}  Test={len(X_test):,}")


# ══════════════════════════════════════════════════════════════════════════════
#  TRADITIONAL MODEL — Logistic Regression + TF-IDF
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Training Logistic Regression ──────────────────────────────")
t0 = time.time()

tfidf = TfidfVectorizer(max_features=MAX_VOCAB, ngram_range=(1, 2),
                        sublinear_tf=True, min_df=2)
X_tr_tfidf = tfidf.fit_transform(X_train)
X_te_tfidf = tfidf.transform(X_test)

lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                        multi_class="auto", random_state=SEED, n_jobs=-1)
lr.fit(X_tr_tfidf, y_train)
lr_time = time.time() - t0

y_pred_lr = lr.predict(X_te_tfidf)

lr_metrics = {
    "Accuracy" : accuracy_score(y_test, y_pred_lr),
    "Precision": precision_score(y_test, y_pred_lr, average="weighted"),
    "Recall"   : recall_score(y_test, y_pred_lr,    average="weighted"),
    "F1-score" : f1_score(y_test, y_pred_lr,        average="weighted"),
}
print(f"  Done in {lr_time:.1f}s")
for k, v in lr_metrics.items():
    print(f"  {k:12}: {v:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  DEEP LEARNING MODEL — BiLSTM
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Building BiLSTM tokenizer ─────────────────────────────────")

# Simple integer tokenizer (works for both Urdu + English)
def tokenize(text):
    return re.findall(r"[\u0600-\u06FF\u0750-\u077F]+|[a-zA-Z0-9]+", str(text))

from collections import Counter
freq = Counter(tok for text in X_train for tok in tokenize(text))
word2idx = {"<PAD>": 0, "<UNK>": 1}
for word, _ in freq.most_common(MAX_VOCAB - 2):
    word2idx[word] = len(word2idx)

def encode(texts, max_len=MAX_SEQ):
    out = []
    for text in texts:
        ids = [word2idx.get(t, 1) for t in tokenize(text)][:max_len]
        ids += [0] * (max_len - len(ids))
        out.append(ids)
    return np.array(out, dtype=np.int32)

X_tr_seq = encode(X_train)
X_te_seq = encode(X_test)

# Dataset
def make_ds(X, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype(np.float32)))
    if shuffle: ds = ds.shuffle(10000, seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(X_tr_seq, y_train, shuffle=True)
test_ds  = make_ds(X_te_seq, y_test)

# BiLSTM model
def build_bilstm(vocab_size, embed_dim, max_seq):
    inp  = keras.Input(shape=(max_seq,), dtype="int32")
    x    = layers.Embedding(vocab_size, embed_dim, mask_zero=True)(inp)
    x    = layers.SpatialDropout1D(0.2)(x)
    x    = layers.Bidirectional(layers.LSTM(128, return_sequences=True,
                                            dropout=0.2, recurrent_dropout=0.1))(x)
    x    = layers.Bidirectional(layers.LSTM(64,  dropout=0.2))(x)
    x    = layers.Dense(128, activation="relu")(x)
    x    = layers.Dropout(0.3)(x)
    out  = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)

print("\n── Training BiLSTM ───────────────────────────────────────────")
t0 = time.time()
bilstm = build_bilstm(len(word2idx), EMBED_DIM, MAX_SEQ)
bilstm.compile(optimizer=keras.optimizers.Adam(1e-3),
               loss="binary_crossentropy", metrics=["accuracy"])
bilstm.summary()

callbacks = [
    keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5, verbose=1),
]
history = bilstm.fit(train_ds, validation_data=test_ds,
                     epochs=EPOCHS, callbacks=callbacks)
bilstm_time = time.time() - t0
print(f"  Done in {bilstm_time:.1f}s")

y_prob_bilstm = bilstm.predict(test_ds, verbose=0).ravel()
y_pred_bilstm = (y_prob_bilstm >= 0.5).astype(int)

bilstm_metrics = {
    "Accuracy" : accuracy_score(y_test, y_pred_bilstm),
    "Precision": precision_score(y_test, y_pred_bilstm, average="weighted"),
    "Recall"   : recall_score(y_test, y_pred_bilstm,    average="weighted"),
    "F1-score" : f1_score(y_test, y_pred_bilstm,        average="weighted"),
}
for k, v in bilstm_metrics.items():
    print(f"  {k:12}: {v:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION TABLES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("  MODEL COMPARISON TABLE")
print("="*62)
comp = pd.DataFrame({
    "Metric"         : list(lr_metrics.keys()),
    "Logistic Reg."  : [f"{v:.4f}" for v in lr_metrics.values()],
    "BiLSTM"         : [f"{v:.4f}" for v in bilstm_metrics.values()],
})
print(comp.to_string(index=False))
print(f"\n  Training time  — LR: {lr_time:.1f}s  |  BiLSTM: {bilstm_time:.1f}s")

print("\n── LR classification report ──")
print(classification_report(y_test, y_pred_lr, target_names=["Fake","Real"]))
print("── BiLSTM classification report ──")
print(classification_report(y_test, y_pred_bilstm, target_names=["Fake","Real"]))


# ══════════════════════════════════════════════════════════════════════════════
#  CONFUSION MATRICES
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, y_pred, title in zip(
    axes,
    [y_pred_lr, y_pred_bilstm],
    ["Logistic Regression", "BiLSTM"]
):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Fake","Real"], yticklabels=["Fake","Real"])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "confusion_matrices.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nConfusion matrix saved → {cm_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING GRAPHS (BiLSTM)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric, title in zip(
    axes,
    [("accuracy","val_accuracy"), ("loss","val_loss")],
    ["Accuracy", "Loss"]
):
    tr_key, va_key = metric
    ax.plot(history.history[tr_key], label="Train",    marker="o")
    ax.plot(history.history[va_key], label="Validation", marker="s")
    ax.set_title(f"BiLSTM — {title}", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel(title)
    ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
graph_path = os.path.join(OUT_DIR, "bilstm_training.png")
plt.savefig(graph_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Training graph saved  → {graph_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  BAR CHART — model comparison
# ══════════════════════════════════════════════════════════════════════════════
metrics_list = list(lr_metrics.keys())
lr_vals      = list(lr_metrics.values())
bl_vals      = list(bilstm_metrics.values())
x = np.arange(len(metrics_list)); w = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w/2, lr_vals, w, label="Logistic Regression", color="#4C72B0")
ax.bar(x + w/2, bl_vals, w, label="BiLSTM",              color="#DD8452")
ax.set_xticks(x); ax.set_xticklabels(metrics_list)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3)
for i, (lv, bv) in enumerate(zip(lr_vals, bl_vals)):
    ax.text(i - w/2, lv + 0.01, f"{lv:.3f}", ha="center", fontsize=9)
    ax.text(i + w/2, bv + 0.01, f"{bv:.3f}", ha="center", fontsize=9)
plt.tight_layout()
bar_path = os.path.join(OUT_DIR, "model_comparison.png")
plt.savefig(bar_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Comparison chart saved → {bar_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION EXAMPLES
# ══════════════════════════════════════════════════════════════════════════════
LABEL_MAP = {0: "FAKE", 1: "REAL"}
examples = [
    "government released false report to mislead citizens about economy",
    "scientists confirmed vaccine 95 percent effective clinical trials",
    "حکومت نے نئی اقتصادی پالیسی کا اعلان کیا جس سے ملک ترقی کرے گا",
    "یہ خبر بالکل جھوٹی ہے اور لوگوں کو گمراہ کر رہی ہے",
    "breaking news anonymous sources claim president secretly resigns",
]
print("\n── Prediction examples ───────────────────────────────────────")
lr_preds     = lr.predict(tfidf.transform(examples))
bilstm_input = encode(examples)
bilstm_preds = (bilstm.predict(bilstm_input, verbose=0).ravel() >= 0.5).astype(int)

for i, (text, lp, bp) in enumerate(zip(examples, lr_preds, bilstm_preds), 1):
    print(f"\n  [{i}] {text[:70]}")
    print(f"      LR: {LABEL_MAP[lp]}  |  BiLSTM: {LABEL_MAP[bp]}")

# ── Save models ───────────────────────────────────────────────────────────────
bilstm.save_weights(os.path.join(OUT_DIR, "bilstm.weights.h5"))
with open(os.path.join(OUT_DIR, "lr_tfidf.pkl"), "wb") as f:
    pickle.dump({"lr": lr, "tfidf": tfidf, "word2idx": word2idx}, f)
print(f"\nModels saved → {OUT_DIR}/")
print("="*62)