import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import pickle, os, re, time

# ── GPU setup ────────────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for g in gpus: tf.config.experimental.set_memory_growth(g, True)
    print(f"GPU: {gpus[0].name}")
else:
    print("Running on CPU")

# ── CONFIG ───────────────────────────────────────────────────────────────────
EMBED_DIM      = 256
CHAR_EMBED_DIM = 64
MAX_CHAR_LEN   = 15    # reduced for speed
MAX_SEQ_LEN    = 64    # most news sentences fit in 64 tokens
NUM_HEADS      = 4
FF_DIM         = 256   # halved: faster per step
VOCAB_SIZE     = 20000 # covers 99%+ of corpus
BATCH_SIZE     = 128   # larger = fewer steps per epoch
EPOCHS         = 3
DATA_FILE      = "preprocessed_dataset.xlsx"
MODEL_DIR      = "embedding_model"
WEIGHTS_FILE   = f"{MODEL_DIR}/model.weights.h5"   # Keras 3 requires .weights.h5

# ── TOKENIZER ────────────────────────────────────────────────────────────────
class MultilingualTokenizer:
    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab_size = vocab_size
        self.word2idx   = {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3}
        self.char2idx   = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word   = {}
        self.fitted     = False

    def _tokenize(self, text):
        return re.findall(r"[\u0600-\u06FF\u0750-\u077F]+|[a-zA-Z0-9]+", str(text).strip())

    def fit(self, texts):
        from collections import Counter
        word_freq = Counter()
        char_set  = set()
        for t in texts:
            tokens = self._tokenize(t)
            word_freq.update(tokens)
            for tok in tokens:
                char_set.update(tok)
        for word, _ in word_freq.most_common(self.vocab_size - 4):
            self.word2idx[word] = len(self.word2idx)
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        for ch in sorted(char_set):
            if ch not in self.char2idx:
                self.char2idx[ch] = len(self.char2idx)
        self.fitted = True
        print(f"Vocab: {len(self.word2idx):,} words | {len(self.char2idx):,} chars")

    def encode_words(self, text, max_len=MAX_SEQ_LEN):
        ids = [self.word2idx.get(t, 1) for t in self._tokenize(text)[:max_len]]
        return ids + [0] * (max_len - len(ids))

    def encode_chars(self, text, max_seq=MAX_SEQ_LEN, max_char=MAX_CHAR_LEN):
        tokens = self._tokenize(text)[:max_seq]
        result = []
        for tok in tokens:
            cids = [self.char2idx.get(c, 1) for c in tok[:max_char]]
            cids += [0] * (max_char - len(cids))
            result.append(cids)
        while len(result) < max_seq:
            result.append([0] * max_char)
        return result


# ── MODEL LAYERS ─────────────────────────────────────────────────────────────
class CharCNNEncoder(layers.Layer):
    """Character-level CNN — produces per-token contextual vector."""
    def __init__(self, char_vocab, char_embed_dim, out_dim, **kw):
        super().__init__(**kw)
        self.embed = layers.Embedding(char_vocab, char_embed_dim, mask_zero=True)
        self.conv3 = layers.Conv1D(out_dim // 2, 3, activation="relu", padding="same")
        self.conv5 = layers.Conv1D(out_dim // 2, 5, activation="relu", padding="same")
        self.pool  = layers.GlobalMaxPooling1D()
        self.proj  = layers.Dense(out_dim)

    def call(self, x):
        B, S, C = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        x_flat  = tf.reshape(x, [B * S, C])
        emb     = self.embed(x_flat)
        feat    = tf.concat([self.pool(self.conv3(emb)), self.pool(self.conv5(emb))], axis=-1)
        return self.proj(tf.reshape(feat, [B, S, -1]))


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, **kw):
        super().__init__(**kw)
        self.attn  = layers.MultiHeadAttention(num_heads=num_heads,
                                               key_dim=embed_dim // num_heads,
                                               dropout=0.1)
        self.ff1   = layers.Dense(ff_dim, activation="gelu")
        self.ff2   = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.drop  = layers.Dropout(0.1)

    def call(self, x, training=False):
        attn_out, weights = self.attn(x, x, x, return_attention_scores=True, training=training)
        x = self.norm1(x + self.drop(attn_out, training=training))
        x = self.norm2(x + self.drop(self.ff2(self.ff1(x)), training=training))
        return x, weights


# ── HYBRID MODEL ─────────────────────────────────────────────────────────────
class HybridContextualEmbedding(keras.Model):
    """
    Architecture:
      Word embedding + CharCNN  →  gated fusion  →  positional encoding
      → TransformerBlock x2  →  attention-weighted pooling  → sentence vector
      → classifier head
    Embedding dim: 256 (≤ 512). Supports multilingual + variable length.
    """
    def __init__(self, vocab_size, char_vocab, embed_dim=EMBED_DIM,
                 char_embed_dim=CHAR_EMBED_DIM, num_heads=NUM_HEADS,
                 ff_dim=FF_DIM, max_seq=MAX_SEQ_LEN, **kw):
        super().__init__(**kw)
        self.embed_dim  = embed_dim
        self.max_seq    = max_seq
        self.word_embed = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.char_enc   = CharCNNEncoder(char_vocab, char_embed_dim, embed_dim)
        self.fusion     = layers.Dense(embed_dim, activation="sigmoid")
        self.pos_embed  = layers.Embedding(max_seq, embed_dim)
        self.tb1        = TransformerBlock(embed_dim, num_heads, ff_dim)
        self.tb2        = TransformerBlock(embed_dim, num_heads, ff_dim)
        self.pool_attn  = layers.Dense(1)
        self.classifier = keras.Sequential([
            layers.Dense(128, activation="gelu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid")
        ])

    def encode(self, word_ids, char_ids, training=False):
        w    = self.word_embed(word_ids)
        c    = self.char_enc(char_ids)
        gate = self.fusion(tf.concat([w, c], axis=-1))
        x    = gate * w + (1 - gate) * c                          # gated fusion
        x    = x + self.pos_embed(tf.range(self.max_seq))         # positional
        x, attn1 = self.tb1(x, training=training)
        x, attn2 = self.tb2(x, training=training)
        # Attention-weighted pooling
        mask    = tf.cast(word_ids != 0, tf.float32)
        scores  = tf.squeeze(self.pool_attn(x), -1)
        scores  = scores * mask + (1 - mask) * -1e9
        weights = tf.nn.softmax(scores, axis=-1)
        sent    = tf.reduce_sum(x * tf.expand_dims(weights, -1), axis=1)
        return x, sent, (attn1, attn2)

    def call(self, inputs, training=False):
        word_ids, char_ids = inputs
        _, sent, _ = self.encode(word_ids, char_ids, training)
        return self.classifier(sent)


# ── DATA PIPELINE ─────────────────────────────────────────────────────────────
def encode_batch(tokenizer, texts):
    """Vectorized encoding — avoids slow Python loops in apply()."""
    n = len(texts)
    word_ids = np.zeros((n, MAX_SEQ_LEN), dtype=np.int32)
    char_ids = np.zeros((n, MAX_SEQ_LEN, MAX_CHAR_LEN), dtype=np.int32)
    for i, text in enumerate(texts):
        tokens = tokenizer._tokenize(text)[:MAX_SEQ_LEN]
        for j, tok in enumerate(tokens):
            word_ids[i, j] = tokenizer.word2idx.get(tok, 1)
            for k, ch in enumerate(tok[:MAX_CHAR_LEN]):
                char_ids[i, j, k] = tokenizer.char2idx.get(ch, 1)
    return word_ids, char_ids


def build_dataset(tokenizer, df, batch_size=BATCH_SIZE):
    texts  = df["processed_text"].fillna("").astype(str).tolist()
    labels = np.array(df["label"].astype(int).tolist(), dtype=np.float32)
    print(f"  Encoding {len(texts):,} samples … ", end="", flush=True)
    t0 = time.time()
    word_ids, char_ids = encode_batch(tokenizer, texts)
    print(f"{time.time()-t0:.1f}s")
    ds = tf.data.Dataset.from_tensor_slices(((word_ids, char_ids), labels))
    return ds.shuffle(5000).batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ── TRAIN ─────────────────────────────────────────────────────────────────────
def train():
    print("Loading data …")
    df = pd.read_excel(DATA_FILE, engine="openpyxl")
    df = df[["processed_text", "label"]].dropna()
    print(f"  {len(df):,} samples")

    tok = MultilingualTokenizer()
    tok.fit(df["processed_text"].tolist())

    split    = int(len(df) * 0.9)
    train_ds = build_dataset(tok, df.iloc[:split])
    val_ds   = build_dataset(tok, df.iloc[split:])

    model = HybridContextualEmbedding(vocab_size=len(tok.word2idx),
                                      char_vocab=len(tok.char2idx))
    # Build
    dw = tf.zeros((1, MAX_SEQ_LEN), tf.int32)
    dc = tf.zeros((1, MAX_SEQ_LEN, MAX_CHAR_LEN), tf.int32)
    _ = model((dw, dc))
    model.summary()
    print(f"\nEmbedding dim : {EMBED_DIM}  |  Params : {model.count_params():,}\n")

    model.compile(optimizer=keras.optimizers.Adam(3e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[
        keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5, verbose=1),
    ])

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_weights(f"{MODEL_DIR}/model.weights.h5")
    with open(f"{MODEL_DIR}/tokenizer.pkl", "wb") as f:
        pickle.dump(tok, f)
    # Save exact vocab sizes so any loader can rebuild the model identically
    with open(f"{MODEL_DIR}/vocab_config.pkl", "wb") as f:
        pickle.dump({"vocab_size": len(tok.word2idx), "char_vocab": len(tok.char2idx)}, f)
    print(f"Saved → {MODEL_DIR}/")
    return model, tok


# ── INFERENCE HELPERS ─────────────────────────────────────────────────────────
def load_saved(model_dir=MODEL_DIR):
    with open(f"{model_dir}/tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    model = HybridContextualEmbedding(vocab_size=len(tok.word2idx),
                                      char_vocab=len(tok.char2idx))
    dw = tf.zeros((1, MAX_SEQ_LEN), tf.int32)
    dc = tf.zeros((1, MAX_SEQ_LEN, MAX_CHAR_LEN), tf.int32)
    _ = model((dw, dc))
    model.load_weights(f"{model_dir}/model.weights.h5")
    return model, tok


def get_embeddings(model, tok, sentences):
    wids = np.array([tok.encode_words(s) for s in sentences], dtype=np.int32)
    cids = np.array([tok.encode_chars(s) for s in sentences], dtype=np.int32)
    _, vecs, _ = model.encode(wids, cids, training=False)
    return vecs.numpy()


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ── AMBIGUOUS WORD DEMO ────────────────────────────────────────────────────────
def compare_ambiguous(model, tok):
    """
    Ambiguous word 1 — 'bank': financial vs river
    Ambiguous word 2 — 'بات' (Urdu): matter/thing vs act-of-talking
    """
    contexts = {
        "bank [finance]": [
            "He deposited cash at the bank.",
            "The bank approved her loan application.",
            "Interest rates set by the bank rose sharply.",
        ],
        "bank [river]": [
            "They sat on the grassy bank of the river.",
            "Flowers grew along the muddy river bank.",
            "The fisherman stood on the bank and cast his line.",
        ],
        "بات [matter]": [
            "یہ بات بہت اہم ہے",
            "اس بات کو سمجھنا ضروری ہے",
            "یہ کوئی معمولی بات نہیں",
        ],
        "بات [talking]": [
            "وہ بات کر رہا تھا",
            "ان سے بات کریں",
            "وہ دونوں باتیں کر رہے تھے",
        ],
    }

    print("\n" + "="*64)
    print("   CONTEXTUAL EMBEDDING — AMBIGUOUS WORD COMPARISON")
    print("="*64)
    vecs = {}
    for label, sents in contexts.items():
        embs       = get_embeddings(model, tok, sents)
        vecs[label] = embs.mean(axis=0)
        norm        = np.linalg.norm(vecs[label])
        print(f"\n  [{label}]  avg_norm={norm:.4f}")
        for s in sents:
            print(f"    • {s}")

    keys = list(vecs.keys())
    print("\n── Cosine similarity ─────────────────────────────────────")
    col_w = 22
    print(" " * col_w + "".join(f"{k:{col_w}}" for k in keys))
    for k1 in keys:
        row = f"{k1:{col_w}}"
        for k2 in keys:
            row += f"{cosine(vecs[k1], vecs[k2]):{col_w}.4f}"
        print(row)

    print(f"\n  'bank'  same-word diff-sense sim : {cosine(vecs['bank [finance]'], vecs['bank [river]']):.4f}")
    print(f"  'بات'   same-word diff-sense sim : {cosine(vecs['بات [matter]'],   vecs['بات [talking]']):.4f}")
    print("  → lower score = stronger contextual distinction\n")
    print("="*64)


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t0 = time.time()

    if os.path.exists(f"{MODEL_DIR}/model.weights.h5"):
        print("Saved model found — loading …")
        model, tok = load_saved()
    else:
        model, tok = train()

    # Quick embedding preview
    samples = [
        "The government released a false report to mislead citizens.",
        "حکومت نے نئی اقتصادی پالیسی کا اعلان کیا",
        "Scientists confirmed the vaccine is 95 percent effective.",
    ]
    print("\n── Sentence embedding preview ────────────────────────────")
    vecs = get_embeddings(model, tok, samples)
    for sent, v in zip(samples, vecs):
        print(f"  {sent[:60]}")
        print(f"  shape={v.shape}  norm={np.linalg.norm(v):.4f}  mean={v.mean():.4f}\n")

    compare_ambiguous(model, tok)
    print(f"Done in {time.time()-t0:.1f}s")