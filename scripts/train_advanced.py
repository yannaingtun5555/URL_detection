#!/usr/bin/env python3
"""
Advanced URL classifier training (char-level multi-kernel CNN + BiLSTM + attention).

Designed for a GPU machine. Run from anywhere:
    python scripts/train_advanced.py                       # defaults
    python scripts/train_advanced.py --epochs 30 --batch 1024 --max-len 200
    python scripts/train_advanced.py --resume              # continue from last checkpoint

Outputs go to models/advanced/ (model, tokenizer, label map, history, metrics, plots, TensorBoard logs).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, mixed_precision, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(PROJECT_DIR, "data", "url.csv"))
    p.add_argument("--out", default=os.path.join(PROJECT_DIR, "models", "advanced"))
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--filters", type=int, default=128)
    p.add_argument("--lstm-units", type=int, default=128)
    p.add_argument("--dense", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--val-size", type=float, default=0.1)
    p.add_argument("--test-size", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume from <out>/last.keras")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class AttentionPool(layers.Layer):
    """Additive attention pooling over the time axis (mask-free)."""

    def build(self, input_shape):
        self.w = layers.Dense(input_shape[-1], activation="tanh")
        self.v = layers.Dense(1, use_bias=False)
        super().build(input_shape)

    def call(self, x):
        scores = self.v(self.w(x))                 # (B, T, 1)
        weights = tf.nn.softmax(scores, axis=1)
        return tf.reduce_sum(weights * x, axis=1)  # (B, D)

    def get_config(self):
        return super().get_config()


def build_model(a, vocab_size, num_classes):
    inp = layers.Input(shape=(a.max_len,), dtype="int32")
    x = layers.Embedding(vocab_size, a.embed_dim)(inp)
    x = layers.SpatialDropout1D(0.15)(x)

    # Multi-kernel CNN branch (captures n-gram patterns of different widths)
    convs = []
    for k in (3, 5, 7, 9):
        c = layers.Conv1D(a.filters, k, padding="same", activation="relu")(x)
        c = layers.BatchNormalization()(c)
        convs.append(c)
    cnn = layers.Concatenate()(convs)
    cnn = layers.Conv1D(a.filters * 2, 3, padding="same", activation="relu")(cnn)
    cnn = layers.BatchNormalization()(cnn)

    # BiLSTM over CNN features (sequential context) + attention + max pooling
    seq = layers.Bidirectional(layers.LSTM(a.lstm_units, return_sequences=True))(cnn)
    att = AttentionPool()(seq)
    mx = layers.GlobalMaxPooling1D()(seq)
    avg = layers.GlobalAveragePooling1D()(seq)
    h = layers.Concatenate()([att, mx, avg])

    h = layers.Dense(a.dense, activation="relu")(h)
    h = layers.BatchNormalization()(h)
    h = layers.Dropout(a.dropout)(h)
    h = layers.Dense(a.dense // 2, activation="relu")(h)
    h = layers.Dropout(a.dropout / 2)(h)
    # float32 output for numerical stability under mixed precision
    out = layers.Dense(num_classes, activation="softmax", dtype="float32")(h)
    return models.Model(inp, out, name="url_cnn_bilstm_attn")


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    tf.keras.utils.set_random_seed(a.seed)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs detected: {gpus}")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    if gpus and not a.no_mixed_precision:
        mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision: ON")

    strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
    print("Replicas in sync:", strategy.num_replicas_in_sync)
    global_batch = a.batch * strategy.num_replicas_in_sync

    # ---------------- data ----------------
    print(f"[1/6] Loading {a.csv}")
    df = pd.read_csv(a.csv)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["url", "type"]).drop_duplicates(subset=["url"]).reset_index(drop=True)
    print("Rows after cleaning:", len(df))

    le = LabelEncoder()
    y = le.fit_transform(df["type"].astype(str))
    urls = np.array(df["url"].astype(str).tolist(), dtype=object)
    num_classes = len(le.classes_)
    with open(os.path.join(a.out, "label_encoder.json"), "w") as f:
        json.dump({int(i): str(c) for i, c in enumerate(le.classes_)}, f, indent=2)
    print(df["type"].value_counts())

    print("[2/6] Train / val / test split (stratified)")
    X_tr, X_te, y_tr, y_te = train_test_split(
        urls, y, test_size=a.test_size, stratify=y, random_state=a.seed)
    rel_val = a.val_size / (1 - a.test_size)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=rel_val, stratify=y_tr, random_state=a.seed)
    print(f"train={len(X_tr)} val={len(X_va)} test={len(X_te)}")

    print("[3/6] Char-level tokenization")
    tok = Tokenizer(char_level=True, filters="", lower=False, oov_token="<unk>")
    tok.fit_on_texts(X_tr)
    vocab_size = len(tok.word_index) + 1

    def enc(x):
        return pad_sequences(tok.texts_to_sequences(x), maxlen=a.max_len,
                             padding="post", truncating="post").astype("int32")

    Xtr, Xva, Xte = enc(X_tr), enc(X_va), enc(X_te)
    with open(os.path.join(a.out, "tokenizer.json"), "w") as f:
        json.dump({"word_index": tok.word_index, "max_len": a.max_len,
                   "vocab_size": vocab_size, "oov_token": "<unk>",
                   "char_level": True, "lower": False}, f)

    cw = None
    if not a.no_class_weights:
        w = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
        cw = {int(i): float(v) for i, v in enumerate(w)}
        print("Class weights:", cw)

    def make_ds(X, Y, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((X, Y))
        if shuffle:
            ds = ds.shuffle(200_000, seed=a.seed, reshuffle_each_iteration=True)
        return ds.batch(global_batch).prefetch(tf.data.AUTOTUNE)

    train_ds, val_ds, test_ds = make_ds(Xtr, y_tr, True), make_ds(Xva, y_va, False), make_ds(Xte, y_te, False)

    # ---------------- model ----------------
    print("[4/6] Building model")
    last_path = os.path.join(a.out, "last.keras")
    best_path = os.path.join(a.out, "best.keras")
    steps = int(np.ceil(len(Xtr) / global_batch)) * a.epochs
    with strategy.scope():
        if a.resume and os.path.exists(last_path):
            print("Resuming from", last_path)
            model = tf.keras.models.load_model(last_path, custom_objects={"AttentionPool": AttentionPool})
        else:
            model = build_model(a, vocab_size, num_classes)
            lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, decay_steps=steps, alpha=0.02)
            model.compile(
                optimizer=tf.keras.optimizers.AdamW(lr, weight_decay=1e-4, clipnorm=1.0),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )
    model.summary()

    cbs = [
        callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
        callbacks.ModelCheckpoint(last_path, save_best_only=False),
        callbacks.EarlyStopping(monitor="val_loss", patience=a.patience, restore_best_weights=True),
        callbacks.CSVLogger(os.path.join(a.out, "training_log.csv"), append=a.resume),
        callbacks.TensorBoard(log_dir=os.path.join(a.out, "tb")),
        callbacks.TerminateOnNaN(),
    ]

    print("[5/6] Training")
    hist = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs,
                     class_weight=cw, callbacks=cbs, verbose=2)
    with open(os.path.join(a.out, "training_history.json"), "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in hist.history.items()}, f, indent=2)

    # ---------------- evaluation ----------------
    print("[6/6] Evaluating on held-out test set")
    probs = model.predict(test_ds, verbose=0)
    pred = probs.argmax(axis=1)
    report = classification_report(y_te, pred, target_names=le.classes_, output_dict=True)
    print(classification_report(y_te, pred, target_names=le.classes_))
    cm = confusion_matrix(y_te, pred)
    print("Confusion matrix:\n", cm)
    with open(os.path.join(a.out, "test_metrics.json"), "w") as f:
        json.dump({"report": report, "confusion_matrix": cm.tolist(), "args": vars(a)}, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val")
        ax[0].set_title("Loss"); ax[0].legend()
        ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val")
        ax[1].set_title("Accuracy"); ax[1].legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "curves.png"), dpi=120)
    except Exception as e:  # plotting is optional
        print("Skipping plots:", e)

    model.save(os.path.join(a.out, "url_model.keras"))
    print("Done. Artifacts in", a.out)


if __name__ == "__main__":
    main()
