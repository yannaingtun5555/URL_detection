#!/usr/bin/env python3
"""
URL classification — all-in-one training script.
Place this script and your CSV in /data.
Usage:  python3 /data/train_url_model.py
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models, callbacks

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
PROJECT_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH     = os.path.join(PROJECT_DIR, "data", "url.csv")
BASE_DIR     = os.path.join(PROJECT_DIR, "models")   # <-- change filename
MODEL_PATH   = os.path.join(BASE_DIR, "url_model.keras")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.json")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.json")
HISTORY_PATH = os.path.join(BASE_DIR, "training_history.json")

MAX_LEN   = 100
VOCAB     = 128          # enough for all ASCII chars
EMBED_DIM = 16
BATCH     = 512
EPOCHS    = 3
SEED      = 42

os.makedirs(BASE_DIR, exist_ok=True)
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
print(f"[1/7] Loading {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)

# Drop rows with missing url or type
df = df.dropna(subset=["url", "type"]).reset_index(drop=True)

# Drop duplicate URLs (keep first)
before = len(df)
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicate URLs. Remaining: {len(df)}")

# ----------------------------------------------------------------------
# 2. Encode labels
# ----------------------------------------------------------------------
print("[2/7] Encoding labels")
le = LabelEncoder()
df["label"] = le.fit_transform(df["type"].astype(str))
label_map = {int(i): str(c) for i, c in enumerate(le.classes_)}
with open(ENCODER_PATH, "w") as f:
    json.dump(label_map, f, indent=2)
print("Label map:", label_map)
print("Class counts:\n", df["type"].value_counts())

# ----------------------------------------------------------------------
# 3. Train / test split (stratified)
# ----------------------------------------------------------------------
print("[3/7] Splitting data")
X_train, X_test, y_train, y_test = train_test_split(
    np.array(df["url"].astype(str).tolist(), dtype=object),
    df["label"].values,
    test_size=0.2,
    stratify=df["label"].values,
    random_state=SEED,
)
print(f"Train: {len(X_train)}  Test: {len(X_test)}")

# ----------------------------------------------------------------------
# 4. Character-level tokenization
# ----------------------------------------------------------------------
print("[4/7] Tokenizing URLs (char-level)")
tokenizer = Tokenizer(char_level=True, filters="", lower=False)
tokenizer.fit_on_texts(X_train)
vocab_size = len(tokenizer.word_index) + 1

X_train_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_train),
    maxlen=MAX_LEN, padding="post", truncating="post",
)
X_test_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_test),
    maxlen=MAX_LEN, padding="post", truncating="post",
)

# Save tokenizer config (vocab + char map)
with open(TOKENIZER_PATH, "w") as f:
    json.dump(
        {
            "word_index": tokenizer.word_index,
            "config": tokenizer.get_config(),
            "max_len": MAX_LEN,
            "vocab_size": vocab_size,
        },
        f,
        indent=2,
    )

# ----------------------------------------------------------------------
# 5. Class weights (for imbalanced classes)
# ----------------------------------------------------------------------
print("[5/7] Computing class weights")
weights = compute_class_weight(
    "balanced",
    classes=np.unique(y_train),
    y=y_train,
)
class_weight = {int(i): float(w) for i, w in enumerate(weights)}
print("Class weights:", class_weight)

# ----------------------------------------------------------------------
# 6. Build model
# ----------------------------------------------------------------------
print("[6/7] Building model")
num_classes = len(le.classes_)

model = models.Sequential([
    layers.Input(shape=(MAX_LEN,)),
    layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM),
    layers.Conv1D(32, 5, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.GlobalMaxPooling1D(),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ----------------------------------------------------------------------
# 7. Train
# ----------------------------------------------------------------------
print("[7/7] Training")
train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train_seq, y_train))
    .shuffle(10000, seed=SEED)
    .batch(BATCH)
    .prefetch(tf.data.AUTOTUNE)
)
test_ds = (
    tf.data.Dataset.from_tensor_slices((X_test_seq, y_test))
    .batch(BATCH)
    .prefetch(tf.data.AUTOTUNE)
)

cb_list = [
    callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
    callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
]

history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=cb_list,
    verbose=1,
)

with open(HISTORY_PATH, "w") as f:
    json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
print("\n=== Evaluation ===")
y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nModel saved to : {MODEL_PATH}")
print(f"Label map saved: {ENCODER_PATH}")
print(f"Tokenizer saved: {TOKENIZER_PATH}")
print(f"History saved  : {HISTORY_PATH}")