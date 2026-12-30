"""Train and compare a custom CNN, a frozen MobileNetV2 and a fine-tuned MobileNetV2.

Usage: python src/train.py --data <crop folder> [--stage cnn|frozen|finetune|evaluate|all]
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tensorflow import keras
from tensorflow.keras import layers

from common import CLASS_CODES, CLASS_NAMES, IMG_SIZE, SEED

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
BATCH = 32
FINE_TUNE_FROM = "block_13_expand"  # this layer and all later ones are unfrozen
STAGES = {"cnn": "Custom CNN", "frozen": "MobileNetV2 (frozen)", "finetune": "MobileNetV2 (fine-tuned)"}


# ---------------------------------------------------------------- data
def load_split(data, table, split):
    rows = table[table.split == split]
    x = np.stack([np.asarray(Image.open(data / f).convert("RGB")) for f in rows.file])
    y = rows.label.map(CLASS_CODES.index).to_numpy()
    return x, y


def make_dataset(x, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


# -------------------------------------------------------------- models
def augmentation():
    """Active only during training. No rotation: it would turn D00 cracks into D10 cracks."""
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", seed=SEED),
        layers.RandomZoom(0.1, fill_mode="reflect", seed=SEED),
        layers.RandomBrightness(0.15, value_range=(0, 255), seed=SEED),
        layers.RandomContrast(0.2, value_range=(0, 255), seed=SEED),
    ], name="augmentation")


def build_cnn():
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    for i, filters in enumerate([32, 64, 128, 256]):
        x = layers.Conv2D(filters, 3, strides=2 if i == 0 else 1, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASS_CODES), activation="softmax")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_frozen():
    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects values in [-1, 1]
    x = base(x, training=False)  # BatchNorm keeps its ImageNet statistics, also when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_CODES), activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_road_damage")


def unfreeze_top(model):
    base = next(l for l in model.layers if isinstance(l, keras.Model) and "mobilenetv2" in l.name)
    base.trainable = True
    unfreeze = False
    for layer in base.layers:
        unfreeze = unfreeze or layer.name == FINE_TUNE_FROM
        layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)
    assert unfreeze, f"{FINE_TUNE_FROM} not found"
    return model


# ------------------------------------------------------------ training
class TimeLimit(keras.callbacks.Callback):
    """Stop after the epoch in which the time limit is reached."""

    def __init__(self, minutes):
        super().__init__()
        self.minutes = minutes

    def on_train_begin(self, logs=None):
        self.start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        if time.time() - self.start > self.minutes * 60:
            print(f"Time limit of {self.minutes} minutes reached.", flush=True)
            self.model.stop_training = True


def train(stage, train_ds, val_ds, max_minutes=None):
    if stage == "cnn":
        model, rate, epochs = build_cnn(), 1e-3, 30
    elif stage == "frozen":
        model, rate, epochs = build_frozen(), 1e-3, 15
    else:
        model, rate, epochs = unfreeze_top(keras.models.load_model(MODELS / "frozen.keras")), 5e-5, 20

    model.compile(optimizer=keras.optimizers.Adam(rate), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    callbacks = [
        keras.callbacks.ModelCheckpoint(MODELS / f"{stage}.keras", monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),
    ]
    if max_minutes:
        callbacks.append(TimeLimit(max_minutes))
    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)
    record = {
        "history": {k: [float(v) for v in values] for k, values in history.history.items()},
        "seconds": time.time() - start,
        "initial_learning_rate": rate,
        "batch_size": BATCH,
        "total_params": model.count_params(),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
    }
    (RESULTS / f"history_{stage}.json").write_text(json.dumps(record, indent=2))


# ---------------------------------------------------------- evaluation
def plot_history(records, metric, filename):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, (stage, record) in zip(axes, records.items()):
        epochs = range(1, len(record["history"][metric]) + 1)
        ax.plot(epochs, record["history"][metric], marker="o", ms=3, label="Training")
        ax.plot(epochs, record["history"][f"val_{metric}"], marker="o", ms=3, label="Validation")
        best = int(np.argmin(record["history"]["val_loss"])) + 1
        ax.axvline(best, color="grey", ls="--", lw=1, label=f"Saved model (epoch {best})")
        ax.set(title=STAGES[stage], xlabel="Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(metric.capitalize())
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=130)


def evaluate(data, table):
    """The only place where the test set is used."""
    x, y = load_split(data, table, "test")
    records = {s: json.loads((RESULTS / f"history_{s}.json").read_text()) for s in STAGES}
    plot_history(records, "loss", "loss.png")
    plot_history(records, "accuracy", "accuracy.png")

    rows, fig_axes = [], plt.subplots(1, 3, figsize=(16, 5))
    metrics = {}
    for ax, (stage, title) in zip(fig_axes[1], STAGES.items()):
        model = keras.models.load_model(MODELS / f"{stage}.keras")
        probabilities = model.predict(x, batch_size=64, verbose=0)
        predicted = probabilities.argmax(1)
        loss = float(keras.losses.sparse_categorical_crossentropy(y, probabilities).numpy().mean())
        precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average="macro")
        rows.append({
            "Model": title, "Test loss": loss, "Accuracy": accuracy_score(y, predicted),
            "Precision (macro)": precision, "Recall (macro)": recall, "F1-score (macro)": f1,
            "Training time (min)": records[stage]["seconds"] / 60,
            "Epochs": len(records[stage]["history"]["loss"]),
            "Trainable parameters": records[stage]["trainable_params"],
        })
        countries = table[table.split == "test"].country.to_numpy()
        metrics[stage] = {
            "report": classification_report(y, predicted, target_names=CLASS_NAMES, output_dict=True),
            "confusion_matrix": confusion_matrix(y, predicted).tolist(),
            "accuracy_by_country": {c: {"accuracy": float((predicted == y)[countries == c].mean()),
                                        "crops": int((countries == c).sum())} for c in np.unique(countries)},
        }
        ConfusionMatrixDisplay(confusion_matrix(y, predicted), display_labels=CLASS_CODES).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(title)
    fig_axes[0].tight_layout()
    fig_axes[0].savefig(RESULTS / "confusion_matrix.png", dpi=130)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "comparison.csv", index=False)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(comparison.round(4).to_string(index=False))
    print(json.dumps(metrics["finetune"], indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/crops"))
    parser.add_argument("--stage", choices=[*STAGES, "evaluate", "all"], default="all")
    parser.add_argument("--max-minutes", type=float, help="optional training time limit per model")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    table = pd.read_csv(args.data / "crops.csv")
    stages = list(STAGES) if args.stage == "all" else [s for s in STAGES if s == args.stage]
    if stages:
        train_ds = make_dataset(*load_split(args.data, table, "train"), training=True)
        val_ds = make_dataset(*load_split(args.data, table, "val"))
    for stage in stages:
        print(f"\n===== {STAGES[stage]} =====", flush=True)
        keras.utils.set_random_seed(SEED)
        train(stage, train_ds, val_ds, args.max_minutes)
    if args.stage in ("evaluate", "all"):
        evaluate(args.data, table)


if __name__ == "__main__":
    main()
