"""Train a lightweight binary yawn CNN on processed YawDD mouth crops."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "yawn" / "processed"
MODEL_PATH = ROOT / "models" / "yawn_model.keras"
HISTORY_PATH = ROOT / "models" / "yawn_training_history.json"
HISTORY_PLOT_PATH = ROOT / "models" / "yawn_training_history.png"


def dataset(split, shuffle=False):
    return tf.keras.utils.image_dataset_from_directory(
        DATA / split,
        labels="inferred",
        label_mode="binary",
        class_names=["no_yawn", "yawn"],
        image_size=config.YAWN_IMAGE_SIZE,
        batch_size=config.YAWN_BATCH_SIZE,
        shuffle=shuffle,
        seed=config.YAWN_RANDOM_SEED,
    ).prefetch(tf.data.AUTOTUNE)


def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomContrast(0.10),
    ])
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(*config.YAWN_IMAGE_SIZE, 3)),
        augmentation,
        tf.keras.layers.Rescaling(1.0 / 255.0),
        tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="yawn_cnn")


def plot_history(history):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        axis.plot(history.history[metric], label=f"Training {metric}")
        axis.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric.title())
        axis.legend()
    figure.tight_layout()
    figure.savefig(HISTORY_PLOT_PATH, dpi=150)
    plt.close(figure)


def main():
    if not (DATA / "train").is_dir() or not (DATA / "validation").is_dir():
        raise SystemExit("Processed train/validation data is missing. Run prepare_yawn_dataset.py first.")
    tf.keras.utils.set_random_seed(config.YAWN_RANDOM_SEED)
    train = dataset("train", shuffle=True)
    validation = dataset("validation")
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.YAWN_LEARNING_RATE),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(train, validation_data=validation, epochs=config.YAWN_EPOCHS, callbacks=callbacks)
    HISTORY_PATH.write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    plot_history(history)
    print(f"Best model saved to: {MODEL_PATH}")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
    print(f"Training history plot saved to: {HISTORY_PLOT_PATH}")


if __name__ == "__main__":
    main()
