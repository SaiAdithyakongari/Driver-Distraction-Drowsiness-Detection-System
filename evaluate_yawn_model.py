"""Evaluate the saved yawn CNN only on the held-out processed test split."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "dataset" / "yawn" / "processed" / "test"
MODEL_PATH = ROOT / "models" / "yawn_model.keras"


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Yawn model not found: {MODEL_PATH}. Train it first.")
    test = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=["no_yawn", "yawn"],
        image_size=config.YAWN_IMAGE_SIZE,
        batch_size=32,
        shuffle=False,
    )
    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(test, verbose=0).ravel()
    predicted = (probabilities >= 0.5).astype(int)
    actual = np.concatenate([labels.numpy().ravel().astype(int) for _, labels in test])
    accuracy = accuracy_score(actual, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, average="binary", zero_division=0)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Confusion matrix [NO_YAWN, YAWN]:")
    print(confusion_matrix(actual, predicted))
    print(classification_report(actual, predicted, target_names=["NO_YAWN", "YAWN"], zero_division=0))


if __name__ == "__main__":
    main()
