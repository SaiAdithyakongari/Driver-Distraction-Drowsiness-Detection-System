"""Visualize processed YawDD samples and the actual class distribution."""

from pathlib import Path
import random

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "yawn" / "processed"
OUTPUT = ROOT / "training" / "outputs" / "yawn_dataset_visual.png"


def files_for(label):
    return [path for split in ("train", "validation", "test") for path in (DATA / split / label).glob("*")]


def main():
    classes = ("yawn", "no_yawn")
    paths = {label: files_for(label) for label in classes}
    if not all(paths.values()):
        raise SystemExit("Processed yawn dataset is empty. Run prepare_yawn_dataset.py first.")
    random.seed(42)
    figure, axes = plt.subplots(2, 4, figsize=(12, 6))
    for row, label in enumerate(classes):
        for axis, path in zip(axes[row], random.sample(paths[label], min(4, len(paths[label])))):
            axis.imshow(plt.imread(path))
            axis.set_title(label.upper())
            axis.axis("off")
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150)
    plt.close(figure)
    print("Actual class distribution:")
    for label in classes:
        print(f"{label}: {len(paths[label])}")
    print(f"Saved sample visualization: {OUTPUT}")


if __name__ == "__main__":
    main()
