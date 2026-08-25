"""Run a single-image prediction with the trained Phase 4 yawn CNN."""

import argparse
from pathlib import Path

import cv2

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.yawn_detection import YawnInferenceEngine, extract_mouth_region


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a face or mouth image")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    mouth, _ = extract_mouth_region(image)
    if mouth is None:
        raise SystemExit("Could not extract a valid mouth crop")
    label, confidence, error = YawnInferenceEngine().predict(mouth)
    if error:
        raise SystemExit(f"Prediction failed: {error}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    main()
