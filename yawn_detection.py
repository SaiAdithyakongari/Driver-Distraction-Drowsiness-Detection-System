"""Mouth-region extraction, yawn inference, and temporal yawn tracking."""

import logging
import os

import cv2
import numpy as np
import tensorflow as tf

import config

logger = logging.getLogger("YawnDetection")


def extract_mouth_region(frame, face_rect=None):
    """Return the lower-face mouth region, or ``None`` for an invalid crop.

    YawDD does not provide landmark annotations.  The same lower-face geometric
    crop is therefore used for dataset preparation and live inference, avoiding
    a train/inference preprocessing mismatch.
    """
    if frame is None or frame.size == 0:
        return None, None
    height, width = frame.shape[:2]
    if face_rect is None:
        face_rect = (0, 0, width, height)
    x, y, w, h = (int(value) for value in face_rect)
    x = max(0, x)
    y = max(0, y)
    w = min(w, width - x)
    h = min(h, height - y)
    if w <= 0 or h <= 0:
        return None, None

    # Mouth occupies the central lower portion of a detected face.
    mouth_x = x + int(w * 0.16)
    mouth_y = y + int(h * 0.55)
    mouth_w = int(w * 0.68)
    mouth_h = int(h * 0.35)
    mouth_x2 = min(width, mouth_x + mouth_w)
    mouth_y2 = min(height, mouth_y + mouth_h)
    crop = frame[mouth_y:mouth_y2, mouth_x:mouth_x2]
    if crop.size == 0:
        return None, None
    return crop, (mouth_x, mouth_y, mouth_x2 - mouth_x, mouth_y2 - mouth_y)


def preprocess_mouth_image(image):
    if image is None or image.size == 0:
        return None
    resized = cv2.resize(image, config.YAWN_IMAGE_SIZE)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


class YawnInferenceEngine:
    def __init__(self, model_path=None):
        self.model_path = model_path or config.YAWN_MODEL_PATH
        self.model = None
        self.model_loaded = False
        self.last_error = None

    def load_model(self):
        if self.model_loaded:
            return True
        if not os.path.exists(self.model_path):
            self.last_error = f"Yawn model not found: {self.model_path}"
            logger.warning(self.last_error)
            return False
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            self.model_loaded = True
            self.last_error = None
            logger.info("Yawn CNN loaded from %s", self.model_path)
            return True
        except Exception as exc:
            self.last_error = f"Invalid yawn model: {exc}"
            logger.exception("Unable to load yawn model")
            return False

    def predict(self, mouth_crop):
        if not self.load_model():
            return None, 0.0, self.last_error
        prepared = preprocess_mouth_image(mouth_crop)
        if prepared is None:
            return None, 0.0, "invalid_mouth_crop"
        try:
            probability = float(self.model.predict(prepared, verbose=0)[0][0])
            label = "YAWN" if probability >= 0.5 else "NO_YAWN"
            confidence = probability if label == "YAWN" else 1.0 - probability
            return label, confidence * 100.0, None
        except Exception as exc:
            logger.exception("Yawn prediction failed")
            return None, 0.0, str(exc)


class YawnTracker:
    """Counts one event per continuous confirmed yawn."""

    def __init__(self, confirmation_frames=None):
        self.confirmation_frames = confirmation_frames or config.YAWN_CONFIRMATION_FRAMES
        self.consecutive_yawn_frames = 0
        self.in_yawn_event = False
        self.event_count = 0

    def update(self, label):
        if label == "YAWN":
            self.consecutive_yawn_frames += 1
            if self.consecutive_yawn_frames >= self.confirmation_frames and not self.in_yawn_event:
                self.in_yawn_event = True
                self.event_count += 1
        else:
            self.consecutive_yawn_frames = 0
            self.in_yawn_event = False
        return self.in_yawn_event, self.event_count
