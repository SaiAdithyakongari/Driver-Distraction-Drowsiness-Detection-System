import os

# Project configuration
PROJECT_NAME = "Driver Distraction & Drowsiness Detection System"

# Server host and port settings
HOST = "0.0.0.0"  # Set to 0.0.0.0 to bind to all interfaces
PORT = 5000       # Default port, will check if occupied at runtime
DEBUG = True      # Enable debug mode

# Webcam index (0 is typically the default integrated/USB webcam)
CAMERA_INDEX = 0

# Base directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "app.log")

# Ensure logs directory exists
os.makedirs(LOG_DIR, exist_ok=True)

# Eye CNN Model configuration
EYE_IMAGE_SIZE = (34, 34)  # MRL Eye dataset image standard size
EYE_BATCH_SIZE = 64
EYE_EPOCHS = 15
EYE_LEARNING_RATE = 0.001
RANDOM_SEED = 42
EYE_CLOSED_FRAMES = 15

# Phase 4 yawn detection configuration
YAWN_IMAGE_SIZE = (128, 128)
YAWN_BATCH_SIZE = 32
YAWN_EPOCHS = 20
YAWN_LEARNING_RATE = 0.001
YAWN_RANDOM_SEED = 42
YAWN_CONFIRMATION_FRAMES = 8
YAWN_MODEL_PATH = os.path.join(BASE_DIR, "models", "yawn_model.keras")

# Object Detection configuration
OBJECT_CONFIDENCE_THRESHOLD = 0.5
OBJECT_DETECTION_INTERVAL = 3  # Run YOLO inference every 3 frames to maintain high FPS
YOLO_MODEL_NAME = "yolov8n.pt"

# Risk Engine Weights
RISK_WEIGHTS = {
    "looking_away": 20,
    "prolonged_eye_closure": 30,
    "drowsiness": 30,
    "yawning": 10,
    "possible_phone_usage": 35,
    "drinking": 20,
    "eating": 20,
    "smoking": 25,
    "multiple_distractions": 30,
}

# Alert Cooldowns (in seconds)
ALERT_COOLDOWNS = {
    "drowsiness": 5,
    "distraction": 5,
    "phone": 5,
    "looking_away": 5,
    "risk": 7,
}

# Frontend Polling Interval (in milliseconds)
STATUS_UPDATE_INTERVAL = 500

