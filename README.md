# Driver Distraction & Drowsiness Detection System

A real-time driver monitoring system that detects distraction, drowsiness, yawning, head pose, and phone usage using a standard webcam. The system combines multiple AI models into a unified risk score and live dashboard.

## Architecture

```
Webcam ──> Video Frame ──> Face/Eye Detection ──> Eye & Yawn CNNs
                              │
                              ├──> YOLOv8 (phone/objects)
                              ├──> MediaPipe Head Pose
                              └──> Behavior + Risk + Alerts ──> Dashboard
```

## Project Structure

```
driver_monitoring_system/
├── app.py                      # Flask server (main entry point)
├── config.py                   # Server, model, and threshold settings
├── requirements.txt            # Python dependencies
├── yolov8n.pt                  # YOLOv8 nano weights (phone/object detection)
│
├── models/
│   ├── eye_model.keras         # Trained eye open/closed CNN
│   └── yawn_model.keras        # Trained yawn detection CNN
│
├── dataset/
│   ├── eye/processed/          # MRL Eye dataset (train/val/test)
│   └── yawn/processed/         # YawDD mouth crops (train/val/test)
│
├── training/                     # Dataset prep & model training scripts
├── utils/                        # Camera, detection, risk, and alert modules
├── templates/dashboard.html      # Monitoring dashboard
├── static/                       # CSS, JS, and alert sounds
├── tests/test_app.py             # Unit & integration tests
└── logs/app.log                  # Runtime logs
```

## Features

- **Live webcam feed** with MJPEG overlay (face, eyes, mouth, objects, risk)
- **Eye CNN** — open/closed classification with temporal drowsiness tracking
- **Yawn CNN** — mouth-region yawn detection with event counting
- **YOLOv8** — cell phone, bottle, and cup detection
- **MediaPipe head pose** — forward/left/right/up/down classification
- **Behavior analysis** — combines all signals into driver behavior states
- **Risk engine** — weighted score (0–100) with temporal smoothing
- **Alert engine** — audio/visual alerts with cooldowns
- **Real-time dashboard** — telemetry, gauge, event log, diagnostics

## Technology Stack

| Component | Technology |
|-----------|------------|
| Backend | Flask 3.0, Python 3.11 |
| Computer Vision | OpenCV, MediaPipe |
| Deep Learning | TensorFlow/Keras, YOLOv8 (Ultralytics) |
| Frontend | Bootstrap 5, vanilla JavaScript |

## Windows Setup

Open a terminal in the `driver_monitoring_system` folder:

### 1. Create virtual environment

```powershell
cd "C:\Users\adithya\Downloads\Driver Distraction & Drowsiness Detection System\driver_monitoring_system"
py -3.11 -m venv .venv
```

### 2. Activate virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

```powershell
python app.py
```

### 5. Open the dashboard

Visit the URL printed in the terminal (default: http://127.0.0.1:5000)

## API Endpoints

| Route | Description |
|-------|-------------|
| `GET /` | Dashboard HTML page |
| `GET /video_feed` | MJPEG live video stream |
| `GET /api/status` | Full real-time telemetry JSON |
| `GET /health` | Server health check |

## Run Tests

```powershell
python tests\test_app.py
```

## Webcam Troubleshooting

If the feed shows **WEBCAM OFFLINE**:

1. Confirm the camera is connected and not used by another app (Zoom, Teams, etc.)
2. Change `CAMERA_INDEX` in `config.py` (try `1` or `2` for external cameras)
3. Restart the server with `python app.py`

## Retraining Models

```powershell
# Eye model
python training\prepare_eye_dataset.py
python training\train_eye_model.py

# Yawn model
python training\prepare_yawn_dataset.py
python training\train_yawn_model.py
```

## Limitations

- Prototype for educational/demo use — not medically validated
- Eye localization uses Haar cascades (may miss eyes in poor lighting)
- Head pose and phone detection can produce false positives
- Performance depends on CPU/GPU and webcam quality
