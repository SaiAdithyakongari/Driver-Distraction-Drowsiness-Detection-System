import os
import sys
import socket
import logging
import atexit
import time

from flask import (
    Flask,
    render_template,
    Response,
    jsonify,
    request,
    redirect,
    url_for,
    session,
    flash
)

# Ensure parent directory is in path for configuration import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
import cv2

from functools import wraps
from auth import authenticate_user, create_user

from utils.camera import WebcamManager
from utils.eye_detection import EyeDetectionProcessor
from utils.alarm_manager import AlarmManager


app = Flask(__name__)

# Session security for Login / Signup
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "driver-safety-system-secret-key-change-this"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(
            config.LOG_FILE,
            encoding='utf-8'
        ),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("App")


# ============================================================
# GLOBAL COMPONENTS
# ============================================================

camera_manager = None
processor = None

yawn_engine = None
yawn_tracker = None
object_detector = None
head_pose_estimator = None
behavior_detector = None
risk_engine = None
alert_engine = None
alarm_manager = None


# ============================================================
# REAL-TIME STATUS
# ============================================================

latest_status = {
    "camera": "connected",

    "driverDetected": False,

    "eyeStatus": "UNKNOWN",
    "leftEye": "UNKNOWN",
    "rightEye": "UNKNOWN",

    "leftConfidence": 0.0,
    "rightConfidence": 0.0,

    "closedEyeFrames": 0,

    "drowsiness": "NORMAL",

    "yawn": False,
    "yawnCount": 0,

    "headDirection": "UNKNOWN",

    "attention": "UNKNOWN",
    "currentBehavior": "UNKNOWN",
    "distraction": "NONE",

    "riskScore": 0,
    "riskLevel": "SAFE",
    "riskReasons": [],

    "phoneDetected": False,
    "phoneUsage": False,

    "objects": [],
    "alerts": [],

    # Alarm
    "alarmActive": False,
    "alarmReason": "",

    "latency_ms": 0.0,
    "fps": 0.0,

    "eye_model_loaded": False,
    "yawn_model_loaded": False,

    "object_detector_status": "UNAVAILABLE",
    "head_pose_status": "UNAVAILABLE"
}


# ============================================================
# ALARM SETTINGS
# ============================================================

# Number of consecutive closed-eye frames before normal
# drowsiness alarm.
#
# 20 frames is roughly:
# 0.6-0.8 seconds at normal webcam FPS.
CLOSED_EYE_ALARM_FRAMES = 20

# Critical phone + closed-eye condition.
#
# This is intentionally lower so the critical condition
# reacts faster than normal drowsiness.
CRITICAL_CLOSED_EYE_FRAMES = 10


# ============================================================
# LAZY INITIALIZATION
# ============================================================

def get_eye_processor():
    global processor

    if processor is None:
        logger.info(
            "Initializing EyeDetectionProcessor lazily..."
        )
        processor = EyeDetectionProcessor()

    return processor


def get_camera_manager():
    global camera_manager

    if camera_manager is None:
        logger.info(
            "Initializing WebcamManager lazily..."
        )

        camera_manager = WebcamManager(
            camera_index=config.CAMERA_INDEX
        )

    return camera_manager


def get_yawn_engine():
    global yawn_engine

    if yawn_engine is None:

        from utils.yawn_detection import YawnInferenceEngine

        logger.info(
            "Initializing YawnInferenceEngine..."
        )

        yawn_engine = YawnInferenceEngine()

    return yawn_engine


def get_yawn_tracker():
    global yawn_tracker

    if yawn_tracker is None:

        from utils.yawn_detection import YawnTracker

        yawn_tracker = YawnTracker()

    return yawn_tracker


def get_object_detector():
    global object_detector

    if object_detector is None:

        from utils.object_detection import ObjectDetector

        logger.info(
            "Initializing ObjectDetector..."
        )

        object_detector = ObjectDetector()

    return object_detector


def get_head_pose_estimator():
    global head_pose_estimator

    if head_pose_estimator is None:

        from utils.head_pose import HeadPoseEstimator

        logger.info(
            "Initializing HeadPoseEstimator..."
        )

        head_pose_estimator = HeadPoseEstimator()

    return head_pose_estimator


def get_behavior_detector():
    global behavior_detector

    if behavior_detector is None:

        from utils.behavior_detection import BehaviorDetector

        behavior_detector = BehaviorDetector()

    return behavior_detector


def get_risk_engine():
    global risk_engine

    if risk_engine is None:

        from utils.risk_engine import RiskEngine

        risk_engine = RiskEngine()

    return risk_engine


def get_alert_engine():
    global alert_engine

    if alert_engine is None:

        from utils.alert_engine import AlertEngine

        alert_engine = AlertEngine()

    return alert_engine


# ============================================================
# ALARM MANAGER
# ============================================================

def get_alarm_manager():
    global alarm_manager

    if alarm_manager is None:

        logger.info(
            "Initializing AlarmManager..."
        )

        alarm_manager = AlarmManager()

    return alarm_manager


# ============================================================
# RELIABLE ALARM CONTROL
# ============================================================

def activate_safety_alarm(alarm, reason):
    """
    Centralized alarm activation.

    We first use the project's normal trigger() method.
    If the AlarmManager provides start_alarm(), we use it
    as a fallback if trigger() did not activate the alarm.
    """

    if alarm is None:
        return False

    try:

        # Normal project API
        if hasattr(alarm, "trigger"):

            alarm.trigger(True)

    except Exception as exc:

        logger.error(
            f"Alarm trigger() failed: {exc}"
        )

    # Check whether it became active
    try:

        if hasattr(alarm, "is_active"):

            if alarm.is_active():

                logger.warning(
                    f"🚨 SIREN ACTIVE | {reason}"
                )

                return True

    except Exception as exc:

        logger.warning(
            f"Could not check alarm state: {exc}"
        )

    # Fallback for AlarmManager implementations
    # that expose start_alarm().
    try:

        if hasattr(alarm, "start_alarm"):

            alarm.start_alarm()

            logger.warning(
                f"🚨 SIREN STARTED | {reason}"
            )

            return True

    except Exception as exc:

        logger.error(
            f"Alarm start_alarm() failed: {exc}"
        )

    return False


def deactivate_safety_alarm(alarm):

    if alarm is None:
        return

    try:

        if hasattr(alarm, "stop_alarm"):

            alarm.stop_alarm()

    except Exception as exc:

        logger.error(
            f"Failed to stop alarm: {exc}"
        )



# ============================================================
# AUTHENTICATION
# ============================================================

def login_required(function):
    """
    Protects dashboard and API routes from unauthenticated access.
    """
    @wraps(function)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return function(*args, **kwargs)

    return decorated_function


@app.route("/login", methods=["GET", "POST"])
def login():
    """
    Login using username or email and password.
    """
    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please enter your username/email and password.", "error")
            return render_template("login.html")

        user = authenticate_user(username, password)

        if user:
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]

            logger.info(
                f"User logged in successfully: {user['username']}"
            )

            return redirect(url_for("index"))

        flash("Invalid username/email or password.", "error")

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    """
    Creates a new user account.
    """
    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template("signup.html")

        success, message = create_user(
            full_name,
            email,
            username,
            password
        )

        if success:
            logger.info(
                f"New account created: {username}"
            )
            flash(
                "Account created successfully. Please login.",
                "success"
            )
            return redirect(url_for("login"))

        flash(message, "error")

    return render_template("signup.html")


@app.route("/logout")
def logout():
    """
    Logs out the current user and clears the session.
    """
    username = session.get("username", "unknown")

    session.clear()

    logger.info(
        f"User logged out: {username}"
    )

    return redirect(url_for("login"))


# ============================================================
# FRAME GENERATOR
# ============================================================

def generate_frames():

    """
    Generator function to stream webcam frames
    with live AI overlay and safety alarm.
    """

    global latest_status

    cam = get_camera_manager()

    eye_processor = get_eye_processor()

    y_engine = get_yawn_engine()

    y_tracker = get_yawn_tracker()

    obj_detector = get_object_detector()

    hp_estimator = get_head_pose_estimator()

    beh_detector = get_behavior_detector()

    r_engine = get_risk_engine()

    a_engine = get_alert_engine()

    alarm = get_alarm_manager()

    from utils.yawn_detection import extract_mouth_region

    frame_count = 0

    cached_detections = []

    while True:

        time.sleep(0.033)

        frame = cam.get_frame()

        # ====================================================
        # CAMERA STATUS
        # ====================================================

        if not cam.is_connected():

            latest_status["camera"] = "not_connected"

        else:

            latest_status["camera"] = "connected"

        # ====================================================
        # CAMERA OFFLINE
        # ====================================================

        if frame is None:

            deactivate_safety_alarm(alarm)

            latest_status.update({

                "driverDetected": False,

                "eyeStatus": "UNKNOWN",

                "leftEye": "UNKNOWN",
                "rightEye": "UNKNOWN",

                "leftConfidence": 0.0,
                "rightConfidence": 0.0,

                "closedEyeFrames": 0,

                "drowsiness": "NORMAL",

                "yawn": False,

                "headDirection": "UNKNOWN",

                "attention": "UNKNOWN",

                "currentBehavior": "UNKNOWN",

                "distraction": "NONE",

                "riskScore": 0,

                "riskLevel": "SAFE",

                "riskReasons": [
                    "Webcam offline"
                ],

                "phoneUsage": False,

                "phoneDetected": False,

                "objects": [],

                "alerts": [],

                "alarmActive": False,

                "alarmReason": "",

                "latency_ms": 0.0,

                "fps": 0.0
            })

            frame_bytes = cam.get_jpeg_frame()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame_bytes
                + b'\r\n'
            )

            continue

        # ====================================================
        # FRAME START
        # ====================================================

        start_time = time.time()

        frame_count += 1

        # ====================================================
        # EYE + FACE DETECTION
        # ====================================================

        annotated_frame, eye_result = (
            eye_processor.process_frame(frame)
        )

        if annotated_frame is None:

            annotated_frame = frame.copy()

        face_rect = eye_result.get(
            "face_rect"
        )

        face_count = eye_result.get(
            "face_count",
            0
        )

        driver_detected = (
            face_rect is not None
        )

        # ====================================================
        # 1. YAWN DETECTION
        # ====================================================

        yawn_active = False

        yawn_count_val = (
            y_tracker.event_count
        )

        if driver_detected:

            mouth_crop, mouth_coords = (
                extract_mouth_region(
                    frame,
                    face_rect
                )
            )

            if mouth_crop is not None:

                y_label, y_conf, y_err = (
                    y_engine.predict(
                        mouth_crop
                    )
                )

                if y_label is not None:

                    yawn_active, yawn_count_val = (
                        y_tracker.update(
                            y_label
                        )
                    )

                    mx, my, mw, mh = (
                        mouth_coords
                    )

                    cv2.rectangle(
                        annotated_frame,
                        (mx, my),
                        (
                            mx + mw,
                            my + mh
                        ),
                        (255, 165, 0),
                        2
                    )

        # ====================================================
        # 2. HEAD POSE
        # ====================================================

        head_dir = "FORWARD"

        angles = (
            0.0,
            0.0,
            0.0
        )

        if driver_detected:

            head_dir, angles = (
                hp_estimator.estimate(
                    frame
                )
            )

            color = (
                (0, 255, 0)
                if head_dir == "FORWARD"
                else (0, 165, 255)
            )

            cv2.putText(
                annotated_frame,
                f"HEAD: {head_dir}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # ====================================================
        # 3. OBJECT DETECTION
        # ====================================================

        if (
            frame_count
            % config.OBJECT_DETECTION_INTERVAL
            == 0
            or frame_count == 1
        ):

            cached_detections = (
                obj_detector.detect(frame)
            )

        # ====================================================
        # DRAW YOLO OBJECTS
        # ====================================================

        phone_detected = False

        for det in cached_detections:

            name = det["name"]

            conf = det["confidence"]

            bbox = det["bbox"]

            x1, y1, x2, y2 = [
                int(v)
                for v in bbox
            ]

            if name == "cell phone":

                phone_detected = True

                color = (
                    0,
                    0,
                    255
                )

            else:

                color = (
                    0,
                    255,
                    255
                )

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                annotated_frame,
                f"{name.upper()} {conf:.0%}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        # ====================================================
        # 4. BEHAVIOR ANALYSIS
        # ====================================================

        behavior_res = (
            beh_detector.analyze(
                face_rect,

                eye_result.get(
                    "eye_status",
                    "UNKNOWN"
                ),

                eye_result.get(
                    "drowsiness",
                    "NORMAL"
                ),

                yawn_active,

                head_dir,

                cached_detections
            )
        )

        # ====================================================
        # IMPORTANT:
        # READ EYE INFORMATION DIRECTLY
        # ====================================================

        eye_status = eye_result.get(
            "eye_status",
            "UNKNOWN"
        )

        drowsiness_status = eye_result.get(
            "drowsiness",
            "NORMAL"
        )

        closed_eye_frames = eye_result.get(
            "closed_eye_frames",
            0
        )

        # ====================================================
        # 5. RISK SCORE
        # ====================================================

        risk_score, risk_lvl, risk_reasons = (
            r_engine.compute(

                behavior_res,

                drowsiness_status,

                eye_status,

                yawn_active
            )
        )

        # ====================================================
        # 6. ALERT ENGINE
        # ====================================================

        alerts = a_engine.check_alerts(

            behavior_res["behavior"],

            behavior_res["attention"],

            behavior_res["distraction"],

            risk_score,

            risk_lvl,

            behavior_res["phone_usage"]
        )

        # ====================================================
        # 7. RELIABLE SAFETY ALARM LOGIC
        # ====================================================

        alarm_required = False

        alarm_reason = ""

        # ----------------------------------------------------
        # CONDITION 1:
        # PHONE + CLOSED EYES
        # ----------------------------------------------------

        critical_phone_drowsiness = (
            driver_detected
            and
            phone_detected
            and
            closed_eye_frames >= CRITICAL_CLOSED_EYE_FRAMES
        )

        if critical_phone_drowsiness:

            alarm_required = True

            alarm_reason = (
                "🚨 PHONE + CLOSED EYES"
            )

        # ----------------------------------------------------
        # CONDITION 2:
        # SEVERE DROWSINESS
        # ----------------------------------------------------

        elif (
            driver_detected
            and
            (
                drowsiness_status
                == "SEVERELY_DROWSY"
            )
        ):

            alarm_required = True

            alarm_reason = (
                "🚨 SEVERE DROWSINESS"
            )

        # ----------------------------------------------------
        # CONDITION 3:
        # LONG EYE CLOSURE
        # ----------------------------------------------------

        elif (
            driver_detected
            and
            eye_status == "CLOSED"
            and
            closed_eye_frames
            >= CLOSED_EYE_ALARM_FRAMES
        ):

            alarm_required = True

            alarm_reason = (
                "🚨 PROLONGED EYE CLOSURE"
            )

        # ----------------------------------------------------
        # CONDITION 4:
        # BEHAVIOR DETECTOR REQUEST
        # ----------------------------------------------------

        elif (
            driver_detected
            and
            behavior_res.get(
                "alarm_required",
                False
            )
        ):

            alarm_required = True

            alarm_reason = (
                behavior_res.get(
                    "distraction",
                    "SAFETY WARNING"
                )
            )

        # ====================================================
        # START / STOP SIREN
        # ====================================================

        if alarm_required:

            alarm_active = (
                activate_safety_alarm(
                    alarm,
                    alarm_reason
                )
            )

        else:

            deactivate_safety_alarm(
                alarm
            )

            alarm_active = False

        # ====================================================
        # 8. MULTIPLE FACES
        # ====================================================

        if face_count > 1:

            cv2.putText(
                annotated_frame,
                "MULTIPLE PEOPLE DETECTED",
                (20, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ====================================================
        # DRIVER STATUS
        # ====================================================

        cv2.putText(

            annotated_frame,

            (
                "DRIVER: DETECTED"
                if driver_detected
                else
                "DRIVER: NOT DETECTED"
            ),

            (20, 130),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (
                (0, 255, 0)
                if driver_detected
                else
                (0, 0, 255)
            ),

            2
        )

        # ====================================================
        # RISK COLORS
        # ====================================================

        color_map = {

            "SAFE":
                (0, 255, 0),

            "LOW RISK":
                (0, 255, 0),

            "CAUTION":
                (0, 255, 255),

            "HIGH RISK":
                (0, 165, 255),

            "CRITICAL":
                (0, 0, 255)
        }

        risk_color = color_map.get(
            risk_lvl,
            (255, 255, 255)
        )

        # ====================================================
        # BEHAVIOR OVERLAY
        # ====================================================

        cv2.putText(

            annotated_frame,

            (
                f"BEHAVIOR: "
                f"{behavior_res['behavior'].replace('_', ' ')}"
            ),

            (20, 190),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )

        # ====================================================
        # RISK OVERLAY
        # ====================================================

        cv2.putText(

            annotated_frame,

            f"RISK: {risk_score} ({risk_lvl})",

            (20, 220),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            risk_color,

            2
        )

        # ====================================================
        # ALARM OVERLAY
        # ====================================================

        if alarm_required:

            cv2.rectangle(

                annotated_frame,

                (10, 270),

                (630, 340),

                (0, 0, 255),

                -1
            )

            cv2.putText(

                annotated_frame,

                "!!! SAFETY SIREN ACTIVE !!!",

                (125, 300),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (255, 255, 255),

                2
            )

            cv2.putText(

                annotated_frame,

                alarm_reason,

                (150, 325),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2
            )

        # ====================================================
        # PERFORMANCE
        # ====================================================

        latency_ms = (
            time.time()
            - start_time
        ) * 1000

        fps = eye_result.get(
            "fps",
            0.0
        )

        # ====================================================
        # UPDATE LIVE STATUS
        # ====================================================

        latest_status.update({

            "camera":
                "connected",

            "driverDetected":
                driver_detected,

            "eyeStatus":
                eye_status,

            "leftEye":
                eye_result.get(
                    "left_eye",
                    "UNKNOWN"
                ),

            "rightEye":
                eye_result.get(
                    "right_eye",
                    "UNKNOWN"
                ),

            "leftConfidence":
                eye_result.get(
                    "left_confidence",
                    0.0
                ),

            "rightConfidence":
                eye_result.get(
                    "right_confidence",
                    0.0
                ),

            "closedEyeFrames":
                closed_eye_frames,

            "drowsiness":
                drowsiness_status,

            "yawn":
                yawn_active,

            "yawnCount":
                yawn_count_val,

            "headDirection":
                head_dir,

            "attention":
                behavior_res["attention"],

            "currentBehavior":
                behavior_res["behavior"],

            "distraction":
                behavior_res["distraction"],

            "riskScore":
                risk_score,

            "riskLevel":
                risk_lvl,

            "riskReasons":
                risk_reasons,

            "phoneDetected":
                phone_detected,

            "phoneUsage":
                behavior_res["phone_usage"],

            "objects":
                [
                    {
                        "name":
                            d["name"],

                        "confidence":
                            d["confidence"]
                    }

                    for d in cached_detections
                ],

            "alerts":
                alerts,

            # ALARM STATUS
            "alarmActive":
                alarm_active,

            "alarmReason":
                alarm_reason,

            "latency_ms":
                round(
                    latency_ms,
                    1
                ),

            "fps":
                round(
                    fps,
                    1
                ),

            "eye_model_loaded":
                eye_processor.engine.model_loaded,

            "yawn_model_loaded":
                y_engine.model_loaded,

            "object_detector_status":
                (
                    "ACTIVE"
                    if obj_detector.is_loaded
                    else "UNAVAILABLE"
                ),

            "head_pose_status":
                (
                    "ACTIVE"
                    if hp_estimator.is_loaded
                    else "UNAVAILABLE"
                )
        })

        # ====================================================
        # ENCODE FRAME
        # ====================================================

        success, buffer = cv2.imencode(
            '.jpg',
            annotated_frame
        )

        if not success:

            frame_bytes = (
                cam.get_jpeg_frame()
            )

        else:

            frame_bytes = (
                buffer.tobytes()
            )

        # ====================================================
        # STREAM FRAME
        # ====================================================

        yield (

            b'--frame\r\n'

            b'Content-Type: image/jpeg\r\n\r\n'

            + frame_bytes

            + b'\r\n'
        )


# ============================================================
# ROUTES
# ============================================================

@app.route('/')
@login_required
def index():

    logger.info(
        "Serving dashboard index page."
    )

    return render_template(
        'dashboard.html'
    )


@app.route('/video_feed')
@login_required
def video_feed():

    logger.info(
        "Webcam video stream requested."
    )

    return Response(

        generate_frames(),

        mimetype=(
            'multipart/x-mixed-replace; '
            'boundary=frame'
        )
    )


@app.route('/health')
@login_required
def health():

    cam = get_camera_manager()

    camera_status = (
        "connected"
        if cam.is_connected()
        else
        "not_connected"
    )

    return jsonify({

        "status":
            "running",

        "camera":
            camera_status,

        "fps":
            latest_status.get(
                "fps",
                0.0
            ),

        "eyeStatus":
            latest_status.get(
                "eyeStatus",
                "UNKNOWN"
            ),

        "leftEye":
            latest_status.get(
                "leftEye",
                "UNKNOWN"
            ),

        "rightEye":
            latest_status.get(
                "rightEye",
                "UNKNOWN"
            ),

        "leftConfidence":
            latest_status.get(
                "leftConfidence",
                0.0
            ),

        "rightConfidence":
            latest_status.get(
                "rightConfidence",
                0.0
            ),

        "drowsiness":
            latest_status.get(
                "drowsiness",
                "NORMAL"
            ),

        "closedEyeFrames":
            latest_status.get(
                "closedEyeFrames",
                0
            ),

        "statusMessage":
            latest_status.get(
                "distraction",
                "NONE"
            ),

        "alarmActive":
            latest_status.get(
                "alarmActive",
                False
            ),

        "alarmReason":
            latest_status.get(
                "alarmReason",
                ""
            )
    })


@app.route('/api/status')
@login_required
def api_status():

    return jsonify(
        latest_status
    )


# ============================================================
# PORT FINDER
# ============================================================

def find_available_port(
    host,
    preferred_port
):

    bind_host = (
        "127.0.0.1"
        if host == "0.0.0.0"
        else host
    )

    s = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    )

    try:

        s.bind(
            (
                bind_host,
                preferred_port
            )
        )

        s.close()

        return preferred_port

    except OSError:

        s.close()

        logger.warning(
            "Preferred port "
            f"{preferred_port} "
            "is already occupied. "
            "Finding next available port..."
        )

        s_free = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM
        )

        s_free.bind(
            (
                bind_host,
                0
            )
        )

        free_port = (
            s_free.getsockname()[1]
        )

        s_free.close()

        return free_port


# ============================================================
# APPLICATION SHUTDOWN
# ============================================================

@atexit.register
def shutdown():

    global camera_manager
    global head_pose_estimator
    global alarm_manager

    # Stop siren first
    if alarm_manager is not None:

        logger.info(
            "Application shutdown: "
            "Stopping safety alarm."
        )

        try:
            alarm_manager.cleanup()
        except Exception as exc:
            logger.error(
                f"Alarm cleanup failed: {exc}"
            )

        alarm_manager = None

    # Release camera
    if camera_manager is not None:

        logger.info(
            "Application shutdown: "
            "Releasing camera manager resources."
        )

        camera_manager.release()

        camera_manager = None

    # Release head pose resources
    if head_pose_estimator is not None:

        head_pose_estimator.release()

        head_pose_estimator = None


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':

    logger.info(
        "Starting Driver Safety & "
        "Behavior Monitoring System..."
    )

    run_port = find_available_port(
        config.HOST,
        config.PORT
    )

    run_url = (
        f"http://127.0.0.1:{run_port}"
        if config.HOST == "0.0.0.0"
        else
        f"http://{config.HOST}:{run_port}"
    )

    logger.info(
        f"Server configured to run at {run_url}"
    )

    print(
        "\n=================================================="
    )

    print(
        f"  SERVER ACTIVE: {run_url}"
    )

    print(
        "==================================================\n"
    )

    app.run(

        host=config.HOST,

        port=run_port,

        debug=config.DEBUG,

        use_reloader=False
    )