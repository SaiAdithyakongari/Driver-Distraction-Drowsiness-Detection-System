import logging
import os
import time

import cv2
import numpy as np
import tensorflow as tf

import config

logger = logging.getLogger("EyeDetection")


class EyeStatusTracker:
    """Tracks prolonged eye closure while avoiding false drowsiness."""

    def __init__(self, closed_threshold=None):
        self.closed_threshold = (
            config.EYE_CLOSED_FRAMES
            if closed_threshold is None
            else closed_threshold
        )

        self.closed_eye_frames = 0
        self.open_eye_frames = 0

        self.status = "NORMAL"

        self.last_left_state = "UNKNOWN"
        self.last_right_state = "UNKNOWN"

        # How many consecutive frames with missing eye detection
        # can temporarily preserve the previous state.
        self.missing_eye_frames = 0
        self.max_missing_eye_frames = 5

    def update(self, left_state, right_state):
        """
        Update eye state.

        CLOSED + CLOSED:
            Increase closed-eye counter.

        OPEN + OPEN:
            Reset closed-eye counter.

        UNKNOWN:
            Temporarily preserve previous state.
        """

        both_closed = (
            left_state == "CLOSED"
            and right_state == "CLOSED"
        )

        both_open = (
            left_state == "OPEN"
            and right_state == "OPEN"
        )

        unknown_state = (
            left_state == "UNKNOWN"
            or right_state == "UNKNOWN"
        )

        if both_closed:

            self.closed_eye_frames += 1
            self.open_eye_frames = 0
            self.missing_eye_frames = 0

        elif both_open:

            self.open_eye_frames += 1
            self.closed_eye_frames = max(
                0,
                self.closed_eye_frames - 2
            )
            self.missing_eye_frames = 0

        elif unknown_state:

            self.missing_eye_frames += 1

            # Do not immediately reset closed-eye tracking.
            # This is important because Haar Cascade may temporarily
            # lose the eyes when they are closing.
            if (
                self.missing_eye_frames
                <= self.max_missing_eye_frames
            ):

                pass

            else:

                self.closed_eye_frames = max(
                    0,
                    self.closed_eye_frames - 1
                )

        else:

            self.open_eye_frames += 1

            self.closed_eye_frames = max(
                0,
                self.closed_eye_frames - 1
            )

            self.missing_eye_frames = 0

        self.last_left_state = left_state
        self.last_right_state = right_state

        if (
            self.closed_eye_frames
            >= self.closed_threshold
        ):

            self.status = "DROWSY"

        else:

            self.status = "NORMAL"

        return self.status

    def reset(self):
        """Reset eye tracking when the driver is no longer visible."""

        self.closed_eye_frames = 0
        self.open_eye_frames = 0
        self.missing_eye_frames = 0

        self.status = "NORMAL"

        self.last_left_state = "UNKNOWN"
        self.last_right_state = "UNKNOWN"


def preprocess_eye_image(image):
    """Preprocess eye image for the existing CNN model."""

    if image is None:
        return None

    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image

    resized = cv2.resize(
        gray,
        config.EYE_IMAGE_SIZE
    )

    resized = resized.astype(
        np.float32
    )

    expanded = np.expand_dims(
        resized,
        axis=(0, -1)
    )

    return expanded


class EyeInferenceEngine:
    """Loads and runs the trained eye CNN."""

    def __init__(self, model_path=None):

        self.model_path = (
            model_path
            or os.path.join(
                config.BASE_DIR,
                "models",
                "eye_model.keras"
            )
        )

        self.model = None
        self.model_loaded = False
        self.last_error = None

    def load_model(self):

        if self.model_loaded:
            return True

        if not os.path.exists(
            self.model_path
        ):

            self.last_error = (
                f"Model file not found: "
                f"{self.model_path}"
            )

            logger.error(
                self.last_error
            )

            return False

        try:

            self.model = (
                tf.keras.models.load_model(
                    self.model_path
                )
            )

            self.model_loaded = True
            self.last_error = None

            logger.info(
                "Eye CNN loaded successfully "
                "from %s",
                self.model_path
            )

            return True

        except Exception as exc:

            self.last_error = str(exc)

            logger.exception(
                "Failed to load eye CNN model: %s",
                exc
            )

            return False

    def predict(self, eye_image):

        if not self.load_model():

            return (
                None,
                0.0,
                self.last_error
            )

        try:

            processed = (
                preprocess_eye_image(
                    eye_image
                )
            )

            if processed is None:

                return (
                    None,
                    0.0,
                    "invalid_eye_crop"
                )

            prediction_prob = (
                self.model.predict(
                    processed,
                    verbose=0
                )[0][0]
            )

            if prediction_prob >= 0.5:

                label = "OPEN"

                confidence = float(
                    prediction_prob * 100.0
                )

            else:

                label = "CLOSED"

                confidence = float(
                    (1.0 - prediction_prob)
                    * 100.0
                )

            return (
                label,
                confidence,
                None
            )

        except Exception as exc:

            logger.exception(
                "Eye CNN prediction error: %s",
                exc
            )

            return (
                None,
                0.0,
                str(exc)
            )


class EyeDetectionProcessor:
    """
    Detects face, locates eyes and classifies
    eye state using the trained CNN.
    """

    def __init__(self):

        self.engine = (
            EyeInferenceEngine()
        )

        self.tracker = (
            EyeStatusTracker()
        )

        self.face_cascade = (
            cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )
        )

        self.eye_cascade = (
            cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_eye.xml"
            )
        )

        self.last_result = {

            "eye_status": "UNKNOWN",

            "left_eye": "UNKNOWN",

            "right_eye": "UNKNOWN",

            "left_confidence": 0.0,

            "right_confidence": 0.0,

            "drowsiness": "NORMAL",

            "closed_eye_frames": 0,

            "fps": 0.0,

            "status_message":
                "Waiting for detection...",

            "face_rect": None,

            "face_count": 0,
        }

        self._last_frame_time = (
            time.time()
        )

        self._frame_count = 0

    def _detect_faces(self, gray_frame):

        return self.face_cascade.detectMultiScale(

            gray_frame,

            scaleFactor=1.1,

            minNeighbors=6,

            minSize=(80, 80),
        )

    def _detect_eyes(self, face_gray):

        return self.eye_cascade.detectMultiScale(

            face_gray,

            scaleFactor=1.1,

            minNeighbors=5,

            minSize=(20, 20),
        )

    def _update_fps(self):

        self._frame_count += 1

        current_time = time.time()

        elapsed = (
            current_time
            - self._last_frame_time
        )

        if elapsed > 0:

            fps = (
                1.0 / elapsed
            )

        else:

            fps = 0.0

        self._last_frame_time = (
            current_time
        )

        self.last_result["fps"] = round(
            fps,
            1
        )

    def process_frame(self, frame):

        # =====================================================
        # CAMERA UNAVAILABLE
        # =====================================================

        if frame is None:

            self.tracker.reset()

            self.last_result.update({

                "status_message":
                    "WEBCAM UNAVAILABLE",

                "left_eye":
                    "UNKNOWN",

                "right_eye":
                    "UNKNOWN",

                "eye_status":
                    "UNKNOWN",

                "drowsiness":
                    "NORMAL",

                "closed_eye_frames":
                    0,

                "face_rect":
                    None,

                "face_count":
                    0,
            })

            return (
                None,
                self.last_result
            )

        # =====================================================
        # PREPROCESS FRAME
        # =====================================================

        frame = cv2.resize(
            frame,
            (640, 480)
        )

        annotated = frame.copy()

        gray_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # =====================================================
        # FACE DETECTION
        # =====================================================

        faces = self._detect_faces(
            gray_frame
        )

        if len(faces) == 0:

            # No face means we cannot safely say
            # that the driver is drowsy.
            self.tracker.reset()

            self.last_result.update({

                "status_message":
                    "NO FACE DETECTED",

                "left_eye":
                    "NOT DETECTED",

                "right_eye":
                    "NOT DETECTED",

                "eye_status":
                    "NOT DETECTED",

                "drowsiness":
                    "NORMAL",

                "closed_eye_frames":
                    0,

                "face_rect":
                    None,

                "face_count":
                    0,
            })

            cv2.putText(

                annotated,

                "NO FACE DETECTED",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 0, 255),

                2
            )

            self._update_fps()

            return (
                annotated,
                self.last_result
            )

        # =====================================================
        # SELECT MAIN DRIVER FACE
        # =====================================================

        face = max(
            faces,
            key=lambda rect:
                rect[2] * rect[3]
        )

        x, y, w, h = face

        self.last_result.update({

            "face_rect": (
                int(x),
                int(y),
                int(w),
                int(h)
            ),

            "face_count":
                len(faces)
        })

        cv2.rectangle(

            annotated,

            (x, y),

            (x + w, y + h),

            (0, 255, 0),

            2
        )

        # =====================================================
        # EYE DETECTION
        # =====================================================

        face_gray = gray_frame[
            y:y + h,
            x:x + w
        ]

        eyes = self._detect_eyes(
            face_gray
        )

        # =====================================================
        # IMPORTANT:
        # EYES TEMPORARILY NOT DETECTED
        # =====================================================

        if len(eyes) < 2:

            # Do NOT immediately call this DROWSY.
            #
            # Haar Cascade can lose the eyes when:
            # - eyes are closing
            # - lighting changes
            # - driver moves
            # - face angle changes
            #
            # Preserve a short previous state.

            previous_left = (
                self.tracker.last_left_state
            )

            previous_right = (
                self.tracker.last_right_state
            )

            if (
                previous_left == "CLOSED"
                and previous_right == "CLOSED"
                and
                self.tracker.closed_eye_frames > 0
            ):

                display_status = "CLOSED"

            else:

                display_status = "NOT DETECTED"

            self.tracker.update(
                "UNKNOWN",
                "UNKNOWN"
            )

            self.last_result.update({

                "status_message":
                    "EYES NOT DETECTED",

                "left_eye":
                    (
                        previous_left
                        if previous_left != "UNKNOWN"
                        else "NOT DETECTED"
                    ),

                "right_eye":
                    (
                        previous_right
                        if previous_right != "UNKNOWN"
                        else "NOT DETECTED"
                    ),

                "eye_status":
                    display_status,

                "drowsiness":
                    self.tracker.status,

                "closed_eye_frames":
                    self.tracker.closed_eye_frames,
            })

            cv2.putText(

                annotated,

                "EYES NOT DETECTED",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 165, 255),

                2
            )

            cv2.putText(

                annotated,

                f"Eye State: {display_status}",

                (20, 75),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2
            )

            cv2.putText(

                annotated,

                f"Closed Frames: "
                f"{self.tracker.closed_eye_frames}",

                (20, 105),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2
            )

            self._update_fps()

            return (
                annotated,
                self.last_result
            )

        # =====================================================
        # SORT EYES LEFT → RIGHT
        # =====================================================

        sorted_eyes = sorted(
            eyes,
            key=lambda rect: rect[0]
        )

        left_eye = sorted_eyes[0]

        right_eye = sorted_eyes[-1]

        # =====================================================
        # LEFT EYE COORDINATES
        # =====================================================

        left_x = (
            x + left_eye[0]
        )

        left_y = (
            y + left_eye[1]
        )

        left_w = left_eye[2]

        left_h = left_eye[3]

        # =====================================================
        # RIGHT EYE COORDINATES
        # =====================================================

        right_x = (
            x + right_eye[0]
        )

        right_y = (
            y + right_eye[1]
        )

        right_w = right_eye[2]

        right_h = right_eye[3]

        # =====================================================
        # DRAW EYE BOXES
        # =====================================================

        cv2.rectangle(

            annotated,

            (left_x, left_y),

            (
                left_x + left_w,
                left_y + left_h
            ),

            (255, 0, 0),

            2
        )

        cv2.rectangle(

            annotated,

            (right_x, right_y),

            (
                right_x + right_w,
                right_y + right_h
            ),

            (255, 0, 0),

            2
        )

        # =====================================================
        # CREATE EYE CROPS
        # =====================================================

        left_crop = frame[
            left_y:left_y + left_h,
            left_x:left_x + left_w
        ]

        right_crop = frame[
            right_y:right_y + right_h,
            right_x:right_x + right_w
        ]

        # =====================================================
        # INVALID CROP
        # =====================================================

        if (
            left_crop.size == 0
            or right_crop.size == 0
        ):

            self.tracker.update(
                "UNKNOWN",
                "UNKNOWN"
            )

            self.last_result.update({

                "status_message":
                    "INVALID EYE CROP",

                "eye_status":
                    "NOT DETECTED",

                "drowsiness":
                    self.tracker.status,

                "closed_eye_frames":
                    self.tracker.closed_eye_frames,
            })

            cv2.putText(

                annotated,

                "INVALID EYE CROP",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 165, 255),

                2
            )

            self._update_fps()

            return (
                annotated,
                self.last_result
            )

        # =====================================================
        # CNN PREDICTION
        # =====================================================

        left_label, left_confidence, left_error = (
            self.engine.predict(
                left_crop
            )
        )

        right_label, right_confidence, right_error = (
            self.engine.predict(
                right_crop
            )
        )

        # =====================================================
        # CNN ERROR
        # =====================================================

        if left_error or right_error:

            self.tracker.update(
                "UNKNOWN",
                "UNKNOWN"
            )

            self.last_result.update({

                "status_message":
                    left_error
                    or right_error,

                "left_eye":
                    "UNKNOWN",

                "right_eye":
                    "UNKNOWN",

                "eye_status":
                    "UNKNOWN",

                "drowsiness":
                    self.tracker.status,

                "closed_eye_frames":
                    self.tracker.closed_eye_frames,
            })

            cv2.putText(

                annotated,

                "CNN ERROR",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 0, 255),

                2
            )

            self._update_fps()

            return (
                annotated,
                self.last_result
            )

        # =====================================================
        # FINAL EYE STATES
        # =====================================================

        left_state = (
            left_label
            if left_label is not None
            else "UNKNOWN"
        )

        right_state = (
            right_label
            if right_label is not None
            else "UNKNOWN"
        )

        # =====================================================
        # UPDATE TRACKER
        # =====================================================

        self.tracker.update(
            left_state,
            right_state
        )

        # =====================================================
        # DETERMINE OVERALL EYE STATUS
        # =====================================================

        if (
            left_state == "OPEN"
            and right_state == "OPEN"
        ):

            eye_status = "OPEN"

        elif (
            left_state == "CLOSED"
            and right_state == "CLOSED"
        ):

            eye_status = "CLOSED"

        elif (
            left_state == "UNKNOWN"
            or right_state == "UNKNOWN"
        ):

            eye_status = "NOT DETECTED"

        else:

            # One eye open, one closed.
            #
            # Do not immediately call this drowsiness.
            eye_status = "PARTIAL"

        # =====================================================
        # UPDATE RESULT
        # =====================================================

        self.last_result.update({

            "eye_status":
                eye_status,

            "left_eye":
                left_state,

            "right_eye":
                right_state,

            "left_confidence":
                round(
                    float(left_confidence),
                    1
                ),

            "right_confidence":
                round(
                    float(right_confidence),
                    1
                ),

            "drowsiness":
                self.tracker.status,

            "closed_eye_frames":
                self.tracker.closed_eye_frames,

            "status_message":
                (
                    f"Left {left_state} • "
                    f"Right {right_state}"
                ),
        })

        # =====================================================
        # DRAW INFORMATION
        # =====================================================

        cv2.putText(

            annotated,

            (
                f"Left: {left_state} "
                f"({left_confidence:.0f}%)"
            ),

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )

        cv2.putText(

            annotated,

            (
                f"Right: {right_state} "
                f"({right_confidence:.0f}%)"
            ),

            (20, 70),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )

        # Eye status color

        if eye_status == "OPEN":

            status_color = (
                0,
                255,
                0
            )

        elif eye_status == "CLOSED":

            status_color = (
                0,
                0,
                255
            )

        else:

            status_color = (
                0,
                165,
                255
            )

        cv2.putText(

            annotated,

            f"Eye Status: {eye_status}",

            (20, 100),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            status_color,

            2
        )

        cv2.putText(

            annotated,

            (
                f"Closed Frames: "
                f"{self.tracker.closed_eye_frames}"
            ),

            (20, 130),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )

        cv2.putText(

            annotated,

            f"Drowsiness: {self.tracker.status}",

            (20, 160),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (
                (0, 0, 255)
                if self.tracker.status == "DROWSY"
                else
                (0, 255, 0)
            ),

            2
        )

        # =====================================================
        # FPS
        # =====================================================

        self._update_fps()

        cv2.putText(

            annotated,

            (
                f"FPS: "
                f"{self.last_result['fps']:.1f}"
            ),

            (20, 190),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )

        return (
            annotated,
            self.last_result
        )