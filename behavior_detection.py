import logging
import time
import math

logger = logging.getLogger("BehaviorDetection")


class BehaviorDetector:

    def __init__(self):

        # ---------------------------------------------------------
        # Current state
        # ---------------------------------------------------------

        self.last_state_change = time.time()

        self.current_behavior = "FOCUSED"
        self.current_attention = "FOCUSED"
        self.current_distraction = "NONE"

        # ---------------------------------------------------------
        # Temporal counters
        # ---------------------------------------------------------

        self.phone_usage_frames = 0
        self.drinking_frames = 0
        self.looking_away_frames = 0
        self.closed_eye_frames = 0
        self.yawn_frames = 0

        # ---------------------------------------------------------
        # Safety state
        # ---------------------------------------------------------

        self.critical_phone_drowsiness = False

    def analyze(
        self,
        face_rect,
        eye_status,
        drowsiness,
        yawn_active,
        head_direction,
        detections
    ):

        """
        Driver behavior and safety analysis.

        Siren conditions:

        1. Closed eyes for sustained period
        2. Severe drowsiness
        3. Cell phone usage
        4. Cell phone + closed eyes
        5. Drinking
        6. Looking away for sustained period
        7. Yawning for sustained period

        Normal short blinking does NOT trigger the siren.
        """

        # =========================================================
        # CONFIGURATION
        # =========================================================

        # Normal blink protection
        CLOSED_EYE_ALARM_FRAMES = 20

        # Critical phone + eyes closed
        CRITICAL_PHONE_EYE_FRAMES = 10

        # Phone usage
        PHONE_ALARM_FRAMES = 3

        # Drinking
        DRINKING_ALARM_FRAMES = 5

        # Looking away
        LOOKING_AWAY_ALARM_FRAMES = 15

        # Yawning
        YAWN_ALARM_FRAMES = 10

        # =========================================================
        # 1. DRIVER NOT DETECTED
        # =========================================================

        if (
            face_rect is None
            or face_rect[2] <= 0
            or face_rect[3] <= 0
        ):

            self.current_behavior = "UNKNOWN"
            self.current_attention = "UNKNOWN"
            self.current_distraction = "NONE"

            self.critical_phone_drowsiness = False

            self.closed_eye_frames = 0
            self.phone_usage_frames = 0
            self.drinking_frames = 0
            self.looking_away_frames = 0
            self.yawn_frames = 0

            return {
                "behavior": "UNKNOWN",
                "attention": "UNKNOWN",
                "distraction": "NONE",

                "phone_detected": False,
                "phone_usage": False,
                "drinking": False,

                "critical_phone_drowsiness": False,

                "alarm_required": False,

                "alarm_reason": "",

                "risk_score": 0
            }

        # =========================================================
        # FACE INFORMATION
        # =========================================================

        fx, fy, fw, fh = face_rect

        face_center_x = fx + fw / 2
        face_center_y = fy + fh / 2

        # =========================================================
        # OBJECT STATES
        # =========================================================

        phone_detected = False
        phone_usage = False
        drinking = False

        # =========================================================
        # YOLO OBJECT ANALYSIS
        # =========================================================

        for det in detections:

            name = det.get(
                "name",
                ""
            )

            bbox = det.get(
                "bbox",
                []
            )

            if len(bbox) != 4:
                continue

            bx1, by1, bx2, by2 = bbox

            box_center_x = (
                bx1 + bx2
            ) / 2

            box_center_y = (
                by1 + by2
            ) / 2

            distance = math.sqrt(

                (
                    face_center_x
                    -
                    box_center_x
                ) ** 2

                +

                (
                    face_center_y
                    -
                    box_center_y
                ) ** 2
            )

            # =====================================================
            # CELL PHONE
            # =====================================================

            if name == "cell phone":

                phone_detected = True

                phone_threshold = (
                    max(fw, fh) * 1.8
                )

                if (
                    distance < phone_threshold

                    or

                    head_direction in [
                        "DOWN",
                        "LEFT",
                        "RIGHT"
                    ]
                ):

                    phone_usage = True

            # =====================================================
            # BOTTLE / CUP
            # =====================================================

            elif name in [
                "bottle",
                "cup"
            ]:

                drinking_threshold = (
                    max(fw, fh) * 1.5
                )

                if (
                    distance
                    <
                    drinking_threshold
                ):

                    drinking = True

        # =========================================================
        # 2. CLOSED EYES
        # =========================================================

        if eye_status == "CLOSED":

            self.closed_eye_frames += 1

        else:

            self.closed_eye_frames = 0

        # =========================================================
        # 3. PHONE TRACKING
        # =========================================================

        if phone_usage:

            self.phone_usage_frames += 1

        else:

            self.phone_usage_frames = max(
                0,
                self.phone_usage_frames - 1
            )

        # =========================================================
        # 4. DRINKING TRACKING
        # =========================================================

        if drinking:

            self.drinking_frames += 1

        else:

            self.drinking_frames = max(
                0,
                self.drinking_frames - 1
            )

        # =========================================================
        # 5. LOOKING AWAY TRACKING
        # =========================================================

        if head_direction not in [
            "FORWARD",
            "UNKNOWN"
        ]:

            self.looking_away_frames += 1

        else:

            self.looking_away_frames = max(
                0,
                self.looking_away_frames - 1
            )

        # =========================================================
        # 6. YAWN TRACKING
        # =========================================================

        if yawn_active:

            self.yawn_frames += 1

        else:

            self.yawn_frames = max(
                0,
                self.yawn_frames - 1
            )

        # =========================================================
        # 7. CRITICAL PHONE + CLOSED EYES
        # =========================================================

        critical_phone_drowsiness = (

            phone_detected

            and

            self.closed_eye_frames
            >=
            CRITICAL_PHONE_EYE_FRAMES
        )

        self.critical_phone_drowsiness = (
            critical_phone_drowsiness
        )

        # =========================================================
        # 8. RISK SCORE
        # =========================================================

        risk_score = 0

        # Drowsiness
        if drowsiness == "DROWSY":

            risk_score += 35

        elif drowsiness == "SEVERELY_DROWSY":

            risk_score += 50

        # Closed eyes
        if (
            self.closed_eye_frames
            >= 5
        ):

            risk_score += 30

        # Phone
        if phone_detected:

            risk_score += 20

        # Phone usage
        if phone_usage:

            risk_score += 10

        # Drinking
        if drinking:

            risk_score += 20

        # Looking away
        if head_direction not in [
            "FORWARD",
            "UNKNOWN"
        ]:

            risk_score += 20

        # Yawning
        if yawn_active:

            risk_score += 15

        # Critical combination
        if critical_phone_drowsiness:

            risk_score += 30

        risk_score = min(
            risk_score,
            100
        )

        # =========================================================
        # 9. DEFAULT STATE
        # =========================================================

        behavior = "FOCUSED"

        attention = "FOCUSED"

        distraction = "NONE"

        alarm_required = False

        alarm_reason = ""

        # =========================================================
        # 10. CRITICAL PHONE + CLOSED EYES
        # =========================================================

        if critical_phone_drowsiness:

            behavior = (
                "CRITICAL_PHONE_DROWSINESS"
            )

            attention = "CRITICAL"

            distraction = (
                "PHONE + DROWSINESS"
            )

            alarm_required = True

            alarm_reason = (
                "PHONE + CLOSED EYES"
            )

        # =========================================================
        # 11. SEVERE DROWSINESS
        # =========================================================

        elif (
            drowsiness
            ==
            "SEVERELY_DROWSY"
        ):

            behavior = (
                "SEVERELY_DROWSY"
            )

            attention = "DISTRACTED"

            distraction = "DROWSINESS"

            alarm_required = True

            alarm_reason = (
                "SEVERE DROWSINESS"
            )

        # =========================================================
        # 12. PROLONGED CLOSED EYES
        # =========================================================

        elif (
            self.closed_eye_frames
            >=
            CLOSED_EYE_ALARM_FRAMES
        ):

            behavior = "DROWSY"

            attention = "DISTRACTED"

            distraction = "DROWSINESS"

            alarm_required = True

            alarm_reason = (
                "PROLONGED EYE CLOSURE"
            )

        # =========================================================
        # 13. NORMAL DROWSINESS
        # =========================================================

        elif (
            drowsiness == "DROWSY"
            or
            self.closed_eye_frames >= 5
        ):

            behavior = "DROWSY"

            attention = "DISTRACTED"

            distraction = "DROWSINESS"

            # Normal drowsiness itself is not immediately
            # treated as a siren event unless sustained.

        # =========================================================
        # 14. PHONE USAGE
        # =========================================================

        elif (
            phone_usage
            and
            self.phone_usage_frames
            >=
            PHONE_ALARM_FRAMES
        ):

            behavior = (
                "POSSIBLE_PHONE_USAGE"
            )

            attention = "DISTRACTED"

            distraction = "PHONE USAGE"

            alarm_required = True

            alarm_reason = (
                "CELL PHONE USAGE"
            )

        # =========================================================
        # 15. DRINKING
        # =========================================================

        elif (
            drinking
            and
            self.drinking_frames
            >=
            DRINKING_ALARM_FRAMES
        ):

            behavior = "DRINKING"

            attention = "DISTRACTED"

            distraction = "DRINKING"

            alarm_required = True

            alarm_reason = (
                "DRINKING WHILE DRIVING"
            )

        # =========================================================
        # 16. LOOKING AWAY
        # =========================================================

        elif (
            head_direction
            not in [
                "FORWARD",
                "UNKNOWN"
            ]

            and

            self.looking_away_frames
            >=
            LOOKING_AWAY_ALARM_FRAMES
        ):

            attention = "DISTRACTED"

            alarm_required = True

            alarm_reason = (
                "PROLONGED LOOKING AWAY"
            )

            if head_direction == "LEFT":

                behavior = "LOOKING_LEFT"

                distraction = (
                    "LOOKING AWAY"
                )

            elif head_direction == "RIGHT":

                behavior = "LOOKING_RIGHT"

                distraction = (
                    "LOOKING AWAY"
                )

            elif head_direction == "DOWN":

                behavior = "LOOKING_DOWN"

                distraction = (
                    "LOOKING AWAY"
                )

            elif head_direction == "UP":

                behavior = "LOOKING_UP"

                distraction = (
                    "LOOKING AWAY"
                )

        # =========================================================
        # 17. YAWNING
        # =========================================================

        elif (
            yawn_active
            and
            self.yawn_frames
            >=
            YAWN_ALARM_FRAMES
        ):

            behavior = "DROWSY"

            attention = "DISTRACTED"

            distraction = "YAWNING"

            alarm_required = True

            alarm_reason = (
                "PROLONGED YAWNING"
            )

        # =========================================================
        # 18. CURRENT STATE
        # =========================================================

        self.current_behavior = behavior

        self.current_attention = attention

        self.current_distraction = (
            distraction
        )

        # =========================================================
        # 19. ALARM DEBUG
        # =========================================================

        if alarm_required:

            logger.warning(

                f"🚨 ALARM REQUIRED | "

                f"Reason: {alarm_reason} | "

                f"Behavior: {behavior} | "

                f"Distraction: {distraction}"
            )

        # =========================================================
        # 20. RETURN RESULT
        # =========================================================

        return {

            "behavior":
                behavior,

            "attention":
                attention,

            "distraction":
                distraction,

            "phone_detected":
                phone_detected,

            "phone_usage":
                phone_usage,

            "drinking":
                drinking,

            "critical_phone_drowsiness":
                critical_phone_drowsiness,

            "alarm_required":
                alarm_required,

            "alarm_reason":
                alarm_reason,

            "risk_score":
                risk_score,

            "closed_eye_frames":
                self.closed_eye_frames,

            "phone_usage_frames":
                self.phone_usage_frames,

            "drinking_frames":
                self.drinking_frames,

            "looking_away_frames":
                self.looking_away_frames,

            "yawn_frames":
                self.yawn_frames
        }