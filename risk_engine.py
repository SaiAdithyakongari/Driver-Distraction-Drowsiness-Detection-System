import logging
import time
import config

logger = logging.getLogger("RiskEngine")

class RiskEngine:
    def __init__(self):
        self.risk_score = 0.0
        self.alpha_raise = 0.4  # Speed to raise the risk score (higher is faster)
        self.alpha_decay = 0.08  # Speed to decay the risk score (lower is slower/gradual)
        self.level_thresholds = {
            "SAFE": (0, 20),
            "LOW RISK": (21, 40),
            "CAUTION": (41, 60),
            "HIGH RISK": (61, 80),
            "CRITICAL": (81, 100)
        }

    def compute(self, behavior_results, drowsiness_state, eye_status, yawn_active):
        """
        Calculates the risk score, risk level, and explanations.
        """
        weights = getattr(config, "RISK_WEIGHTS", {})
        active_reasons = []
        target_risk = 0.0

        # Calculate risk contributors
        if behavior_results.get("behavior") == "UNKNOWN":
            # No driver detected
            return 0.0, "UNKNOWN", ["No driver detected"]

        # Looking away
        if behavior_results.get("behavior") in ["LOOKING_LEFT", "LOOKING_RIGHT", "LOOKING_DOWN", "LOOKING_UP"]:
            target_risk += weights.get("looking_away", 20)
            active_reasons.append("Looking away from road")

        # Eyes closed
        if eye_status == "CLOSED":
            target_risk += weights.get("prolonged_eye_closure", 30)
            active_reasons.append("Eyes closed")

        # Drowsiness
        if drowsiness_state in ["DROWSY", "SEVERELY_DROWSY"]:
            target_risk += weights.get("drowsiness", 30)
            active_reasons.append("Driver drowsiness detected")

        # Yawning
        if yawn_active:
            target_risk += weights.get("yawning", 10)
            active_reasons.append("Driver yawning")

        # Possible phone usage
        if behavior_results.get("phone_usage"):
            target_risk += weights.get("possible_phone_usage", 35)
            active_reasons.append("Possible phone usage")

        # Drinking
        if behavior_results.get("drinking"):
            target_risk += weights.get("drinking", 20)
            active_reasons.append("Drinking behavior")

        # Multiple distractions check
        distraction_count = len(active_reasons)
        if distraction_count > 1:
            target_risk += weights.get("multiple_distractions", 30)
            active_reasons.append("Multiple distractions active")

        # Limit target risk to 100
        target_risk = min(100.0, target_risk)

        # Temporal smoothing
        if target_risk > self.risk_score:
            # Raise quickly
            self.risk_score = self.alpha_raise * target_risk + (1.0 - self.alpha_raise) * self.risk_score
        else:
            # Decay gradually
            self.risk_score = self.alpha_decay * target_risk + (1.0 - self.alpha_decay) * self.risk_score

        # Final bounds check
        self.risk_score = max(0.0, min(100.0, self.risk_score))
        rounded_score = int(round(self.risk_score))

        # Classify risk level
        risk_level = "SAFE"
        for level, (low, high) in self.level_thresholds.items():
            if low <= rounded_score <= high:
                risk_level = level
                break

        if not active_reasons:
            active_reasons.append("Focused driving behavior")

        return rounded_score, risk_level, active_reasons
