import time
import logging
import config

logger = logging.getLogger("AlertEngine")

class AlertEngine:
    def __init__(self):
        # Keeps track of last trigger times for each alert type
        # Dict mapping alert_type -> float (timestamp)
        self.last_triggered = {}
        
    def check_alerts(self, behavior, attention, distraction, risk_score, risk_level, phone_usage):
        """
        Evaluates current metrics and returns any active alerts if they pass the cooldown checks.
        """
        cooldowns = getattr(config, "ALERT_COOLDOWNS", {})
        current_time = time.time()
        active_alerts = []

        # 1. Drowsiness Alert
        if distraction == "DROWSINESS":
            alert_name = "DROWSINESS DETECTED"
            cooldown = cooldowns.get("drowsiness", 5)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "CRITICAL",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": True
                })

        # 2. Phone Usage Alert
        if phone_usage:
            alert_name = "POSSIBLE PHONE USAGE"
            cooldown = cooldowns.get("phone", 5)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "CRITICAL",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": True
                })

        # 3. Looking Away / Distraction Alert
        elif distraction == "LOOKING AWAY":
            alert_name = "LOOKING AWAY FROM ROAD"
            cooldown = cooldowns.get("looking_away", 5)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "WARNING",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": False
                })

        # 4. General Distraction Alert
        elif attention == "DISTRACTED" and distraction != "NONE":
            alert_name = "DRIVER DISTRACTED"
            cooldown = cooldowns.get("distraction", 5)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "WARNING",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": False
                })

        # 5. Critical Risk Alert
        if risk_level == "CRITICAL" or risk_score >= 80:
            alert_name = "CRITICAL DRIVER RISK"
            cooldown = cooldowns.get("risk", 7)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "CRITICAL",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": True
                })

        # 6. Multiple Distractions Alert
        if distraction == "MULTIPLE DISTRACTIONS":
            alert_name = "MULTIPLE DISTRACTIONS"
            cooldown = cooldowns.get("distraction", 5)
            if self._should_trigger(alert_name, cooldown, current_time):
                active_alerts.append({
                    "name": alert_name,
                    "severity": "CRITICAL",
                    "timestamp": time.strftime("%H:%M:%S"),
                    "sound": True
                })

        return active_alerts

    def _should_trigger(self, alert_name, cooldown, current_time):
        """
        Helper to check if the alert can trigger based on the last trigger timestamp.
        """
        last_time = self.last_triggered.get(alert_name, 0.0)
        if current_time - last_time >= cooldown:
            self.last_triggered[alert_name] = current_time
            logger.info(f"Alert triggered: {alert_name}")
            return True
        return False
