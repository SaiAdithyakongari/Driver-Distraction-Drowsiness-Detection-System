import os
import logging
import threading
import winsound
import time


logger = logging.getLogger("AlarmManager")


class AlarmManager:
    """
    Driver Safety Alarm Manager.

    Controls the siren used by the Driver Distraction &
    Drowsiness Detection System.

    Alarm levels:

        WARNING
            Short warning beep pattern.

        HIGH
            Repeated warning pattern.

        CRITICAL
            Continuous looping siren.

    The critical alarm is intended for conditions such as:

        CLOSED EYES + CELL PHONE
        SEVERE DROWSINESS
        PROLONGED EYE CLOSURE
    """

    def __init__(self):

        # ---------------------------------------------------------
        # Thread safety
        # ---------------------------------------------------------

        self._lock = threading.RLock()

        # ---------------------------------------------------------
        # Alarm state
        # ---------------------------------------------------------

        self.is_alarm_active = False

        self.current_level = "NONE"

        # ---------------------------------------------------------
        # Find project root
        #
        # driver_monitoring_system/
        #     utils/
        #         alarm_manager.py
        #     static/
        #         sounds/
        #             siren.wav
        # ---------------------------------------------------------

        project_root = os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

        # ---------------------------------------------------------
        # Sound directory
        # ---------------------------------------------------------

        self.sound_directory = os.path.join(
            project_root,
            "static",
            "sounds"
        )

        # ---------------------------------------------------------
        # Main siren
        # ---------------------------------------------------------

        self.siren_path = os.path.join(
            self.sound_directory,
            "siren.wav"
        )

        # Optional additional sounds.
        #
        # These are not required.
        # If they don't exist, the system uses the main siren.
        self.warning_path = os.path.join(
            self.sound_directory,
            "warning.wav"
        )

        self.critical_path = os.path.join(
            self.sound_directory,
            "critical_siren.wav"
        )

        # ---------------------------------------------------------
        # Log configuration
        # ---------------------------------------------------------

        logger.info(
            "AlarmManager initialized."
        )

        logger.info(
            f"Sound directory: {self.sound_directory}"
        )

        logger.info(
            f"Main siren: {self.siren_path}"
        )

        # ---------------------------------------------------------
        # Check main siren
        # ---------------------------------------------------------

        if os.path.isfile(self.siren_path):

            logger.info(
                "✅ Main siren sound found."
            )

        else:

            logger.error(
                "❌ Main siren sound NOT found!"
            )

            logger.error(
                f"Expected file:\n"
                f"{self.siren_path}"
            )

    # =========================================================
    # INTERNAL SOUND PLAYER
    # =========================================================

    def _play_sound(
        self,
        sound_path,
        loop=False
    ):
        """
        Play a WAV sound asynchronously.

        Returns:
            True  -> playback started
            False -> playback failed
        """

        if not os.path.isfile(sound_path):

            logger.error(
                f"Sound file not found: "
                f"{sound_path}"
            )

            return False

        try:

            flags = (
                winsound.SND_FILENAME
                | winsound.SND_ASYNC
            )

            if loop:

                flags |= winsound.SND_LOOP

            winsound.PlaySound(
                sound_path,
                flags
            )

            return True

        except Exception as e:

            logger.exception(
                f"Failed to play sound: {e}"
            )

            return False

    # =========================================================
    # STOP CURRENT SOUND
    # =========================================================

    def _stop_sound(self):

        try:

            winsound.PlaySound(
                None,
                winsound.SND_ASYNC
            )

        except Exception as e:

            logger.warning(
                f"Could not stop current sound: {e}"
            )

    # =========================================================
    # CRITICAL SIREN
    # =========================================================

    def start_alarm(self):
        """
        Starts the loud continuous critical siren.

        This is the main method used by app.py.
        """

        with self._lock:

            # Already active
            if self.is_alarm_active:

                # Make sure it is still considered critical.
                if self.current_level != "CRITICAL":

                    self.current_level = "CRITICAL"

                return True

            # -----------------------------------------------------
            # Prefer dedicated critical siren if available.
            # -----------------------------------------------------

            if os.path.isfile(
                self.critical_path
            ):

                sound_path = (
                    self.critical_path
                )

                logger.info(
                    "Using dedicated "
                    "critical_siren.wav"
                )

            else:

                sound_path = (
                    self.siren_path
                )

                logger.info(
                    "Using main siren.wav "
                    "as critical siren."
                )

            # -----------------------------------------------------
            # Verify sound
            # -----------------------------------------------------

            if not os.path.isfile(
                sound_path
            ):

                logger.error(
                    "❌ CRITICAL ALARM FAILED: "
                    "No siren WAV file found."
                )

                return False

            try:

                # Stop anything already playing.
                self._stop_sound()

                # Small pause ensures Windows audio subsystem
                # has stopped previous playback.
                time.sleep(0.05)

                # -------------------------------------------------
                # Start continuous looping siren
                # -------------------------------------------------

                success = self._play_sound(
                    sound_path,
                    loop=True
                )

                if not success:

                    self.is_alarm_active = False

                    self.current_level = "NONE"

                    return False

                self.is_alarm_active = True

                self.current_level = "CRITICAL"

                logger.warning(
                    "🚨🚨🚨 "
                    "DRIVER SAFETY CRITICAL SIREN STARTED "
                    "🚨🚨🚨"
                )

                return True

            except Exception as e:

                self.is_alarm_active = False

                self.current_level = "NONE"

                logger.exception(
                    f"Failed to start critical siren: {e}"
                )

                return False

    # =========================================================
    # WARNING ALARM
    # =========================================================

    def start_warning(self):
        """
        Starts a warning alarm.

        If warning.wav doesn't exist, the main siren.wav
        is used for the warning.
        """

        with self._lock:

            if self.is_alarm_active:

                return True

            # Use warning.wav if available.
            if os.path.isfile(
                self.warning_path
            ):

                sound_path = (
                    self.warning_path
                )

            else:

                sound_path = (
                    self.siren_path
                )

            if not os.path.isfile(
                sound_path
            ):

                logger.error(
                    "Warning sound not found."
                )

                return False

            try:

                self._stop_sound()

                time.sleep(0.05)

                success = self._play_sound(
                    sound_path,
                    loop=True
                )

                if success:

                    self.is_alarm_active = True

                    self.current_level = "WARNING"

                    logger.warning(
                        "⚠️ DRIVER SAFETY WARNING ALARM STARTED"
                    )

                    return True

                return False

            except Exception as e:

                logger.exception(
                    f"Failed to start warning alarm: {e}"
                )

                return False

    # =========================================================
    # HIGH-RISK ALARM
    # =========================================================

    def start_high_alarm(self):
        """
        Starts the high-risk alarm.

        Uses critical_siren.wav when available,
        otherwise uses siren.wav.
        """

        with self._lock:

            if self.is_alarm_active:

                return True

            if os.path.isfile(
                self.critical_path
            ):

                sound_path = (
                    self.critical_path
                )

            else:

                sound_path = (
                    self.siren_path
                )

            if not os.path.isfile(
                sound_path
            ):

                logger.error(
                    "High-risk siren not found."
                )

                return False

            try:

                self._stop_sound()

                time.sleep(0.05)

                success = self._play_sound(
                    sound_path,
                    loop=True
                )

                if success:

                    self.is_alarm_active = True

                    self.current_level = "HIGH"

                    logger.warning(
                        "🚨 HIGH-RISK DRIVER ALARM STARTED"
                    )

                    return True

                return False

            except Exception as e:

                logger.exception(
                    f"Failed to start high-risk alarm: {e}"
                )

                return False

    # =========================================================
    # STOP ALARM
    # =========================================================

    def stop_alarm(self):
        """
        Stops all alarm sounds.
        """

        with self._lock:

            try:

                self._stop_sound()

                self.is_alarm_active = False

                self.current_level = "NONE"

                logger.info(
                    "🔇 DRIVER SAFETY SIREN STOPPED"
                )

                return True

            except Exception as e:

                self.is_alarm_active = False

                self.current_level = "NONE"

                logger.exception(
                    f"Failed to stop siren: {e}"
                )

                return False

    # =========================================================
    # MAIN TRIGGER
    # =========================================================

    def trigger(self, danger):
        """
        Main trigger used by app.py.

        danger=True:
            Start critical siren.

        danger=False:
            Stop siren.
        """

        if danger:

            logger.warning(
                "⚠️ Alarm trigger received: "
                "DANGER=True"
            )

            return self.start_alarm()

        else:

            return self.stop_alarm()

    # =========================================================
    # CRITICAL TRIGGER
    # =========================================================

    def trigger_critical(self, reason="CRITICAL SAFETY EVENT"):
        """
        Explicit critical alarm trigger.

        Useful for:

            Phone + closed eyes
            Severe drowsiness
            Prolonged eye closure
        """

        logger.warning(
            f"🚨 CRITICAL EVENT: {reason}"
        )

        return self.start_alarm()

    # =========================================================
    # WARNING TRIGGER
    # =========================================================

    def trigger_warning(self, reason="SAFETY WARNING"):
        """
        Explicit warning alarm trigger.
        """

        logger.warning(
            f"⚠️ WARNING EVENT: {reason}"
        )

        return self.start_warning()

    # =========================================================
    # STATUS
    # =========================================================

    def is_active(self):
        """
        Returns True if any alarm is active.
        """

        with self._lock:

            return self.is_alarm_active

    # =========================================================
    # GET ALARM LEVEL
    # =========================================================

    def get_level(self):
        """
        Returns:

            NONE
            WARNING
            HIGH
            CRITICAL
        """

        with self._lock:

            return self.current_level

    # =========================================================
    # CLEANUP
    # =========================================================

    def cleanup(self):
        """
        Stop all audio during application shutdown.
        """

        logger.info(
            "Cleaning up AlarmManager..."
        )

        self.stop_alarm()