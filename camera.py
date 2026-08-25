import cv2
import numpy as np
import threading
import logging
import time


class WebcamManager:
    def __init__(self, camera_index=0):
        """
        Thread-safe webcam manager.
        """
        self.camera_index = camera_index
        self.cap = None

        # Reentrant lock allows nested camera operations safely.
        self.lock = threading.RLock()

        self._initialize_camera()

    def _initialize_camera(self):
        """
        Safely opens the webcam using Windows DirectShow.

        DirectShow is used because the default Windows MSMF backend
        was producing failed/black frames on this system.
        """

        with self.lock:
            try:
                logging.info(
                    f"Attempting to open camera index "
                    f"{self.camera_index} using DirectShow..."
                )

                # Open camera using Windows DirectShow backend.
                self.cap = cv2.VideoCapture(
                    self.camera_index,
                    cv2.CAP_DSHOW
                )

                if not self.cap.isOpened():
                    logging.warning(
                        f"Camera index {self.camera_index} "
                        f"could not be opened using DirectShow."
                    )

                    if self.cap is not None:
                        self.cap.release()

                    self.cap = None
                    return

                # Use the camera format that worked during testing.
                self.cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"YUY2")
                )

                # Set resolution.
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                # Keep the camera buffer small for real-time detection.
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                logging.info(
                    "DirectShow camera opened successfully."
                )

                # Give the webcam sensor time to initialize.
                time.sleep(2)

                # Warm up the camera and verify that a real frame
                # is being returned.
                valid_frame = False

                for attempt in range(10):

                    success, frame = self.cap.read()

                    if success and frame is not None:

                        brightness = float(frame.mean())

                        logging.info(
                            f"Camera warm-up frame "
                            f"{attempt + 1}: "
                            f"brightness={brightness:.2f}"
                        )

                        # A brightness greater than 1 indicates
                        # that we are receiving usable image data.
                        if brightness > 1.0:
                            valid_frame = True
                            break

                    time.sleep(0.1)

                if not valid_frame:

                    logging.warning(
                        "Camera opened but did not provide "
                        "a usable image during warm-up."
                    )

                    self.cap.release()
                    self.cap = None
                    return

                logging.info(
                    "Camera initialized successfully "
                    "using DirectShow + YUY2."
                )

            except Exception as e:

                logging.error(
                    f"Failed to initialize webcam "
                    f"index {self.camera_index}: {e}"
                )

                if self.cap is not None:

                    try:
                        self.cap.release()
                    except Exception:
                        pass

                self.cap = None

    def get_frame(self):
        """
        Reads a frame from the webcam.

        Retries a few times before returning None.
        """

        with self.lock:

            if self.cap is None or not self.cap.isOpened():
                return None

            for attempt in range(3):

                try:

                    success, frame = self.cap.read()

                    if success and frame is not None:
                        return frame

                    if attempt < 2:
                        time.sleep(0.05)

                except Exception as e:

                    logging.error(
                        f"Error reading webcam frame: {e}"
                    )

                    if attempt < 2:
                        time.sleep(0.05)

            logging.warning(
                "Webcam failed to read frame after retries."
            )

            return None

    def is_connected(self):
        """
        Returns True if the camera is opened and working.
        """

        with self.lock:

            if self.cap is None:
                return False

            return self.cap.isOpened()

    def get_jpeg_frame(self):
        """
        Reads a frame and returns JPEG-encoded bytes.

        If the camera is offline, returns a fallback frame.
        """

        frame = self.get_frame()

        if frame is None:
            return self._create_fallback_frame()

        try:

            success, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            if not success:

                logging.error(
                    "Failed to encode frame to JPEG."
                )

                return self._create_fallback_frame()

            return buffer.tobytes()

        except Exception as e:

            logging.error(
                f"Error encoding frame: {e}"
            )

            return self._create_fallback_frame()

    def release(self):
        """
        Releases webcam resources safely.
        """

        with self.lock:

            if self.cap is not None:

                try:

                    logging.info(
                        "Releasing webcam resources..."
                    )

                    self.cap.release()

                except Exception as e:

                    logging.error(
                        f"Error releasing camera cap: {e}"
                    )

                finally:

                    self.cap = None

    def _create_fallback_frame(self):
        """
        Generates a 640x480 black image with an offline message.
        """

        # Create blank black frame.
        frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        # Main message.
        text = "WEBCAM OFFLINE"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        color = (0, 0, 255)
        thickness = 2

        # Center main text.
        text_size, _ = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )

        text_w, text_h = text_size

        x = (640 - text_w) // 2
        y = (480 + text_h) // 2

        cv2.putText(
            frame,
            text,
            (x, y),
            font,
            font_scale,
            color,
            thickness
        )

        # Subtext.
        subtext = "Check camera connection & settings"

        sub_font_scale = 0.6
        sub_color = (150, 150, 150)

        sub_text_size, _ = cv2.getTextSize(
            subtext,
            font,
            sub_font_scale,
            1
        )

        sub_x = (640 - sub_text_size[0]) // 2
        sub_y = y + 40

        cv2.putText(
            frame,
            subtext,
            (sub_x, sub_y),
            font,
            sub_font_scale,
            sub_color,
            1
        )

        # Encode fallback frame as JPEG.
        success, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        if success:
            return buffer.tobytes()

        return b""