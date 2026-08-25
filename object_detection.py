import logging
from ultralytics import YOLO
import config

logger = logging.getLogger("ObjectDetection")


class ObjectDetector:
    def __init__(self):
        self.model_name = getattr(
            config,
            "YOLO_MODEL_NAME",
            "yolov8n.pt"
        )

        self.model = None
        self.is_loaded = False
        self.last_error = None

        # Object classes that should be detected.
        # These match the YOLOv8 COCO model classes.
        self.allowed_classes = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            4: "airplane",
            5: "bus",
            6: "train",
            7: "truck",
            8: "boat",
            9: "traffic light",
            10: "fire hydrant",
            11: "stop sign",
            12: "parking meter",
            13: "bench",
            14: "bird",
            15: "cat",
            16: "dog",
            17: "horse",
            18: "sheep",
            19: "cow",
            20: "elephant",
            21: "bear",
            22: "zebra",
            23: "giraffe",
            24: "backpack",
            25: "umbrella",
            26: "handbag",
            27: "tie",
            28: "suitcase",
            29: "frisbee",
            30: "skis",
            31: "snowboard",
            32: "sports ball",
            33: "kite",
            34: "baseball bat",
            35: "baseball glove",
            36: "skateboard",
            37: "surfboard",
            38: "tennis racket",
            39: "bottle",
            40: "wine glass",
            41: "cup",
            42: "fork",
            43: "knife",
            44: "spoon",
            45: "bowl",
            46: "banana",
            47: "apple",
            48: "sandwich",
            49: "orange",
            50: "broccoli",
            51: "carrot",
            52: "hot dog",
            53: "pizza",
            54: "donut",
            55: "cake",
            56: "chair",
            57: "couch",
            58: "potted plant",
            59: "bed",
            60: "dining table",
            61: "toilet",
            62: "tv",
            63: "laptop",
            64: "mouse",
            65: "remote",
            66: "keyboard",
            67: "cell phone",
            68: "microwave",
            69: "oven",
            70: "toaster",
            71: "sink",
            72: "refrigerator",
            73: "book",
            74: "clock",
            75: "vase",
            76: "scissors",
            77: "teddy bear",
            78: "hair drier",
            79: "toothbrush"
        }

        self.load_model()

    def load_model(self):
        """
        Loads the YOLO model.
        """

        if self.is_loaded:
            return True

        try:
            logger.info(
                f"Loading YOLO model: {self.model_name}"
            )

            self.model = YOLO(self.model_name)

            self.is_loaded = True

            logger.info(
                "YOLO model loaded successfully."
            )

            logger.info(
                f"YOLO classes available: "
                f"{len(self.model.names)}"
            )

            return True

        except Exception as e:

            self.last_error = str(e)

            logger.error(
                f"Failed to load YOLO model: {e}"
            )

            self.is_loaded = False

            return False

    def detect(self, frame):
        """
        Runs YOLO object detection on a camera frame.

        Returns:
            [
                {
                    "name": "bottle",
                    "confidence": 0.87,
                    "bbox": [x1, y1, x2, y2]
                }
            ]
        """

        if frame is None:
            return []

        if not self.is_loaded:

            if not self.load_model():
                return []

        try:

            # Use the same general inference approach that
            # worked in the standalone YOLO camera test.
            confidence_threshold = getattr(
                config,
                "OBJECT_CONFIDENCE_THRESHOLD",
                0.25
            )

            results = self.model.predict(
                source=frame,
                conf=confidence_threshold,
                imgsz=640,
                verbose=False
            )

            detections = []

            if not results:
                return detections

            result = results[0]

            if result.boxes is None:
                return detections

            for box in result.boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence = float(
                    box.conf[0].item()
                )

                # Ignore unknown classes.
                if class_id not in self.allowed_classes:
                    continue

                class_name = self.allowed_classes[class_id]

                coordinates = box.xyxy[0].tolist()

                bbox = [
                    float(coordinates[0]),
                    float(coordinates[1]),
                    float(coordinates[2]),
                    float(coordinates[3])
                ]

                detection = {
                    "name": class_name,
                    "confidence": round(
                        confidence,
                        2
                    ),
                    "bbox": bbox
                }

                detections.append(detection)

            # Sort highest confidence first.
            detections.sort(
                key=lambda x: x["confidence"],
                reverse=True
            )

            # Log detections for debugging.
            if detections:

                logger.info(
                    "Detected objects: "
                    + ", ".join(
                        f"{d['name']} "
                        f"({d['confidence']:.0%})"
                        for d in detections
                    )
                )

            return detections

        except Exception as e:

            logger.error(
                f"Error during YOLO detection: {e}",
                exc_info=True
            )

            return []