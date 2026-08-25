import cv2
from utils.object_detection import ObjectDetector

print("Starting ObjectDetector test...")

detector = ObjectDetector()

if not detector.is_loaded:
    print("ERROR: YOLO model failed to load.")
    print("Error:", detector.last_error)
    exit()

print("YOLO model loaded successfully.")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)

print("Camera started.")
print("Hold a bottle, phone, cup, or other object in front of the camera.")
print("Press Q to quit.")

while True:

    ret, frame = camera.read()

    if not ret or frame is None:
        print("Frame capture failed.")
        continue

    detections = detector.detect(frame)

    for detection in detections:

        name = detection["name"]
        confidence = detection["confidence"]
        x1, y1, x2, y2 = map(
            int,
            detection["bbox"]
        )

        print(
            f"Detected: {name} | "
            f"Confidence: {confidence:.2f}"
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{name.upper()} {confidence:.0%}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "ObjectDetector Test",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("ObjectDetector test finished.")