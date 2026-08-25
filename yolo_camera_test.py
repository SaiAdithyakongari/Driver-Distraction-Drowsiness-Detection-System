import cv2
from ultralytics import YOLO
import time

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("YOLO model loaded successfully.")
print("Opening camera...")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

time.sleep(2)

print("Camera started.")
print("Show a bottle, phone, cup, etc. to the camera.")
print("Press Q to quit.")

while True:

    ret, frame = camera.read()

    if not ret or frame is None:
        print("Frame capture failed.")
        continue

    # Run YOLO on the frame
    results = model.predict(
        source=frame,
        conf=0.25,
        verbose=False
    )

    # Get the first result
    result = results[0]

    # Draw detections
    annotated_frame = result.plot()

    # Print detected objects
    if result.boxes is not None and len(result.boxes) > 0:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            print(
                f"Detected: {class_name} "
                f"| Confidence: {confidence:.2f}"
            )

    cv2.imshow(
        "YOLO Object Detection",
        annotated_frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera and YOLO test finished.")