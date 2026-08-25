import cv2
import time

print("Starting camera test...")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera opened successfully.")

# Try MJPG format
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

# Set resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Give the camera time to initialize
time.sleep(3)

print("Starting frame capture...")

while True:

    ret, frame = camera.read()

    if not ret or frame is None:
        print("FRAME FAILED")
        continue

    # Check whether the frame actually contains image data
    mean_value = frame.mean()

    print(
        f"Frame received | "
        f"Size: {frame.shape[1]}x{frame.shape[0]} | "
        f"Brightness: {mean_value:.2f}"
    )

    cv2.imshow("Camera Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera released.")