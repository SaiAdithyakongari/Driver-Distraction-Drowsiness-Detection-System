from utils.camera import WebcamManager
import cv2

print("Starting WebcamManager test...")

camera = WebcamManager(camera_index=0)

if not camera.is_connected():
    print("ERROR: WebcamManager could not connect to the camera.")
    exit()

print("WebcamManager connected successfully.")

while True:
    frame = camera.get_frame()

    if frame is None:
        print("Frame capture failed.")
        continue

    print(
        f"Frame received: "
        f"{frame.shape[1]}x{frame.shape[0]} | "
        f"Brightness: {frame.mean():.2f}"
    )

    cv2.imshow("WebcamManager Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("WebcamManager test finished.")