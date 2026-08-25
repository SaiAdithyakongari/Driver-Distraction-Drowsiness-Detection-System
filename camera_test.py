"""Direct OpenCV webcam diagnostic for indexes 0, 1, and 2."""

import cv2


def test_camera(index):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            print(f"Camera {index}: NOT AVAILABLE")
            return False

        print(f"Camera {index}: AVAILABLE")
        ret, frame = camera.read()
        if ret and frame is not None:
            print(f"Camera {index}: FRAME CAPTURE SUCCESS")
            return True

        print(f"Camera {index}: FRAME CAPTURE FAILED")
        return False
    finally:
        camera.release()


if __name__ == "__main__":
    available = [index for index in range(3) if test_camera(index)]
    if available:
        print(f"Working camera index: {available[0]}")
    else:
        print("No working camera was found at indexes 0, 1, or 2.")
