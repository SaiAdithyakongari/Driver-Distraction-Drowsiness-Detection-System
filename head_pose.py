import cv2
import numpy as np
import logging
import math
import time

logger = logging.getLogger("HeadPose")

class HeadPoseEstimator:
    def __init__(self):
        self.mp_face_mesh = None
        self.face_mesh = None
        self.is_loaded = False
        self.last_error = None
        
        # 3D Model Points in World Space (in mm)
        # 1: Nose tip, 152: Chin, 33: Left eye left corner, 263: Right eye right corner, 61: Left mouth corner, 291: Right mouth corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float32)

        # LandMark IDs matching the model points
        self.landmark_indices = [1, 152, 33, 263, 61, 291]
        
        # Temporal smoothing buffer for angles
        self.angle_history = []
        self.max_history_len = 5
        self.last_direction = "FORWARD"
        
        self.load_mediapipe()

    def load_mediapipe(self):
        if self.is_loaded:
            return True
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.is_loaded = True
            logger.info("MediaPipe FaceMesh initialized successfully.")
            return True
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Failed to initialize MediaPipe FaceMesh: {e}")
            return False

    def estimate(self, frame):
        """
        Estimates the head pose angles and direction.
        Returns:
            direction (str): FORWARD, LEFT, RIGHT, UP, DOWN, UNKNOWN
            angles (tuple): (pitch, yaw, roll)
        """
        if not self.is_loaded:
            if not self.load_mediapipe():
                return "UNKNOWN", (0.0, 0.0, 0.0)

        h, w, c = frame.shape
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        try:
            results = self.face_mesh.process(rgb_frame)
            if not results.multi_face_landmarks:
                return "UNKNOWN", (0.0, 0.0, 0.0)
            
            face_landmarks = results.multi_face_landmarks[0]
            
            # Extract 2D points corresponding to model points
            image_points = []
            for idx in self.landmark_indices:
                lm = face_landmarks.landmark[idx]
                image_points.append((lm.x * w, lm.y * h))
                
            image_points = np.array(image_points, dtype=np.float32)
            
            # Camera matrix estimation
            focal_length = w
            center = (w / 2, h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float32)
            
            dist_coeffs = np.zeros((4, 1)) # Assuming no lens distortion
            
            # Solve PnP
            success, rvec, tvec = cv2.solvePnP(
                self.model_points, 
                image_points, 
                camera_matrix, 
                dist_coeffs, 
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success:
                return "UNKNOWN", (0.0, 0.0, 0.0)
                
            # Decompose rotation vector to matrix
            rmat, _ = cv2.Rodrigues(rvec)
            
            # Compute Euler angles
            sy = math.sqrt(rmat[0,0] * rmat[0,0] + rmat[1,0] * rmat[1,0])
            singular = sy < 1e-6
            
            if not singular:
                x = math.atan2(rmat[2,1], rmat[2,2])
                y = math.atan2(-rmat[2,0], sy)
                z = math.atan2(rmat[1,0], rmat[0,0])
            else:
                x = math.atan2(-rmat[1,2], rmat[1,1])
                y = math.atan2(-rmat[2,0], sy)
                z = 0
                
            # Convert to degrees
            pitch = x * 180 / math.pi
            yaw = y * 180 / math.pi
            roll = z * 180 / math.pi
            
            # Apply temporal smoothing
            self.angle_history.append((pitch, yaw, roll))
            if len(self.angle_history) > self.max_history_len:
                self.angle_history.pop(0)
                
            avg_angles = np.mean(self.angle_history, axis=0)
            avg_pitch, avg_yaw, avg_roll = avg_angles[0], avg_angles[1], avg_angles[2]
            
            # Classify direction
            # Adjust angle thresholds as needed
            if avg_yaw < -15:
                direction = "RIGHT"
            elif avg_yaw > 15:
                direction = "LEFT"
            elif avg_pitch < -12:
                direction = "DOWN"
            elif avg_pitch > 15:
                direction = "UP"
            else:
                direction = "FORWARD"
                
            self.last_direction = direction
            return direction, (avg_pitch, avg_yaw, avg_roll)
            
        except Exception as e:
            logger.error(f"Error in head pose estimation: {e}")
            return "UNKNOWN", (0.0, 0.0, 0.0)
            
    def release(self):
        if self.face_mesh:
            self.face_mesh.close()
            self.face_mesh = None
            self.is_loaded = False
