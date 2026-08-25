import unittest
import sys
import os
import numpy as np

# Add the parent folder to the system path to allow importing app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from utils.eye_detection import EyeStatusTracker, preprocess_eye_image
from utils.yawn_detection import YawnTracker
from utils.risk_engine import RiskEngine
from utils.head_pose import HeadPoseEstimator

class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_dashboard_loads(self):
        """
        Verify that the root '/' dashboard route works and serves the HTML structure.
        """
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Driver Safety", response.data)
        self.assertIn(b"id=\"webcam-feed\"", response.data)

    def test_health_check(self):
        """
        Verify that the '/health' endpoint returns the correct JSON keys and running status.
        """
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertEqual(data["status"], "running")
        self.assertIn("camera", data)
        self.assertIn("fps", data)

    def test_video_feed_stream(self):
        """
        Verify that the '/video_feed' route responds with the correct MJPEG content-type.
        """
        response = self.client.get('/video_feed')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content_type.startswith("multipart/x-mixed-replace"))

    def test_api_status_check(self):
        """
        Verify that the '/api/status' endpoint returns the complete telemetry details.
        """
        response = self.client.get('/api/status')
        self.assertEqual(response.status_code, 200)
        
        data = response.get_json()
        self.assertIn("camera", data)
        self.assertIn("driverDetected", data)
        self.assertIn("riskScore", data)
        self.assertIn("riskLevel", data)
        self.assertIn("alerts", data)
        self.assertIn("objects", data)


class EyeDetectionTests(unittest.TestCase):
    def test_preprocess_eye_image_returns_expected_shape(self):
        sample = np.zeros((34, 34), dtype=np.uint8)
        processed = preprocess_eye_image(sample)
        self.assertEqual(processed.shape, (1, 34, 34, 1))

    def test_drowsiness_tracker_requires_threshold_frames(self):
        tracker = EyeStatusTracker(closed_threshold=2)
        tracker.update("CLOSED", "CLOSED")
        self.assertEqual(tracker.status, "NORMAL")
        tracker.update("CLOSED", "CLOSED")
        self.assertEqual(tracker.status, "DROWSY")


class YawnTrackerTests(unittest.TestCase):
    def test_yawn_event_count_increment_and_cooldown(self):
        tracker = YawnTracker(confirmation_frames=2)
        
        # Frame 1: Yawn seen, consecutive count = 1
        active, count = tracker.update("YAWN")
        self.assertFalse(active)
        self.assertEqual(count, 0)
        
        # Frame 2: Yawn seen, consecutive count = 2 -> triggers event
        active, count = tracker.update("YAWN")
        self.assertTrue(active)
        self.assertEqual(count, 1)
        
        # Frame 3: Yawn seen -> count remains 1, does not increment
        active, count = tracker.update("YAWN")
        self.assertTrue(active)
        self.assertEqual(count, 1)
        
        # Frame 4: No Yawn -> resets event
        active, count = tracker.update("NO_YAWN")
        self.assertFalse(active)
        self.assertEqual(count, 1)


class RiskEngineTests(unittest.TestCase):
    def test_risk_score_calculation_and_decay(self):
        engine = RiskEngine()
        
        # Case 1: Driver focused and safe (target risk is 0)
        score, level, reasons = engine.compute(
            behavior_results={"behavior": "FOCUSED", "phone_usage": False, "drinking": False},
            drowsiness_state="NORMAL",
            eye_status="OPEN",
            yawn_active=False
        )
        self.assertEqual(score, 0)
        self.assertEqual(level, "SAFE")
        self.assertIn("Focused driving behavior", reasons)

        # Case 2: No driver detected (should report 0 risk, level UNKNOWN)
        score, level, reasons = engine.compute(
            behavior_results={"behavior": "UNKNOWN", "phone_usage": False, "drinking": False},
            drowsiness_state="NORMAL",
            eye_status="UNKNOWN",
            yawn_active=False
        )
        self.assertEqual(score, 0)
        self.assertEqual(level, "UNKNOWN")

        # Case 3: Danger detected - Looking away (target risk: 20)
        # Should raise towards 20 based on alpha_raise
        score, level, reasons = engine.compute(
            behavior_results={"behavior": "LOOKING_LEFT", "phone_usage": False, "drinking": False},
            drowsiness_state="NORMAL",
            eye_status="OPEN",
            yawn_active=False
        )
        self.assertGreater(score, 0)
        self.assertIn("Looking away from road", reasons)
        
        # Case 4: Driver becomes focused again (should gradually decay)
        first_danger_score = score
        score, level, reasons = engine.compute(
            behavior_results={"behavior": "FOCUSED", "phone_usage": False, "drinking": False},
            drowsiness_state="NORMAL",
            eye_status="OPEN",
            yawn_active=False
        )
        self.assertLess(score, first_danger_score)


if __name__ == '__main__':
    unittest.main()
