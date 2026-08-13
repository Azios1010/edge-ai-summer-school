import unittest
import sys
from pathlib import Path

import numpy as np

from src.detection.announcements import announcement_text, browser_speech_payload
from src.detection.body_build import estimate_body_build
from src.detection.distance import RelativeDepthCalibration
from src.detection.fusion import attach_center_depth
from src.detection.tracking import IouTracker
from src.detection.yolo11 import (
    Detection,
    LetterboxTransform,
    Yolo11QnnDetector,
    decode_yolo11,
    preprocess_yolo,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_CONTEXT = (
    PROJECT_ROOT
    / "models"
    / "yolo11n"
    / "model_qnn"
    / "yolo11n-w8a16.serialized.bin"
)
MOCK_YOLO_RUNNER = Path(__file__).with_name("mock_qnn_yolo_runner.py")


class YoloDecodeTest(unittest.TestCase):
    def test_preprocess_uses_native_u16_qnn_tensor(self):
        frame = np.full((360, 640, 3), 255, dtype=np.uint8)
        tensor, transform = preprocess_yolo(frame)
        self.assertEqual(tensor.shape, (1, 640, 640, 3))
        self.assertEqual(tensor.dtype, np.uint16)
        self.assertEqual(transform.pad_y, 140)
        self.assertEqual(int(tensor[0, 320, 320, 0]), np.iinfo(np.uint16).max)

    def test_persistent_detector_protocol(self):
        detector = Yolo11QnnDetector(
            YOLO_CONTEXT,
            confidence_threshold=0.5,
            runner_command=[sys.executable, str(MOCK_YOLO_RUNNER)],
        )
        try:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            detections = detector.predict(frame)
            self.assertEqual(len(detections), 1)
            self.assertEqual(detections[0].class_name, "person")
            self.assertEqual(detector._estimator._process.poll(), None)
        finally:
            detector.close()

    def test_decodes_filters_and_applies_class_aware_nms(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        # Two overlapping person boxes; only the higher-confidence one survives.
        output[0, :4, 0] = [320, 320, 200, 300]
        output[0, 4 + 0, 0] = 0.90
        output[0, :4, 1] = [322, 322, 198, 298]
        output[0, 4 + 0, 1] = 0.80
        # Chair uses COCO id 56 and must survive separately.
        output[0, :4, 2] = [100, 100, 50, 80]
        output[0, 4 + 56, 2] = 0.75
        # Car is above threshold but outside the indoor allow-list.
        output[0, :4, 3] = [500, 100, 100, 60]
        output[0, 4 + 2, 3] = 0.95

        detections = decode_yolo11(
            output,
            LetterboxTransform(1.0, 0, 0, 640, 640),
            confidence_threshold=0.5,
        )
        self.assertEqual([item.class_name for item in detections], ["person", "chair"])
        self.assertAlmostEqual(detections[0].box[0], 220.0)
        self.assertAlmostEqual(detections[0].box[3], 470.0)

    def test_undoes_letterbox_padding(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        # Original 640x360 was letterboxed with 140 px vertical padding.
        output[0, :4, 0] = [320, 320, 200, 100]
        output[0, 4, 0] = 0.9
        detection = decode_yolo11(
            output,
            LetterboxTransform(1.0, 0, 140, 640, 360),
            confidence_threshold=0.5,
        )[0]
        self.assertEqual(detection.box, (220.0, 130.0, 420.0, 230.0))


class FusionAndEventsTest(unittest.TestCase):
    def test_samples_exact_center_pixel(self):
        depth = np.arange(100, dtype=np.float32).reshape(1, 1, 10, 10)
        detection = Detection(0, "person", 0.9, (2.0, 2.0, 6.0, 6.0))
        fused, resized = attach_center_depth([detection], depth, (10, 10, 3))
        self.assertEqual(resized.shape, (10, 10))
        self.assertEqual(fused[0].relative_depth, 44.0)
        self.assertAlmostEqual(fused[0].normalized_depth, 44.0 / 99.0)

    def test_attaches_a_bounded_locally_calibrated_distance(self):
        depth = np.full((1, 1, 10, 10), 2.5, dtype=np.float32)
        detection = Detection(0, "person", 0.9, (2.0, 2.0, 6.0, 6.0))
        calibration = RelativeDepthCalibration.from_text("3.0:1.0, 2.0:3.0")
        fused, _ = attach_center_depth(
            [detection], depth, (10, 10, 3), calibration=calibration
        )
        self.assertAlmostEqual(fused[0].estimated_distance_m, 2.0)

    def test_calibration_does_not_extrapolate(self):
        calibration = RelativeDepthCalibration.from_text("3.0:1.0, 2.0:3.0")
        self.assertIsNone(calibration.estimate_metres(1.0))

    def test_tracker_confirms_once_and_applies_cooldown(self):
        tracker = IouTracker(confirmation_hits=3, announcement_cooldown_seconds=10.0)
        detection = Detection(56, "chair", 0.9, (10, 10, 100, 100), 1.0, 0.8)
        first, events = tracker.update([detection], now=100.0)
        self.assertEqual(first[0].track_id, 1)
        self.assertEqual(events, [])
        _, events = tracker.update([detection], now=100.1)
        self.assertEqual(events, [])
        _, events = tracker.update([detection], now=100.2)
        self.assertEqual(len(events), 1)
        _, events = tracker.update([detection], now=101.0)
        self.assertEqual(events, [])

    def test_body_build_abstains_when_person_is_cut_off(self):
        detection = Detection(0, "person", 0.9, (0, 10, 200, 470))
        estimate = estimate_body_build(detection, (480, 640, 3))
        self.assertEqual(estimate.label, "unknown")

    def test_announcement_and_browser_payload(self):
        detection = Detection(
            0,
            "person",
            0.9,
            (100, 50, 250, 450),
            relative_depth=3.0,
            normalized_depth=0.8,
            track_id=2,
        )
        text = announcement_text([detection])
        self.assertIn("một người", text)
        self.assertIn("vùng gần", text)
        payload = browser_speech_payload(text)
        self.assertIn('"lang": "vi-VN"', payload)
        self.assertIn("Đã phát hiện", payload)

    def test_announcement_uses_calibrated_metres_when_available(self):
        detection = Detection(
            0,
            "person",
            0.9,
            (100, 50, 250, 450),
            estimated_distance_m=1.8,
        )
        self.assertIn("1 phẩy 8 mét", announcement_text([detection]))

    def test_announcement_prioritizes_the_person_body_frame(self):
        detection = Detection(
            0,
            "person",
            0.9,
            (100, 50, 250, 450),
            body_build="slender-estimate",
        )
        text = announcement_text([detection], include_body_build=True)
        self.assertIn("một người dáng mảnh", text)


if __name__ == "__main__":
    unittest.main()
