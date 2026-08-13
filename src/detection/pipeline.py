from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from src.data.postprocess import postprocess
from src.data.preprocess import preprocess
from src.detection.announcements import announcement_text
from src.detection.body_build import estimate_body_build
from src.detection.distance import RelativeDepthCalibration
from src.detection.fusion import annotate_detections, attach_center_depth
from src.detection.tracking import IouTracker
from src.detection.yolo11 import Detection, Yolo11QnnDetector
from src.utils.visualize import create_live_display


@dataclass(frozen=True)
class PipelineResult:
    display_bgr: np.ndarray
    detections: tuple[Detection, ...]
    announcement: str
    depth_ms: float
    detection_ms: float
    total_ms: float

    @property
    def fps(self) -> float:
        return 1000.0 / self.total_ms if self.total_ms > 0 else 0.0


class DepthDetectionPipeline:
    """Fuse persistent depth with synchronous or latest-result YOLO detection."""

    def __init__(
        self,
        depth_estimator,
        *,
        backend: str,
        detector: Yolo11QnnDetector | None = None,
        body_build_enabled: bool = False,
        distance_calibration: RelativeDepthCalibration | None = None,
        tracking_enabled: bool = True,
        parallel: bool = False,
        detection_interval: int = 3,
    ):
        self.depth_estimator = depth_estimator
        self.backend = backend
        self.detector = detector
        self.body_build_enabled = body_build_enabled
        self.distance_calibration = distance_calibration
        self.tracker = IouTracker() if tracking_enabled and detector else None
        self.parallel = parallel and detector is not None
        self.detection_interval = max(1, detection_interval)
        self._executor = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="edgeai-inference")
            if self.parallel
            else None
        )
        self._detection_future = None
        self._frame_index = 0
        self._latest_raw_detections: list[Detection] = []
        self._latest_tracked_detections: list[Detection] = []
        self._latest_detection_ms = 0.0

    def process(self, frame_bgr: np.ndarray) -> PipelineResult:
        started = time.perf_counter()
        if self._executor is not None:
            detection_fresh = self._collect_detection_result()
            raw_depth, depth_color_bgr, depth_ms = self._run_depth(frame_bgr)
            detection_fresh = self._collect_detection_result() or detection_fresh
            self._frame_index += 1
            if (
                self._detection_future is None
                and (self._frame_index - 1) % self.detection_interval == 0
            ):
                self._detection_future = self._executor.submit(
                    self._run_detection, frame_bgr.copy()
                )
            detections = list(
                self._latest_raw_detections
                if detection_fresh or not self._latest_tracked_detections
                else self._latest_tracked_detections
            )
            detection_ms = self._latest_detection_ms
        else:
            raw_depth, depth_color_bgr, depth_ms = self._run_depth(frame_bgr)
            detections, detection_ms = self._run_detection(frame_bgr)
            detection_fresh = self.detector is not None

        announceable: list[Detection] = []
        if self.detector is not None:
            detections, _ = attach_center_depth(
                detections,
                raw_depth,
                frame_bgr.shape,
                calibration=self.distance_calibration,
            )
            if self.body_build_enabled:
                detections = [self._with_body_build(item, frame_bgr.shape) for item in detections]
            if self.tracker is not None and detection_fresh:
                detections, announceable = self.tracker.update(detections)
                self._latest_tracked_detections = list(detections)
            elif self.tracker is not None:
                self._latest_tracked_detections = list(detections)
            depth_color_bgr = annotate_detections(
                depth_color_bgr,
                detections,
                show_body_build=self.body_build_enabled,
            )

        total_ms = (time.perf_counter() - started) * 1000.0
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        backend_label = self.depth_estimator.active_backend
        if self.detector is not None:
            backend_label += " + YOLO11n"
        display = create_live_display(frame_bgr, depth_color_bgr, fps, backend_label)
        return PipelineResult(
            display_bgr=display,
            detections=tuple(detections),
            announcement=announcement_text(
                announceable,
                include_body_build=self.body_build_enabled,
            ),
            depth_ms=depth_ms,
            detection_ms=detection_ms,
            total_ms=total_ms,
        )

    def _run_depth(self, frame_bgr: np.ndarray):
        input_tensor, original_size = preprocess(
            image_bgr=frame_bgr, backend=self.backend
        )
        depth_started = time.perf_counter()
        raw_depth = self.depth_estimator.predict(input_tensor)
        depth_ms = (time.perf_counter() - depth_started) * 1000.0
        _, depth_color_bgr = postprocess(raw_depth, original_size)
        return raw_depth, depth_color_bgr, depth_ms

    def _run_detection(self, frame_bgr: np.ndarray):
        if self.detector is None:
            return [], 0.0
        detection_started = time.perf_counter()
        detections = self.detector.predict(frame_bgr)
        detection_ms = (time.perf_counter() - detection_started) * 1000.0
        return detections, detection_ms

    def _collect_detection_result(self) -> bool:
        future = self._detection_future
        if future is None or not future.done():
            return False
        detections, detection_ms = future.result()
        self._detection_future = None
        self._latest_raw_detections = list(detections)
        self._latest_detection_ms = detection_ms
        return True

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
            self._detection_future = None

    @staticmethod
    def _with_body_build(
        detection: Detection, frame_shape: tuple[int, ...]
    ) -> Detection:
        estimate = estimate_body_build(detection, frame_shape)
        return detection.with_updates(
            body_build=estimate.label,
            body_build_confidence=estimate.confidence,
        )
