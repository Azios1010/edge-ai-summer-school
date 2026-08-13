from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.detection.yolo11 import Detection
from src.detection.distance import RelativeDepthCalibration


def resize_depth_map(raw_depth: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
    depth = np.squeeze(np.asarray(raw_depth, dtype=np.float32))
    if depth.ndim != 2:
        raise ValueError(f"Depth output must reduce to HxW, got {raw_depth.shape}")
    frame_h, frame_w = frame_shape[:2]
    if depth.shape != (frame_h, frame_w):
        depth = cv2.resize(depth, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
    return depth


def attach_center_depth(
    detections: Sequence[Detection],
    raw_depth: np.ndarray,
    frame_shape: tuple[int, ...],
    *,
    calibration: RelativeDepthCalibration | None = None,
) -> tuple[list[Detection], np.ndarray]:
    """Attach center-pixel depth and an optional locally calibrated estimate."""
    depth = resize_depth_map(raw_depth, frame_shape)
    finite = np.isfinite(depth)
    if finite.any():
        depth_min = float(np.min(depth[finite]))
        depth_max = float(np.max(depth[finite]))
    else:
        depth_min = depth_max = 0.0
    span = depth_max - depth_min
    frame_h, frame_w = depth.shape

    fused: list[Detection] = []
    for detection in detections:
        center_x, center_y = detection.center
        pixel_x = int(np.clip(round(center_x), 0, frame_w - 1))
        pixel_y = int(np.clip(round(center_y), 0, frame_h - 1))
        value = float(depth[pixel_y, pixel_x])
        normalized = (value - depth_min) / span if span > 1e-12 else 0.0
        fused.append(
            detection.with_updates(
                relative_depth=value,
                normalized_depth=float(np.clip(normalized, 0.0, 1.0)),
                estimated_distance_m=(
                    calibration.estimate_metres(value) if calibration is not None else None
                ),
            )
        )
    return fused, depth


def depth_zone(normalized_depth: float | None) -> str:
    """Return a coarse zone; larger DAV2 relative depth is treated as nearer."""
    if normalized_depth is None:
        return "không xác định"
    if normalized_depth >= 0.67:
        return "gần"
    if normalized_depth >= 0.34:
        return "trung bình"
    return "xa"


def _class_color(class_id: int) -> tuple[int, int, int]:
    palette = (
        (60, 220, 60),
        (255, 180, 40),
        (60, 190, 255),
        (220, 90, 220),
        (80, 120, 255),
        (255, 220, 80),
    )
    return palette[class_id % len(palette)]


def annotate_detections(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    *,
    show_body_build: bool = False,
) -> np.ndarray:
    body_labels = {
        "slender-estimate": "frame: slim-ish",
        "medium-estimate": "frame: balanced",
        "broad-estimate": "frame: broad-ish",
    }
    output = image_bgr.copy()
    height, width = output.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        left = int(np.clip(round(x1), 0, width - 1))
        top = int(np.clip(round(y1), 0, height - 1))
        right = int(np.clip(round(x2), 0, width - 1))
        bottom = int(np.clip(round(y2), 0, height - 1))
        center_x = int(np.clip(round((x1 + x2) * 0.5), 0, width - 1))
        center_y = int(np.clip(round((y1 + y2) * 0.5), 0, height - 1))
        color = _class_color(detection.class_id)
        cv2.rectangle(output, (left, top), (right, bottom), color, 2)
        cv2.circle(output, (center_x, center_y), 4, (255, 255, 255), -1)

        track = f" #{detection.track_id}" if detection.track_id is not None else ""
        if detection.estimated_distance_m is not None:
            depth = f" ~{detection.estimated_distance_m:.1f}m"
        elif detection.relative_depth is not None:
            depth = f" rel={detection.relative_depth:.3f}"
        else:
            depth = ""
        label = f"{detection.class_name}{track} {detection.confidence:.2f}{depth}"
        if show_body_build and detection.body_build in body_labels:
            label += f" | {body_labels[detection.body_build]}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        label_y = max(text_h + baseline + 2, top)
        label_x = min(left, max(0, width - text_w - 4))
        cv2.rectangle(
            output,
            (label_x, label_y - text_h - baseline - 4),
            (min(width - 1, label_x + text_w + 4), label_y + 2),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            output,
            label,
            (label_x + 2, label_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return output
