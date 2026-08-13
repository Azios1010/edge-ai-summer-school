from __future__ import annotations

from dataclasses import dataclass

from src.detection.yolo11 import Detection


@dataclass(frozen=True)
class BodyBuildEstimate:
    label: str
    confidence: float
    reason: str


def estimate_body_build(
    detection: Detection, frame_shape: tuple[int, ...]
) -> BodyBuildEstimate:
    """Conservative visual heuristic; never a BMI or health assessment.

    A detection box cannot measure body composition. This opt-in prototype only
    emits a neutral coarse label for a large, fully visible standing-person box
    and otherwise abstains.
    """
    if detection.class_name != "person":
        return BodyBuildEstimate("unknown", 0.0, "not a person")

    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = detection.box
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    if box_h < 0.65 * frame_h or box_w < 0.08 * frame_w:
        return BodyBuildEstimate("unknown", 0.0, "person is too small or not full-body")
    margin_x = 0.02 * frame_w
    margin_y = 0.02 * frame_h
    if x1 <= margin_x or y1 <= margin_y or x2 >= frame_w - margin_x or y2 >= frame_h - margin_y:
        return BodyBuildEstimate("unknown", 0.0, "body is clipped")

    ratio = box_w / box_h
    if ratio < 0.16 or ratio > 0.65:
        return BodyBuildEstimate("unknown", 0.0, "pose is unsuitable")
    if ratio <= 0.30:
        confidence = min(0.65, 0.45 + (0.30 - ratio) * 2.0)
        return BodyBuildEstimate("slender-estimate", confidence, "box ratio")
    if ratio >= 0.46:
        confidence = min(0.65, 0.45 + (ratio - 0.46) * 1.5)
        return BodyBuildEstimate("broad-estimate", confidence, "box ratio")
    return BodyBuildEstimate("medium-estimate", 0.45, "box ratio")
