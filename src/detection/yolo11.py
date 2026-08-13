from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Iterable, Sequence

import cv2
import numpy as np

from src.models.qnn_persistent_estimator import PersistentQnnTensorEstimator


YOLO_INPUT_SHAPE = (1, 640, 640, 3)
YOLO_OUTPUT_SHAPE = (1, 84, 8400)
YOLO_INPUT_SCALE = np.float32(0.000015229219570755959)
YOLO_OUTPUT_SCALE = np.float32(0.00968047697097063)
_UINT8_TO_YOLO_U16 = np.clip(
    np.rint(np.arange(256, dtype=np.float32) / (255.0 * YOLO_INPUT_SCALE)),
    0,
    np.iinfo(np.uint16).max,
).astype(np.uint16)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

DEFAULT_INDOOR_CLASSES = frozenset(
    {
        "person",
        "chair",
        "couch",
        "potted plant",
        "bed",
        "dining table",
        "tv",
        "laptop",
        "cell phone",
        "bottle",
        "cup",
        "book",
        "clock",
        "vase",
        "refrigerator",
        "microwave",
        "oven",
        "sink",
    }
)


@dataclass(frozen=True)
class LetterboxTransform:
    scale: float
    pad_x: int
    pad_y: int
    source_width: int
    source_height: int


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    relative_depth: float | None = None
    normalized_depth: float | None = None
    estimated_distance_m: float | None = None
    track_id: int | None = None
    body_build: str | None = None
    body_build_confidence: float | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    def with_updates(self, **changes) -> "Detection":
        return replace(self, **changes)


def letterbox_bgr(
    frame_bgr: np.ndarray,
    size: tuple[int, int] = (640, 640),
    fill: int = 114,
) -> tuple[np.ndarray, LetterboxTransform]:
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR frame, got {frame_bgr.shape}")
    target_w, target_h = size
    source_h, source_w = frame_bgr.shape[:2]
    scale = min(target_w / source_w, target_h / source_h)
    resized_w = max(1, int(round(source_w * scale)))
    resized_h = max(1, int(round(source_h * scale)))
    resized = cv2.resize(frame_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2
    canvas = np.full((target_h, target_w, 3), fill, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
    transform = LetterboxTransform(scale, pad_x, pad_y, source_w, source_h)
    return canvas, transform


def preprocess_yolo(frame_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxTransform]:
    letterboxed, transform = letterbox_bgr(frame_bgr)
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    # The W8A16 context input uses scalar UFIXED16 quantization. A 256-entry
    # lookup avoids converting 1.2 million pixels through float32 every frame.
    tensor = _UINT8_TO_YOLO_U16[rgb]
    return np.expand_dims(tensor, axis=0), transform


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = box_area + areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_detections: int,
) -> list[int]:
    keep: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        order = indices[np.argsort(scores[indices])[::-1]]
        while order.size and len(keep) < max_detections:
            current = int(order[0])
            keep.append(current)
            if order.size == 1:
                break
            remaining = order[1:]
            order = remaining[_box_iou(boxes[current], boxes[remaining]) <= iou_threshold]
    keep.sort(key=lambda index: float(scores[index]), reverse=True)
    return keep[:max_detections]


def decode_yolo11(
    output: np.ndarray,
    transform: LetterboxTransform,
    *,
    confidence_threshold: float = 0.45,
    iou_threshold: float = 0.50,
    allowed_classes: Iterable[str] | None = DEFAULT_INDOOR_CLASSES,
    max_detections: int = 50,
    output_scale: float | None = None,
) -> list[Detection]:
    prediction = np.squeeze(np.asarray(output))
    if prediction.shape == (84, 8400):
        channels = prediction
    elif prediction.shape == (8400, 84):
        channels = prediction.T
    else:
        raise ValueError(
            "YOLO11 output must have shape [1,84,8400] or [1,8400,84], "
            f"got {output.shape}"
        )

    allowed = set(allowed_classes) if allowed_classes is not None else None
    allowed_ids = np.array(
        [
            class_id
            for class_id, class_name in enumerate(COCO_CLASSES)
            if allowed is None or class_name in allowed
        ],
        dtype=np.int32,
    )
    if allowed_ids.size == 0:
        return []

    quantized = np.issubdtype(channels.dtype, np.integer)
    if quantized and output_scale is None:
        raise ValueError("output_scale is required for a quantized YOLO output")
    scale = np.float32(output_scale if quantized else 1.0)

    # Convert only four box channels and the configured indoor score channels,
    # not all 84x8400 values from the QNN output.
    boxes_xywh = channels[:4].astype(np.float32) * scale
    selected_scores = channels[4 + allowed_ids]
    winning_allowed_index = np.argmax(selected_scores, axis=0)
    class_ids = allowed_ids[winning_allowed_index]
    scores = selected_scores[
        winning_allowed_index, np.arange(selected_scores.shape[1])
    ].astype(np.float32) * scale
    keep_mask = scores >= confidence_threshold

    candidates = np.flatnonzero(keep_mask)
    if candidates.size == 0:
        return []

    xywh = boxes_xywh[:, candidates].T
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - 0.5 * xywh[:, 2]
    boxes[:, 1] = xywh[:, 1] - 0.5 * xywh[:, 3]
    boxes[:, 2] = xywh[:, 0] + 0.5 * xywh[:, 2]
    boxes[:, 3] = xywh[:, 1] + 0.5 * xywh[:, 3]

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - transform.pad_x) / transform.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - transform.pad_y) / transform.scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, transform.source_width - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, transform.source_height - 1)

    candidate_scores = scores[candidates]
    candidate_classes = class_ids[candidates]
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    candidate_scores = candidate_scores[valid]
    candidate_classes = candidate_classes[valid]
    if boxes.size == 0:
        return []

    selected = class_aware_nms(
        boxes,
        candidate_scores,
        candidate_classes,
        iou_threshold,
        max_detections,
    )
    return [
        Detection(
            class_id=int(candidate_classes[index]),
            class_name=COCO_CLASSES[int(candidate_classes[index])],
            confidence=float(candidate_scores[index]),
            box=tuple(float(value) for value in boxes[index]),
        )
        for index in selected
    ]


class Yolo11QnnDetector:
    """Persistent YOLO11n W8A16 detector for the AIBOX HTP backend."""

    def __init__(
        self,
        context_path: str | Path,
        *,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.50,
        allowed_classes: Sequence[str] | None = None,
        max_detections: int = 50,
        runner_path: str | Path | None = None,
        profile: bool = False,
        runner_command: Sequence[str] | None = None,
    ):
        self.context_path = Path(context_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.allowed_classes = (
            frozenset(allowed_classes)
            if allowed_classes is not None
            else DEFAULT_INDOOR_CLASSES
        )
        unknown = self.allowed_classes.difference(COCO_CLASSES)
        if unknown:
            raise ValueError(f"Unknown COCO classes: {sorted(unknown)}")
        self.max_detections = max_detections
        self.last_inference_ms = 0.0
        self.active_backend = "NPU (Persistent QNN YOLO11n W8A16)"
        self._estimator = PersistentQnnTensorEstimator(
            str(self.context_path),
            runner_path=runner_path,
            profile=profile,
            runner_command=runner_command,
            input_shape=YOLO_INPUT_SHAPE,
            output_shape=YOLO_OUTPUT_SHAPE,
            backend_name=self.active_backend,
            input_dtype=np.uint16,
            output_dtype=np.uint16,
            raw_io=True,
        )

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        input_tensor, transform = preprocess_yolo(frame_bgr)
        started = time.perf_counter()
        output = self._estimator.predict(input_tensor)
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        return decode_yolo11(
            output,
            transform,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
            allowed_classes=self.allowed_classes,
            max_detections=self.max_detections,
            output_scale=float(YOLO_OUTPUT_SCALE),
        )

    def close(self) -> None:
        self._estimator.close()

    @property
    def last_timing(self):
        return self._estimator.last_timing
