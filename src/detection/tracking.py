from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np

from src.detection.yolo11 import Detection


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_id: int
    box: tuple[float, float, float, float]
    hits: int
    last_seen: float
    last_announced: float = float("-inf")


class IouTracker:
    """Small dependency-free tracker for announcement stability, not re-identification."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_age_seconds: float = 1.5,
        confirmation_hits: int = 3,
        announcement_cooldown_seconds: float = 10.0,
    ):
        self.iou_threshold = iou_threshold
        self.max_age_seconds = max_age_seconds
        self.confirmation_hits = confirmation_hits
        self.announcement_cooldown_seconds = announcement_cooldown_seconds
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(
        self, detections: Sequence[Detection], now: float | None = None
    ) -> tuple[list[Detection], list[Detection]]:
        timestamp = time.monotonic() if now is None else now
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if timestamp - track.last_seen > self.max_age_seconds
        ]
        for track_id in expired:
            del self._tracks[track_id]

        candidates = set(self._tracks)
        tracked: list[Detection] = []
        announceable: list[Detection] = []
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            best_id = None
            best_iou = self.iou_threshold
            for track_id in candidates:
                track = self._tracks[track_id]
                if track.class_id != detection.class_id:
                    continue
                score = _iou(track.box, detection.box)
                if score >= best_iou:
                    best_id = track_id
                    best_iou = score

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                self._tracks[best_id] = _Track(
                    best_id,
                    detection.class_id,
                    detection.box,
                    hits=1,
                    last_seen=timestamp,
                )
            else:
                candidates.remove(best_id)
                track = self._tracks[best_id]
                track.box = detection.box
                track.hits += 1
                track.last_seen = timestamp

            track = self._tracks[best_id]
            with_id = detection.with_updates(track_id=best_id)
            tracked.append(with_id)
            if (
                track.hits >= self.confirmation_hits
                and timestamp - track.last_announced >= self.announcement_cooldown_seconds
            ):
                track.last_announced = timestamp
                announceable.append(with_id)
        return tracked, announceable
