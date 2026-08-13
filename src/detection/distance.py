"""Optional, local calibration for Depth Anything relative depth.

Depth Anything V2 Small produces relative depth, not a universal metric scale.
This module deliberately does not provide a default conversion factor. Instead,
it maps samples collected with the same camera position and demo scene to a
short, bounded, piecewise-linear estimate in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np


@dataclass(frozen=True)
class RelativeDepthCalibration:
    """Empirical mapping of raw relative-depth samples to metres.

    ``anchors`` are ``(raw_relative_depth, measured_metres)`` pairs. The
    calibration is intentionally bounded: returning ``None`` outside the
    measured range is safer than pretending that a local demo fit generalises
    to an unseen scene.
    """

    anchors: tuple[tuple[float, float], ...]

    @classmethod
    def from_text(cls, text: str | None) -> "RelativeDepthCalibration | None":
        """Parse ``relative:metres`` pairs separated by commas or semicolons.

        For example: ``"3.82:1.0, 2.47:2.0, 1.61:3.0"``. Raw relative-depth
        values must be read from this application's debug label while the
        AIBOX camera is fixed in its intended demo position.
        """
        if not text or not text.strip():
            return None

        parsed: list[tuple[float, float]] = []
        for item in re.split(r"[;,]", text):
            value = item.strip()
            if not value:
                continue
            try:
                relative_text, metres_text = value.split(":", maxsplit=1)
                relative = float(relative_text.strip())
                metres = float(metres_text.strip())
            except ValueError as exc:
                raise ValueError(
                    "Distance calibration must use relative:metres pairs, "
                    "for example '3.82:1.0, 2.47:2.0, 1.61:3.0'."
                ) from exc
            if not math.isfinite(relative) or not math.isfinite(metres) or metres <= 0:
                raise ValueError("Distance calibration values must be finite; metres must be > 0.")
            parsed.append((relative, metres))

        if len(parsed) < 2:
            raise ValueError("At least two measured distance anchors are required.")

        parsed.sort(key=lambda item: item[0])
        if any(
            math.isclose(left[0], right[0], rel_tol=0.0, abs_tol=1e-8)
            for left, right in zip(parsed, parsed[1:])
        ):
            raise ValueError("Distance calibration contains duplicate relative-depth anchors.")
        return cls(tuple(parsed))

    def estimate_metres(self, relative_depth: float) -> float | None:
        """Return a bounded local estimate, or ``None`` outside calibration."""
        if not math.isfinite(relative_depth):
            return None
        raw_values = np.asarray([anchor[0] for anchor in self.anchors], dtype=np.float32)
        metre_values = np.asarray([anchor[1] for anchor in self.anchors], dtype=np.float32)
        if relative_depth < float(raw_values[0]) or relative_depth > float(raw_values[-1]):
            return None
        return float(np.interp(relative_depth, raw_values, metre_values))
