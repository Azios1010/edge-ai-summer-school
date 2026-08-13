"""Compare one legacy qnn-net-run output with the persistent native runner."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.qnn_estimator import QnnDepthEstimator
from src.models.qnn_persistent_estimator import INPUT_SHAPE, PersistentQnnDepthEstimator


DEFAULT_CONTEXT = (
    PROJECT_ROOT
    / "models"
    / "depth_anything_v2_small"
    / "model_qnn"
    / "model.serialized.bin"
)


def describe(name: str, value: np.ndarray) -> None:
    print(
        f"{name}: shape={value.shape} dtype={value.dtype} "
        f"min={value.min():.7g} max={value.max():.7g} mean={value.mean():.7g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--runner", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tensor = np.random.default_rng(args.seed).random(INPUT_SHAPE, dtype=np.float32)
    legacy = QnnDepthEstimator(args.context)
    persistent = PersistentQnnDepthEstimator(args.context, runner_path=args.runner, profile=True)
    try:
        legacy_start = time.perf_counter()
        legacy_output = legacy.predict(tensor)
        legacy_ms = (time.perf_counter() - legacy_start) * 1000.0

        persistent_start = time.perf_counter()
        persistent_output = persistent.predict(tensor)
        persistent_ms = (time.perf_counter() - persistent_start) * 1000.0
    finally:
        persistent.close()

    difference = np.abs(legacy_output - persistent_output)
    describe("legacy", legacy_output)
    describe("persistent", persistent_output)
    print(f"MAE={difference.mean():.9g}")
    print(f"max_abs_difference={difference.max():.9g}")
    print(f"legacy_end_to_end_ms={legacy_ms:.3f}")
    print(f"persistent_end_to_end_ms={persistent_ms:.3f}")
    print(f"persistent_qnn_execute_ms={persistent.last_timing.get('qnn_execute_ms')}")


if __name__ == "__main__":
    main()
