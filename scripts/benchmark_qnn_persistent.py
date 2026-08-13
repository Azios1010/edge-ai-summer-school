"""Exercise one persistent QNN process repeatedly and report host latency/RSS."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.qnn_persistent_estimator import INPUT_SHAPE, PersistentQnnDepthEstimator


DEFAULT_CONTEXT = (
    PROJECT_ROOT
    / "models"
    / "depth_anything_v2_small"
    / "model_qnn"
    / "model.serialized.bin"
)


def process_rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as statm:
            resident_pages = int(statm.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError, AttributeError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--runner", default=None)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup must be >= 0")

    tensor = np.random.default_rng(args.seed).random(INPUT_SHAPE, dtype=np.float32)
    estimator = PersistentQnnDepthEstimator(
        args.context, runner_path=args.runner, profile=args.profile
    )
    runner_pid = estimator._process.pid
    try:
        for _ in range(args.warmup):
            estimator.predict(tensor)
        rss_before = process_rss_bytes()
        latencies = []
        for _ in range(args.runs):
            start = time.perf_counter()
            output = estimator.predict(tensor)
            latencies.append((time.perf_counter() - start) * 1000.0)
            if output.shape != (1, 1, 518, 518) or output.dtype != np.float32:
                raise RuntimeError(f"invalid output: shape={output.shape}, dtype={output.dtype}")
            if estimator._process.pid != runner_pid:
                raise RuntimeError("persistent runner process was restarted")
        rss_after = process_rss_bytes()
    finally:
        estimator.close()

    values = np.asarray(latencies)
    print(f"runner_pid={runner_pid}")
    print("context_initializations=1")
    print(f"executions={args.runs + args.warmup}")
    print(f"latency_ms_mean={values.mean():.3f}")
    print(f"latency_ms_median={np.median(values):.3f}")
    print(f"latency_ms_min={values.min():.3f}")
    print(f"latency_ms_max={values.max():.3f}")
    print(f"fps={1000.0 / values.mean():.3f}")
    if rss_before is not None and rss_after is not None:
        print(f"python_rss_delta_mb={(rss_after - rss_before) / (1024 * 1024):.3f}")
    else:
        print("python_rss_delta_mb=unavailable")


if __name__ == "__main__":
    main()
