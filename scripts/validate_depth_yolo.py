"""One-frame AIBOX validation for persistent Depth Anything V2 + YOLO11n."""

import argparse
from pathlib import Path
import statistics
import time

import cv2

from src.core import config
from src.detection.pipeline import DepthDetectionPipeline
from src.detection.yolo11 import Yolo11QnnDetector
from src.models import create_estimator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument("--image", type=str)
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/depth_yolo_validation.jpg",
    )
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--body-build", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--detection-interval", type=int, default=3)
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {args.image}")
    else:
        camera = cv2.VideoCapture(args.camera)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Cannot open /dev/video{args.camera}")
            frame = None
            # USB webcams commonly deliver black/stale frames while exposure starts.
            deadline = time.monotonic() + 3.0
            best_brightness = -1.0
            while time.monotonic() < deadline:
                ok, candidate = camera.read()
                if ok and candidate is not None:
                    brightness = float(candidate.mean())
                    if brightness > best_brightness:
                        frame = candidate.copy()
                        best_brightness = brightness
                time.sleep(0.03)
            if frame is None:
                raise RuntimeError(f"Cannot read frame from /dev/video{args.camera}")
            print(f"camera_mean_brightness={best_brightness:.3f}")
        finally:
            camera.release()

    frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
    depth = create_estimator(config.MODEL_ONNX_PATH, backend="npu", profile=True)
    yolo = None
    try:
        yolo = Yolo11QnnDetector(
            config.YOLO_QNN_CONTEXT_PATH,
            confidence_threshold=args.confidence,
            profile=True,
        )
        pipeline = DepthDetectionPipeline(
            depth,
            backend="npu",
            detector=yolo,
            body_build_enabled=args.body_build,
            parallel=True,
            detection_interval=args.detection_interval,
        )
        for _ in range(args.warmup):
            pipeline.process(frame)

        depth_times = []
        yolo_times = []
        total_times = []
        result = None
        for _ in range(args.runs):
            result = pipeline.process(frame)
            depth_times.append(result.depth_ms)
            yolo_times.append(result.detection_ms)
            total_times.append(result.total_ms)
        assert result is not None

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), result.display_bgr):
            raise RuntimeError(f"Failed to write {output_path}")

        print("DEPTH + YOLO VALIDATION: PASS")
        print(f"output={output_path.resolve()}")
        print(f"detections={len(result.detections)}")
        for detection in result.detections:
            print(
                f"  track={detection.track_id} class={detection.class_name} "
                f"confidence={detection.confidence:.3f} box={detection.box} "
                f"relative_depth={detection.relative_depth:.6f} "
                f"body_build={detection.body_build or 'disabled'}"
            )
        mean_total = statistics.fmean(total_times)
        print(
            f"runs={args.runs} warmup={args.warmup} scheduling=latest-result "
            f"detection_interval={args.detection_interval}"
        )
        print(
            f"depth_ms_mean={statistics.fmean(depth_times):.3f} "
            f"depth_ms_median={statistics.median(depth_times):.3f}"
        )
        print(
            f"yolo_ms_mean={statistics.fmean(yolo_times):.3f} "
            f"yolo_ms_median={statistics.median(yolo_times):.3f}"
        )
        print(
            f"total_ms_mean={mean_total:.3f} "
            f"total_ms_median={statistics.median(total_times):.3f} "
            f"fps={1000.0 / mean_total:.3f}"
        )
        if result.announcement:
            print(f"announcement={result.announcement}")
    finally:
        if "pipeline" in locals():
            pipeline.close()
        if yolo is not None:
            yolo.close()
        close = getattr(depth, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
