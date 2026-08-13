import argparse
import atexit
import os
import threading
import time

os.environ["OPENCV_LOG_LEVEL"] = "OFF"

import cv2
import gradio as gr
import numpy as np

from src.core import config
from src.detection.announcements import browser_speech_payload
from src.detection.distance import RelativeDepthCalibration
from src.detection.pipeline import DepthDetectionPipeline
from src.detection.yolo11 import Yolo11QnnDetector
from src.models import create_estimator
from src.utils.benchmark import run_benchmark
from src.utils.camera import CameraStream


_DISPLAY_W, _DISPLAY_H = 640, 360

estimator = None
detector = None
_estimator_lock = threading.Lock()
_detector_lock = threading.Lock()
_box_camera_stop = threading.Event()
_box_camera_source = 2


def close_models() -> None:
    """Stop streaming and release both persistent native QNN runners."""
    global estimator, detector
    _box_camera_stop.set()
    with _estimator_lock:
        current_estimator, estimator = estimator, None
    with _detector_lock:
        current_detector, detector = detector, None
    for current in (current_detector, current_estimator):
        close = getattr(current, "close", None)
        if callable(close):
            close()


atexit.register(close_models)


def init_estimator(backend: str):
    """Reuse the current depth estimator, replacing it only on a backend switch."""
    global estimator
    requested = "npu" if backend == "qnn" else backend
    with _estimator_lock:
        if estimator is not None and getattr(estimator, "backend", None) == requested:
            return estimator
        previous, estimator = estimator, None
        close = getattr(previous, "close", None)
        if callable(close):
            close()
        estimator = create_estimator(config.MODEL_ONNX_PATH, backend=requested)
        return estimator


def init_detector(confidence_threshold: float):
    """Reuse one persistent YOLO11n QNN context and update its threshold."""
    global detector
    with _detector_lock:
        if detector is None:
            detector = Yolo11QnnDetector(
                config.YOLO_QNN_CONTEXT_PATH,
                confidence_threshold=confidence_threshold,
                iou_threshold=config.YOLO_IOU_THRESHOLD,
                max_detections=config.YOLO_MAX_DETECTIONS,
            )
        else:
            detector.confidence_threshold = confidence_threshold
        return detector


def create_pipeline(
    backend: str,
    detection_enabled: bool,
    body_build_enabled: bool,
    confidence_threshold: float,
    *,
    parallel: bool = False,
) -> DepthDetectionPipeline:
    depth_model = init_estimator(backend)
    yolo = init_detector(confidence_threshold) if detection_enabled else None
    calibration = RelativeDepthCalibration.from_text(config.DISTANCE_CALIBRATION)
    return DepthDetectionPipeline(
        depth_model,
        backend=backend,
        detector=yolo,
        body_build_enabled=body_build_enabled,
        distance_calibration=calibration,
        tracking_enabled=detection_enabled,
        parallel=parallel,
        detection_interval=config.YOLO_FRAME_INTERVAL,
    )


def process_image(
    image_rgb: np.ndarray,
    backend: str,
    detection_enabled: bool,
    body_build_enabled: bool,
    confidence_threshold: float,
) -> np.ndarray | None:
    if image_rgb is None:
        return None
    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    frame_bgr = cv2.resize(
        frame_bgr, (_DISPLAY_W, _DISPLAY_H), interpolation=cv2.INTER_LINEAR
    )
    pipeline = create_pipeline(
        backend,
        detection_enabled,
        body_build_enabled,
        confidence_threshold,
    )
    result = pipeline.process(frame_bgr)
    return cv2.cvtColor(result.display_bgr, cv2.COLOR_BGR2RGB)


def start_box_camera(
    backend: str,
    detection_enabled: bool,
    body_build_enabled: bool,
    speech_enabled: bool,
    confidence_threshold: float,
):
    """Stream newest /dev/video frame through persistent QNN models."""
    _box_camera_stop.clear()
    try:
        pipeline = create_pipeline(
            backend,
            detection_enabled,
            body_build_enabled,
            confidence_threshold,
            parallel=True,
        )
    except Exception as exc:
        yield None, f"**Lỗi khởi tạo model:** `{exc}`", ""
        return

    mode = "Depth + YOLO11n" if detection_enabled else "Depth only"
    yield None, f"Đang mở `/dev/video{_box_camera_source}` — {mode}…", ""

    camera = CameraStream(source=_box_camera_source)
    last_sequence = -1
    startup_deadline = time.monotonic() + 10.0
    try:
        while not _box_camera_stop.is_set():
            frame_bgr, sequence, captured_at = camera.read_latest(
                last_sequence, copy=False
            )
            if frame_bgr is None:
                if time.monotonic() >= startup_deadline:
                    yield None, (
                        f"Không đọc được frame từ `/dev/video{_box_camera_source}`."
                    ), ""
                    return
                time.sleep(0.01)
                continue

            dropped = max(0, sequence - last_sequence - 1) if last_sequence >= 0 else 0
            last_sequence = sequence
            started_at = time.perf_counter()
            capture_age_ms = (started_at - captured_at) * 1000.0
            frame_display = cv2.resize(
                frame_bgr,
                (_DISPLAY_W, _DISPLAY_H),
                interpolation=cv2.INTER_LINEAR,
            )
            result = pipeline.process(frame_display)
            detection_text = (
                f" · YOLO {result.detection_ms:.1f} ms · objects {len(result.detections)}"
                if detection_enabled
                else ""
            )
            status = (
                f"**Đang chạy** — {result.fps:.2f} FPS · "
                f"Depth {result.depth_ms:.1f} ms{detection_text} · "
                f"total {result.total_ms:.1f} ms · frame age {capture_age_ms:.1f} ms · "
                f"dropped {dropped}"
            )
            speech = (
                browser_speech_payload(result.announcement)
                if speech_enabled and result.announcement
                else ""
            )
            yield (
                cv2.cvtColor(result.display_bgr, cv2.COLOR_BGR2RGB),
                status,
                speech,
            )
    except GeneratorExit:
        raise
    except Exception as exc:
        print(f"AI Box camera stream failed: {exc}", flush=True)
        yield None, f"**Lỗi camera/pipeline:** `{exc}`", ""
    finally:
        camera.release()
        pipeline.close()
        _box_camera_stop.set()


def stop_box_camera() -> tuple[str, str]:
    _box_camera_stop.set()
    return "Đã dừng camera.", ""


def process_camera_frame(
    frame_rgb: np.ndarray,
    backend: str,
    detection_enabled: bool,
    body_build_enabled: bool,
    confidence_threshold: float,
) -> np.ndarray | None:
    if frame_rgb is None:
        return None
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    frame_bgr = cv2.resize(
        frame_bgr, (_DISPLAY_W, _DISPLAY_H), interpolation=cv2.INTER_LINEAR
    )
    pipeline = create_pipeline(
        backend,
        detection_enabled,
        body_build_enabled,
        confidence_threshold,
    )
    result = pipeline.process(frame_bgr)
    return cv2.cvtColor(result.display_bgr, cv2.COLOR_BGR2RGB)


def run_bench(backend: str) -> str:
    model = init_estimator(backend)
    if backend in ["npu", "qnn"]:
        dummy_input = np.random.randn(1, 518, 518, 3).astype(np.float32)
    else:
        dummy_input = np.random.randn(1, 3, 518, 518).astype(np.float32)
    results = run_benchmark(
        model, dummy_input, config.BENCHMARK_WARMUP, config.BENCHMARK_RUNS
    )
    return f"""
### Benchmark Results (Backend: {backend})
* **Inference Latency:** {results['inference_latency_ms']['mean']:.2f} ms
* **FPS:** {results['fps']:.2f}
* **Memory Usage:** {results['memory_mb']['after_inference']:.2f} MB
"""


_BROWSER_SPEECH_JS = """
(payload) => {
  if (!payload) return;
  try {
    const event = JSON.parse(payload);
    if (!event.text || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(event.text);
    utterance.lang = event.lang || "vi-VN";
    utterance.rate = 1.0;
    window.speechSynthesis.speak(utterance);
  } catch (error) {
    console.error("EdgeDepth speech error", error);
  }
}
"""


def create_demo():
    with gr.Blocks(title="EdgeDepth + YOLO11n") as demo:
        gr.Markdown("# Depth Anything V2 + YOLO11n — Persistent QNN HTP Demo")
        with gr.Row():
            backend_radio = gr.Radio(
                ["cpu", "npu"], value="npu", label="Depth inference backend"
            )
            detection_enabled = gr.Checkbox(
                value=True, label="YOLO11n indoor detection"
            )
            body_build_enabled = gr.Checkbox(
                value=False,
                label="Ước lượng vóc dáng (thử nghiệm)",
            )
            speech_enabled = gr.Checkbox(
                value=False, label="Đọc thông báo bằng loa trình duyệt"
            )
        confidence_threshold = gr.Slider(
            minimum=0.10,
            maximum=0.90,
            value=config.YOLO_CONFIDENCE_THRESHOLD,
            step=0.05,
            label="YOLO confidence threshold",
        )
        gr.Markdown(
            "Depth hiển thị là **relative depth**, chưa phải mét. "
            "Ước lượng vóc dáng chỉ là mô tả hình ảnh thô, không phải BMI hay chẩn đoán sức khỏe."
        )

        with gr.Tabs():
            with gr.TabItem("Image"):
                with gr.Row():
                    image_input = gr.Image(label="Input image")
                    image_output = gr.Image(label="RGB | Depth + detections")
                image_button = gr.Button("Process image")
                image_button.click(
                    fn=process_image,
                    inputs=[
                        image_input,
                        backend_radio,
                        detection_enabled,
                        body_build_enabled,
                        confidence_threshold,
                    ],
                    outputs=image_output,
                )

            with gr.TabItem("Camera"):
                gr.Markdown("### Real-time camera depth and indoor-object detection")
                with gr.Tabs():
                    with gr.TabItem("AI Box Camera"):
                        gr.Markdown(
                            "Camera gắn trực tiếp với AI Box; Depth và YOLO chạy bằng "
                            "persistent QNN HTP contexts."
                        )
                        box_camera_output = gr.Image(
                            label="AI Box stream (RGB | Depth + detections)",
                            streaming=True,
                        )
                        box_camera_status = gr.Markdown("Camera đang dừng.")
                        speech_payload = gr.Textbox(visible=False)
                        with gr.Row():
                            start_button = gr.Button(
                                "Start AI Box Camera Stream", variant="primary"
                            )
                            stop_button = gr.Button("Stop AI Box Camera Stream")

                        camera_event = start_button.click(
                            fn=start_box_camera,
                            inputs=[
                                backend_radio,
                                detection_enabled,
                                body_build_enabled,
                                speech_enabled,
                                confidence_threshold,
                            ],
                            outputs=[
                                box_camera_output,
                                box_camera_status,
                                speech_payload,
                            ],
                            concurrency_limit=1,
                            concurrency_id="ai_box_camera",
                        )
                        stop_button.click(
                            fn=stop_box_camera,
                            outputs=[box_camera_status, speech_payload],
                            queue=False,
                            cancels=[camera_event],
                        )
                        speech_payload.change(
                            fn=None,
                            inputs=speech_payload,
                            js=_BROWSER_SPEECH_JS,
                            queue=False,
                        )

                    with gr.TabItem("Laptop Webcam"):
                        gr.Markdown("Camera do trình duyệt laptop cung cấp.")
                        camera_input = gr.Image(
                            sources=["webcam"], streaming=True, label="Webcam"
                        )
                        camera_output = gr.Image(label="Real-time output")
                        camera_input.stream(
                            fn=process_camera_frame,
                            inputs=[
                                camera_input,
                                backend_radio,
                                detection_enabled,
                                body_build_enabled,
                                confidence_threshold,
                            ],
                            outputs=camera_output,
                            concurrency_limit=1,
                        )

            with gr.TabItem("Benchmark"):
                benchmark_button = gr.Button("Run Depth Benchmark")
                benchmark_output = gr.Markdown("Results will appear here.")
                benchmark_button.click(
                    fn=run_bench,
                    inputs=backend_radio,
                    outputs=benchmark_output,
                    concurrency_limit=1,
                )

    return demo.queue(default_concurrency_limit=4, max_size=32)


def main() -> None:
    global _box_camera_source
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--backend", choices=["cpu", "npu"], default="npu")
    parser.add_argument("--camera", type=int, default=2)
    args = parser.parse_args()

    _box_camera_source = args.camera
    init_estimator(args.backend)
    demo = create_demo()
    try:
        demo.launch(
            server_name="0.0.0.0",
            server_port=args.port,
            share=args.share,
            show_error=True,
        )
    finally:
        close_models()


if __name__ == "__main__":
    main()
