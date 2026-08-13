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
from src.data.postprocess import postprocess
from src.data.preprocess import preprocess
from src.models import create_estimator
from src.utils.benchmark import run_benchmark
from src.utils.camera import CameraStream
from src.utils.visualize import create_live_display, create_sidebyside


_DISPLAY_W, _DISPLAY_H = 640, 360

estimator = None
_estimator_lock = threading.Lock()
_box_camera_stop = threading.Event()
_box_camera_source = 2


def close_estimator() -> None:
    """Stop streaming and release the persistent native runner."""
    global estimator
    _box_camera_stop.set()
    with _estimator_lock:
        current, estimator = estimator, None
    close = getattr(current, "close", None)
    if callable(close):
        close()


atexit.register(close_estimator)


def init_estimator(backend: str):
    """Return one estimator for the selected backend, replacing it only on a switch."""
    global estimator
    requested = "npu" if backend == "qnn" else backend
    with _estimator_lock:
        if estimator is not None and getattr(estimator, "backend", None) == requested:
            return estimator

        previous = estimator
        estimator = None
        close = getattr(previous, "close", None)
        if callable(close):
            close()
        estimator = create_estimator(config.MODEL_ONNX_PATH, backend=requested)
        return estimator


def process_image(image: np.ndarray, backend: str) -> np.ndarray | None:
    if image is None:
        return None
    model = init_estimator(backend)
    input_tensor, original_size = preprocess(image_rgb=image, backend=backend)
    raw_depth = model.predict(input_tensor)
    _, depth_color_bgr = postprocess(raw_depth, original_size)
    depth_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
    return create_sidebyside(image, depth_rgb)


def start_box_camera(backend: str):
    """Stream newest /dev/video frame through one persistent QNN estimator."""
    _box_camera_stop.clear()
    model = init_estimator(backend)
    yield None, f"Đang mở `/dev/video{_box_camera_source}`…"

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
                    )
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
            input_tensor, original_size = preprocess(
                image_bgr=frame_display, backend=backend
            )
            raw_depth = model.predict(input_tensor)
            _, depth_color_bgr = postprocess(raw_depth, original_size)

            elapsed_s = time.perf_counter() - started_at
            fps = 1.0 / elapsed_s if elapsed_s > 0 else 0.0
            side_by_side = create_live_display(
                frame_display, depth_color_bgr, fps, model.active_backend
            )
            status = (
                f"**Đang chạy** — `{model.active_backend}` · "
                f"{fps:.2f} FPS · frame age {capture_age_ms:.1f} ms · "
                f"dropped {dropped}"
            )
            yield cv2.cvtColor(side_by_side, cv2.COLOR_BGR2RGB), status
    except GeneratorExit:
        raise
    except Exception as exc:
        print(f"AI Box camera stream failed: {exc}", flush=True)
        yield None, f"**Lỗi camera:** `{exc}`"
    finally:
        camera.release()
        _box_camera_stop.set()


def stop_box_camera() -> str:
    _box_camera_stop.set()
    return "Đã dừng camera."


def process_camera_frame(frame: np.ndarray, backend: str) -> np.ndarray | None:
    if frame is None:
        return None
    started_at = time.perf_counter()
    model = init_estimator(backend)

    frame_resized = cv2.resize(
        frame, (_DISPLAY_W, _DISPLAY_H), interpolation=cv2.INTER_LINEAR
    )
    input_tensor, original_size = preprocess(image_rgb=frame_resized, backend=backend)
    raw_depth = model.predict(input_tensor)
    _, depth_color_bgr = postprocess(raw_depth, original_size)
    depth_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
    result = create_sidebyside(frame_resized, depth_rgb)

    elapsed_s = time.perf_counter() - started_at
    fps = 1.0 / elapsed_s if elapsed_s > 0 else 0.0
    cv2.rectangle(result, (5, 45), (480, 105), (0, 0, 0), -1)
    cv2.putText(
        result,
        f"FPS: {fps:.1f}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        result,
        f"Backend: {model.active_backend}",
        (10, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    return result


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


def create_demo():
    with gr.Blocks(title="EdgeDepth Prototype") as demo:
        gr.Markdown("# Depth Anything V2 Small — Persistent QNN HTP Demo")
        backend_radio = gr.Radio(
            ["cpu", "npu"], value="npu", label="Inference Backend"
        )

        with gr.Tabs():
            with gr.TabItem("Image"):
                with gr.Row():
                    image_input = gr.Image(label="Input Image")
                    image_output = gr.Image(label="Output (RGB | Depth)")
                image_button = gr.Button("Process Image")
                image_button.click(
                    fn=process_image,
                    inputs=[image_input, backend_radio],
                    outputs=image_output,
                )

            with gr.TabItem("Camera"):
                gr.Markdown("### Real-time Camera Depth Estimation")
                with gr.Tabs():
                    with gr.TabItem("AI Box Camera (Hardware Stream)"):
                        gr.Markdown(
                            "Camera gắn trực tiếp với AI Box (`/dev/video2`), "
                            "xử lý bằng persistent QNN HTP."
                        )
                        box_camera_output = gr.Image(
                            label="AI Box Stream (RGB | Depth)", streaming=True
                        )
                        box_camera_status = gr.Markdown("Camera đang dừng.")
                        with gr.Row():
                            start_button = gr.Button(
                                "Start AI Box Camera Stream", variant="primary"
                            )
                            stop_button = gr.Button("Stop AI Box Camera Stream")

                        camera_event = start_button.click(
                            fn=start_box_camera,
                            inputs=backend_radio,
                            outputs=[box_camera_output, box_camera_status],
                            concurrency_limit=1,
                            concurrency_id="ai_box_camera",
                        )
                        stop_button.click(
                            fn=stop_box_camera,
                            outputs=box_camera_status,
                            queue=False,
                            cancels=[camera_event],
                        )

                    with gr.TabItem("Laptop Webcam (Client Browser)"):
                        gr.Markdown("Real-time depth từ webcam của trình duyệt laptop.")
                        camera_input = gr.Image(
                            sources=["webcam"], streaming=True, label="Webcam"
                        )
                        camera_output = gr.Image(label="Real-time Output")
                        camera_input.stream(
                            fn=process_camera_frame,
                            inputs=[camera_input, backend_radio],
                            outputs=camera_output,
                            concurrency_limit=1,
                        )

            with gr.TabItem("Benchmark"):
                benchmark_button = gr.Button("Run Benchmark")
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
        close_estimator()


if __name__ == "__main__":
    main()
