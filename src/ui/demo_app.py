import os
os.environ["OPENCV_LOG_LEVEL"] = "OFF"
import gradio as gr
import cv2
import numpy as np
import argparse
import time

from src.core import config
from src.data.preprocess import preprocess
from src.models import create_estimator
from src.data.postprocess import postprocess
from src.utils.visualize import create_sidebyside
from src.utils.benchmark import run_benchmark
from src.utils.camera import CameraStream

# Global estimator instance
estimator = None
is_box_cam_running = False

def init_estimator(backend: str):
    global estimator
    if estimator is None or getattr(estimator, "backend", getattr(estimator, "active_backend", None)) != backend:
        estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend)

def process_image(image: np.ndarray, backend: str) -> np.ndarray:
    if image is None: return None
    init_estimator(backend)
    
    input_tensor, orig_size = preprocess(image_rgb=image, backend=backend)
    raw_depth = estimator.predict(input_tensor)
    _, depth_color_bgr = postprocess(raw_depth, orig_size)
    
    depth_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
    return create_sidebyside(image, depth_rgb)

# Display size for side-by-side output
_DISPLAY_W, _DISPLAY_H = 640, 360

def start_box_camera(backend: str):
    global is_box_cam_running, estimator
    is_box_cam_running = True
    init_estimator(backend)
    
    cam = CameraStream(source=2)
    try:
        while is_box_cam_running:
            frame_bgr = cam.read(copy=False)
            if frame_bgr is None:
                time.sleep(0.01)
                continue
                
            start_time = time.perf_counter()
            
            # Single resize for display, preprocess handles 518x518 internally
            frame_display = cv2.resize(frame_bgr, (_DISPLAY_W, _DISPLAY_H), interpolation=cv2.INTER_LINEAR)
            input_tensor, _ = preprocess(image_bgr=frame_display, backend=backend)
            raw_depth = estimator.predict(input_tensor)
            _, depth_color_bgr = postprocess(raw_depth, (_DISPLAY_H, _DISPLAY_W))
            
            side_by_side = create_sidebyside(frame_display, depth_color_bgr)
            
            process_time = time.perf_counter() - start_time
            fps = 1.0 / process_time if process_time > 0 else 0
            
            cv2.rectangle(side_by_side, (5, 45), (480, 105), (0, 0, 0), -1)
            cv2.putText(side_by_side, f"FPS: {fps:.1f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(side_by_side, f"Backend: {estimator.active_backend}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            yield cv2.cvtColor(side_by_side, cv2.COLOR_BGR2RGB)
    finally:
        cam.release()

def stop_box_camera():
    global is_box_cam_running
    is_box_cam_running = False

def process_camera_frame(frame: np.ndarray, backend: str) -> np.ndarray:
    if frame is None: return None
    start_time = time.perf_counter()
    
    init_estimator(backend)
    
    frame_resized = cv2.resize(frame, (_DISPLAY_W, _DISPLAY_H), interpolation=cv2.INTER_LINEAR)
    input_tensor, _ = preprocess(image_rgb=frame_resized, backend=backend)
    
    raw_depth = estimator.predict(input_tensor)
    _, depth_color_bgr = postprocess(raw_depth, (_DISPLAY_H, _DISPLAY_W))
    
    depth_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
    result = create_sidebyside(frame_resized, depth_rgb)
    
    process_time = time.perf_counter() - start_time
    fps = 1.0 / process_time if process_time > 0 else 0
    
    cv2.rectangle(result, (5, 45), (400, 105), (0, 0, 0), -1)
    cv2.putText(result, f"FPS: {fps:.1f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(result, f"Backend: {estimator.active_backend}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    return result

def run_bench(backend: str):
    init_estimator(backend)
    if backend in ["npu", "qnn"]:
        dummy_input = np.random.randn(1, 518, 518, 3).astype(np.float32)
    else:
        dummy_input = np.random.randn(1, 3, 518, 518).astype(np.float32)
    results = run_benchmark(estimator, dummy_input, config.BENCHMARK_WARMUP, config.BENCHMARK_RUNS)
    
    markdown_out = f"""
    ### Benchmark Results (Backend: {backend})
    * **Inference Latency:** {results['inference_latency_ms']['mean']:.2f} ms
    * **FPS:** {results['fps']:.2f}
    * **Memory Usage:** {results['memory_mb']['after_inference']:.2f} MB
    """
    return markdown_out

def create_demo():
    with gr.Blocks(title="EdgeDepth Prototype") as demo:
        gr.Markdown("# Depth Anything V2 Small - EdgeDepth Prototype")
        
        backend_radio = gr.Radio(["cpu", "npu"], value="npu", label="Inference Backend")
        
        with gr.Tabs():
            with gr.TabItem("Image"):
                with gr.Row():
                    img_input = gr.Image(label="Input Image")
                    img_output = gr.Image(label="Output (RGB | Depth)")
                img_btn = gr.Button("Process Image")
                img_btn.click(fn=process_image, inputs=[img_input, backend_radio], outputs=img_output)
                
            with gr.TabItem("Camera"):
                gr.Markdown("### Real-time Camera Depth Estimation")
                with gr.Tabs():
                    with gr.TabItem("AI Box Camera (Hardware Stream)"):
                        gr.Markdown("Xử lý camera kết nối trực tiếp với thiết bị AI Box (`/dev/video0`) bằng NPU")
                        box_cam_output = gr.Image(label="AI Box Stream (RGB | Depth)")
                        with gr.Row():
                            start_btn = gr.Button("Start AI Box Camera Stream", variant="primary")
                            stop_btn = gr.Button("Stop AI Box Camera Stream")
                        start_btn.click(fn=start_box_camera, inputs=[backend_radio], outputs=box_cam_output)
                        stop_btn.click(fn=stop_box_camera)
                        
                    with gr.TabItem("Laptop Webcam (Client Browser)"):
                        gr.Markdown("Real-time depth từ webcam trình duyệt laptop.")
                        cam_input = gr.Image(sources=["webcam"], streaming=True, label="Webcam")
                        cam_output = gr.Image(label="Real-time Output")
                        cam_input.stream(fn=process_camera_frame, inputs=[cam_input, backend_radio], outputs=cam_output)
                
            with gr.TabItem("Benchmark"):
                bench_btn = gr.Button("Run Benchmark")
                bench_out = gr.Markdown("Results will appear here.")
                bench_btn.click(fn=run_bench, inputs=[backend_radio], outputs=bench_out)
                
    return demo

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--backend", type=str, default="cpu")
    args = parser.parse_args()
    
    init_estimator(args.backend)
    demo = create_demo()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
