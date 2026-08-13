import argparse
import cv2
import time
from src.core import config
from src.data.preprocess import preprocess
from src.models import create_estimator
from src.data.postprocess import postprocess
from src.utils.visualize import save_sidebyside, show_sidebyside, create_sidebyside, create_live_display
from src.utils.benchmark import run_benchmark, print_benchmark_results
from src.utils.camera import CameraStream

def process_image(image_path: str, output_path: str, backend: str, show: bool = False, run_bench: bool = False, profile: bool = False):
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend, profile=profile)
    
    input_tensor, orig_size = preprocess(image_path=image_path, backend=backend)
    
    if run_bench:
        results = run_benchmark(estimator, input_tensor, config.BENCHMARK_WARMUP, config.BENCHMARK_RUNS)
        print_benchmark_results(results)
        return
        
    raw_depth = estimator.predict(input_tensor)
    _, depth_color = postprocess(raw_depth, orig_size)
    
    rgb = cv2.imread(image_path)
    if output_path:
        save_sidebyside(rgb, depth_color, output_path)
        print(f"Saved result to {output_path}")
        
    if show:
        show_sidebyside(rgb, depth_color)
        cv2.waitKey(0)

def process_video(video_path: str, output_path: str, backend: str, show: bool = False, profile: bool = False):
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend, profile=profile)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error opening video stream or file: {video_path}")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height)) # Side-by-side width
        
    if show:
        cv2.namedWindow("Video Depth", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        input_tensor, orig_size = preprocess(image_bgr=frame, backend=backend)
        raw_depth = estimator.predict(input_tensor)
        _, depth_color = postprocess(raw_depth, orig_size)
        
        side_by_side = create_sidebyside(frame, depth_color)
        
        if out:
            out.write(side_by_side)
            
        if show:
            cv2.imshow("Video Depth", side_by_side)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

def process_camera_live(source, output_path: str, backend: str, show: bool = False, profile: bool = False):
    print(f"Loading Depth Estimator on {backend}...")
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend, profile=profile)
    print(f"Connecting to camera stream: {source}...")
    cam = CameraStream(source)
    print("Camera stream connected! Starting depth estimation (Press 'q' on OpenCV window to quit)...")
    
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 30, (1280, 360)) # 2x 640x360
        
    if show:
        cv2.namedWindow("Live Depth", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Live Depth", 1280, 360)

    frame_count = 0
    last_sequence = -1
    try:
        while True:
            frame, sequence, captured_at = cam.read_latest(last_sequence, copy=False)
            if frame is None:
                time.sleep(0.01)
                continue
            dropped_frames = max(0, sequence - last_sequence - 1) if last_sequence >= 0 else 0
            last_sequence = sequence
            frame_count += 1
            frame_start = time.perf_counter()
            capture_age_ms = (frame_start - captured_at) * 1000.0

            # Resize frame early to save pipeline overhead
            pre_start = time.perf_counter()
            frame_resized = cv2.resize(frame, (640, 360))
            input_tensor, orig_size = preprocess(image_bgr=frame_resized, backend=backend)
            preprocess_ms = (time.perf_counter() - pre_start) * 1000.0

            inference_start = time.perf_counter()
            raw_depth = estimator.predict(input_tensor)
            inference_ms = (time.perf_counter() - inference_start) * 1000.0

            post_start = time.perf_counter()
            _, depth_color = postprocess(raw_depth, orig_size)
            postprocess_ms = (time.perf_counter() - post_start) * 1000.0

            core_ms = (time.perf_counter() - frame_start) * 1000.0
            core_fps = 1000.0 / core_ms if core_ms > 0 else 0
            display_start = time.perf_counter()
            side_by_side = create_live_display(frame_resized, depth_color, core_fps, estimator.active_backend)
            visualization_ms = (time.perf_counter() - display_start) * 1000.0

            timing = getattr(estimator, "last_timing", {})
            qnn_ms = timing.get("qnn_execute_ms")
            qnn_text = f"{qnn_ms:.1f}" if qnn_ms is not None else "n/a"
            ipc_read_ms = timing.get("ipc_read_ms")
            ipc_read_text = f"{ipc_read_ms:.1f}" if ipc_read_ms is not None else "n/a"

            output_start = time.perf_counter()
            if out:
                out.write(side_by_side)
            output_ms = (time.perf_counter() - output_start) * 1000.0

            should_stop = False
            if show:
                cv2.imshow("Live Depth", side_by_side)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    should_stop = True

            total_ms = (time.perf_counter() - frame_start) * 1000.0
            fps = 1000.0 / total_ms if total_ms > 0 else 0
            print(
                f"[Frame {frame_count}] pre={preprocess_ms:.1f} ms | "
                f"ipc_write={timing.get('ipc_write_ms', 0.0):.1f} ms | "
                f"ipc_read={ipc_read_text} ms | qnn={qnn_text} ms | "
                f"post={postprocess_ms:.1f} ms | visualize={visualization_ms:.1f} ms | "
                f"output={output_ms:.1f} ms | total={total_ms:.1f} ms | FPS={fps:.2f} | "
                f"capture_age={capture_age_ms:.1f} ms | dropped={dropped_frames} | "
                f"backend={estimator.active_backend}"
            )
            if should_stop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if out: out.release()
        cv2.destroyAllWindows()
        close = getattr(estimator, "close", None)
        if callable(close):
            close()

def main():
    parser = argparse.ArgumentParser(description="EdgeDepth CLI Pipeline")
    parser.add_argument("--input", type=str, help="Input image or video path")
    parser.add_argument("--camera", type=str, help="Camera index (e.g. 0) or RTSP/TCP stream URL")
    parser.add_argument("--output", type=str, help="Output path")
    parser.add_argument("--backend", type=str, default=config.BACKEND, choices=["cpu", "npu", "qnn"], help="Inference backend")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode")
    parser.add_argument("--show", action="store_true", help="Show visualization")
    parser.add_argument("--profile", action="store_true", help="Enable per-frame native QNN timing")
    
    args = parser.parse_args()
    
    if args.camera is not None:
        cam_source = int(args.camera) if args.camera.isdigit() else args.camera
        process_camera_live(cam_source, args.output, args.backend, args.show, args.profile)
    elif args.input:
        is_video = args.input.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
        if is_video:
            process_video(args.input, args.output, args.backend, args.show, args.profile)
        else:
            process_image(args.input, args.output, args.backend, args.show, args.benchmark, args.profile)
    else:
        print("Error: Must provide either --input or --camera")

if __name__ == "__main__":
    main()
