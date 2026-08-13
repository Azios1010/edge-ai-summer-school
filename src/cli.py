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

def process_image(image_path: str, output_path: str, backend: str, show: bool = False, run_bench: bool = False):
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend)
    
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

def process_video(video_path: str, output_path: str, backend: str, show: bool = False):
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend)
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

def process_camera_live(source, output_path: str, backend: str, show: bool = False):
    print(f"Loading Depth Estimator on {backend}...")
    estimator = create_estimator(config.MODEL_ONNX_PATH, backend=backend)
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
    try:
        while True:
            frame = cam.read(copy=False)
            if frame is None:
                time.sleep(0.01)
                continue
                
            frame_count += 1
            t0 = time.perf_counter()
            
            # Resize frame early to save pipeline overhead
            frame_resized = cv2.resize(frame, (640, 360))
            
            input_tensor, orig_size = preprocess(image_bgr=frame_resized, backend=backend)
            raw_depth = estimator.predict(input_tensor)
            _, depth_color = postprocess(raw_depth, orig_size)
            
            dt = (time.perf_counter() - t0) * 1000
            fps = 1000.0 / dt if dt > 0 else 0
            print(f"[Frame {frame_count}] Inference time: {dt:.1f} ms | FPS: {fps:.2f}")
            
            side_by_side = create_live_display(frame_resized, depth_color, fps, estimator.active_backend)
            
            if out:
                out.write(side_by_side)
                
            if show:
                cv2.imshow("Live Depth", side_by_side)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if out: out.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="EdgeDepth CLI Pipeline")
    parser.add_argument("--input", type=str, help="Input image or video path")
    parser.add_argument("--camera", type=str, help="Camera index (e.g. 0) or RTSP/TCP stream URL")
    parser.add_argument("--output", type=str, help="Output path")
    parser.add_argument("--backend", type=str, default=config.BACKEND, choices=["cpu", "npu", "qnn"], help="Inference backend")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode")
    parser.add_argument("--show", action="store_true", help="Show visualization")
    
    args = parser.parse_args()
    
    if args.camera is not None:
        cam_source = int(args.camera) if args.camera.isdigit() else args.camera
        process_camera_live(cam_source, args.output, args.backend, args.show)
    elif args.input:
        is_video = args.input.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
        if is_video:
            process_video(args.input, args.output, args.backend, args.show)
        else:
            process_image(args.input, args.output, args.backend, args.show, args.benchmark)
    else:
        print("Error: Must provide either --input or --camera")

if __name__ == "__main__":
    main()
