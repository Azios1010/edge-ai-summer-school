import os
import sys
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)
import numpy as np
import time
from src.inference import create_estimator

def main():
    print("Testing NPU Estimator via create_estimator...")
    onnx_path = os.path.join(project_root, "models", "depth_anything_v2_small", "model.onnx")
    
    t0 = time.perf_counter()
    estimator = create_estimator(onnx_path, backend="npu")
    init_time = (time.perf_counter() - t0) * 1000
    print(f"Estimator initialized in {init_time:.2f} ms | Active backend: {estimator.active_backend}")
    
    dummy_input = np.random.randn(1, 518, 518, 3).astype(np.float32)
    
    print("Running warmup...")
    estimator.predict(dummy_input)
    
    print("Running 5 iterations on NPU...")
    latencies = []
    for i in range(5):
        t_start = time.perf_counter()
        raw_depth = estimator.predict(dummy_input)
        dt = (time.perf_counter() - t_start) * 1000
        latencies.append(dt)
        print(f"Iter {i+1}: {dt:.2f} ms | Output shape: {raw_depth.shape}")
        
    avg_lat = np.mean(latencies)
    print(f"NPU Test successful! Average latency: {avg_lat:.2f} ms ({1000.0/avg_lat:.2f} FPS)")

if __name__ == "__main__":
    main()
