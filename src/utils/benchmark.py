import time
import os
import json
import numpy as np


def _process_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        # Linux target fallback; keeps inference usable when the optional
        # psutil package is unavailable.
        try:
            with open("/proc/self/statm", "r", encoding="ascii") as statm:
                resident_pages = int(statm.read().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
        except (OSError, IndexError, ValueError, AttributeError):
            return float("nan")

def run_benchmark(estimator, input_tensor: np.ndarray, 
                  warmup: int = 5, runs: int = 50) -> dict:
    """
    Run benchmark for the given estimator and input tensor.
    """
    if getattr(estimator, "active_backend", "") == "NPU (QNN CLI)":
        print("Detected QNN CLI backend, reducing benchmark runs to save time.")
        warmup = min(warmup, 1)
        runs = min(runs, 3)

    print(f"Starting benchmark... Warmup: {warmup}, Runs: {runs}")
    
    # Measure memory before
    mem_before = _process_rss_mb()
    
    # Warmup
    for _ in range(warmup):
        estimator.predict(input_tensor)
        
    # Measure memory after warmup (model loaded and memory allocated)
    mem_after = _process_rss_mb()
    
    # Benchmark runs
    latencies = []
    for _ in range(runs):
        start_time = time.perf_counter()
        estimator.predict(input_tensor)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000) # ms
        
    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    
    results = {
        "inference_latency_ms": {
            "mean": float(mean_lat),
            "median": float(np.median(latencies)),
            "min": float(np.min(latencies)),
            "max": float(np.max(latencies))
        },
        "fps": float(1000.0 / mean_lat) if mean_lat > 0 else 0.0,
        "memory_mb": {
            "before_inference": mem_before,
            "after_inference": mem_after,
            "delta": mem_after - mem_before
        }
    }
    
    return results

def print_benchmark_results(results: dict):
    print("="*40)
    print("BENCHMARK RESULTS")
    print("="*40)
    print(f"Inference Latency: {results['inference_latency_ms']['mean']:.2f} ms")
    print(f"FPS:               {results['fps']:.2f}")
    print(f"Memory Usage:      {results['memory_mb']['after_inference']:.2f} MB")
    print("="*40)
