import numpy as np
import time
from src.models import create_estimator
from src.utils.benchmark import run_benchmark, print_benchmark_results
from src.core import config

def main():
    print("Loading estimator...")
    est = create_estimator(config.MODEL_ONNX_PATH, backend="npu")
    print("Active backend:", est.active_backend)
    
    dummy_input = np.random.randn(1, 518, 518, 3).astype(np.float32)
    
    # Run 10 benchmark iterations
    print("Running benchmark (warmup=2, runs=10)...")
    results = run_benchmark(est, dummy_input, warmup=2, runs=10)
    print_benchmark_results(results)

if __name__ == "__main__":
    main()
