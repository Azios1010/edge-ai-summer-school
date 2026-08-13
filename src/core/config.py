import os
import cv2

# Project root path (assuming config.py is in src/core/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Model config
MODEL_ONNX_PATH = os.path.join(ROOT_DIR, "models", "depth_anything_v2_small", "model.onnx")
MODEL_QNN_PATH = os.path.join(ROOT_DIR, "models", "depth_anything_v2_small", "model_qnn")
INPUT_SIZE = (518, 518)

# Data paths
INPUT_DIR = os.path.join(ROOT_DIR, "data", "input")
OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "output")

# Visualization
COLORMAP = cv2.COLORMAP_INFERNO

# Benchmark
BENCHMARK_WARMUP = 5
BENCHMARK_RUNS = 50
BACKEND = "cpu" # Default backend

# Ensure directories exist
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_ONNX_PATH), exist_ok=True)
