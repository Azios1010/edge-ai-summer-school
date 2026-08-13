import os
import cv2

# Project root path (assuming config.py is in src/core/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Model config
MODEL_ONNX_PATH = os.path.join(ROOT_DIR, "models", "depth_anything_v2_small", "model.onnx")
MODEL_QNN_PATH = os.path.join(ROOT_DIR, "models", "depth_anything_v2_small", "model_qnn")
INPUT_SIZE = (518, 518)

# YOLO11n indoor object detection (QNN W8A16 context binary)
YOLO_QNN_CONTEXT_PATH = os.environ.get(
    "SS_EDGEAI_YOLO_CONTEXT",
    os.path.join(
        ROOT_DIR,
        "models",
        "yolo11n",
        "model_qnn",
        "yolo11n-w8a16.serialized.bin",
    ),
)
YOLO_CONFIDENCE_THRESHOLD = 0.45
YOLO_IOU_THRESHOLD = 0.50
YOLO_MAX_DETECTIONS = 50
YOLO_FRAME_INTERVAL = 3

# Optional local calibration for an *approximate* metre label. It has no
# default because the deployed Depth Anything model is relative-depth only.
# Example: "3.82:1.0, 2.47:2.0, 1.61:3.0" (raw relative depth : tape-measured m)
DISTANCE_CALIBRATION = os.environ.get("SS_EDGEAI_DISTANCE_CALIBRATION", "").strip()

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
