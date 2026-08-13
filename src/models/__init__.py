import os
from src.models.ort_estimator import OrtDepthEstimator
from src.models.qnn_estimator import QnnDepthEstimator

def _find_qnn_model(onnx_path: str):
    """Locate QNN compiled model binary relative to ONNX model."""
    model_dir = os.path.dirname(onnx_path)
    bin_path = os.path.join(model_dir, "model_qnn", "model.serialized.bin")
    dlc_path = os.path.join(model_dir, "model_qnn", "model.dlc")
    
    if os.path.exists(bin_path):
        return bin_path
    if os.path.exists(dlc_path):
        return dlc_path
    return None

def create_estimator(onnx_path: str, backend: str = "cpu"):
    if backend == "npu":
        # Priority 1: ORT with QNN Execution Provider
        try:
            ort_est = OrtDepthEstimator(onnx_path, backend)
            if ort_est.active_backend == "NPU (ONNX Runtime QNN)":
                return ort_est
            else:
                print("OrtDepthEstimator fell back to CPU. Trying alternatives...")
        except Exception as e:
            print(f"Failed to initialize OrtDepthEstimator for NPU: {e}")
        
        target_model = _find_qnn_model(onnx_path)
        
        # Priority 2: QAI AppBuilder (direct NPU, no subprocess)
        if target_model:
            try:
                from src.models.appbuilder_estimator import AppBuilderDepthEstimator
                return AppBuilderDepthEstimator(target_model)
            except ImportError:
                print("qai_appbuilder not installed. Trying QNN CLI...")
            except Exception as e:
                print(f"Failed to initialize AppBuilder Estimator: {e}. Trying QNN CLI...")
        
        # Priority 3: QNN CLI subprocess (slowest NPU path)
        if target_model:
            try:
                return QnnDepthEstimator(target_model)
            except Exception as e:
                print(f"Failed to initialize QNN CLI Estimator: {e}. Falling back to CPU.")
        else:
            print(f"QNN model not found. Falling back to ONNX Runtime CPU.")
            
    # Default: ONNX Runtime CPU
    return OrtDepthEstimator(onnx_path, "cpu")

