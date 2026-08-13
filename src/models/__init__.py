import os
import warnings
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

def create_estimator(onnx_path: str, backend: str = "cpu", profile: bool = False):
    if backend in ["npu", "qnn"]:
        errors = []
        target_model = _find_qnn_model(onnx_path)

        # Priority 1: persistent native QNN process. It owns one HTP context for
        # the estimator lifetime and performs no per-frame filesystem I/O.
        if target_model and target_model.endswith(".bin"):
            try:
                from src.models.qnn_persistent_estimator import PersistentQnnDepthEstimator

                return PersistentQnnDepthEstimator(target_model, profile=profile)
            except Exception as e:
                message = f"Persistent QNN runner unavailable: {e}"
                errors.append(message)
                warnings.warn(message + ". Trying verified NPU alternatives.", RuntimeWarning)
        elif target_model:
            warnings.warn(
                "Persistent QNN runner requires a serialized context binary; "
                f"found {target_model}. Trying NPU alternatives.",
                RuntimeWarning,
            )
        else:
            errors.append("No QNN context binary or DLC was found")

        # Priority 2: ORT with QNN Execution Provider.
        try:
            ort_est = OrtDepthEstimator(onnx_path, backend)
            if ort_est.active_backend == "NPU (ONNX Runtime QNN)":
                return ort_est
            else:
                message = "ORT session did not activate QNNExecutionProvider"
                errors.append(message)
                print(message + ". Trying alternatives...")
        except Exception as e:
            message = f"Failed to initialize OrtDepthEstimator for NPU: {e}"
            errors.append(message)
            print(message)
        
        # Priority 2: QAI AppBuilder (direct NPU, no subprocess)
        if target_model:
            try:
                from src.models.appbuilder_estimator import AppBuilderDepthEstimator
                return AppBuilderDepthEstimator(target_model)
            except ImportError:
                message = "qai_appbuilder not installed"
                errors.append(message)
                print(message + ". Trying legacy QNN CLI...")
            except Exception as e:
                message = f"Failed to initialize AppBuilder Estimator: {e}"
                errors.append(message)
                print(message + ". Trying legacy QNN CLI...")
        
        # Priority 3: QNN CLI subprocess (slowest NPU path)
        if target_model:
            try:
                warnings.warn(
                    "Using legacy qnn-net-run fallback. This starts a process and performs "
                    "filesystem I/O for every inference; results are NPU but not persistent-runner benchmarks.",
                    RuntimeWarning,
                )
                return QnnDepthEstimator(target_model)
            except Exception as e:
                errors.append(f"Failed to initialize legacy QNN CLI: {e}")

        # An explicit NPU request must never become an unlabelled CPU run.
        raise RuntimeError("NPU initialization failed; CPU fallback is disabled. " + " | ".join(errors))
            
    # Default: ONNX Runtime CPU
    return OrtDepthEstimator(onnx_path, "cpu")

