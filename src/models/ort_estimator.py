import os
import numpy as np
from src.models.base import BaseEstimator

class OrtDepthEstimator(BaseEstimator):
    def __init__(self, model_path: str, backend: str = "cpu"):
        super().__init__()
        self.model_path = model_path
        self.backend = backend
        self.active_backend = "CPU (ONNX Runtime)"
        
        import onnxruntime as ort
        
        providers = []
        if self.backend in ["npu", "qnn"]:
            model_dir = os.path.dirname(self.model_path)
            ctx_path = os.path.join(model_dir, "model_qnn", "model.serialized.bin")
            qnn_options = {
                'backend_path': 'libQnnHtp.so',
                'htp_performance_mode': 'high_performance',
                'rpc_control_latency': '0'
            }
            if os.path.exists(ctx_path):
                qnn_options['qnn_context_cache_path'] = ctx_path
            providers = [('QNNExecutionProvider', qnn_options)]
        else:
            providers = ['CPUExecutionProvider']
            
        print(f"Loading ONNX model from {self.model_path} with providers: {providers}")
        try:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.backend in ["npu", "qnn"]:
                # A requested NPU run must fail if any node would be assigned to
                # CPU. Provider presence alone is not proof of full HTP execution.
                sess_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            self.session = ort.InferenceSession(self.model_path, sess_options=sess_options, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            active_providers = self.session.get_providers()
            if 'QNNExecutionProvider' in active_providers:
                self.active_backend = "NPU (ONNX Runtime QNN)"
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        raw_depth = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        return raw_depth
