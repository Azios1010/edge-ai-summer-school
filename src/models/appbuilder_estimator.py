import numpy as np
from src.models.base import BaseEstimator

class AppBuilderDepthEstimator(BaseEstimator):
    """Depth estimator using QAI AppBuilder QNNContext for direct NPU inference."""
    
    def __init__(self, context_bin_path: str):
        super().__init__()
        from qai_appbuilder import QNNContext, QNNConfig, PerfProfile
        
        self.active_backend = "NPU (QAI AppBuilder)"
        self.backend = "npu"
        self._context_path = context_bin_path
        
        QNNConfig.Config(QNNConfig.Runtime.HTP)
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        self._model = QNNContext("depth_anything_v2", context_bin_path)
        
        print(f"Initialized AppBuilder Estimator with: {context_bin_path}")

    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        outputs = self._model.Inference([input_tensor.astype(np.float32)])
        return outputs[0].reshape(1, 1, 518, 518)
