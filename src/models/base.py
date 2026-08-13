from abc import ABC, abstractmethod
import numpy as np

class BaseEstimator(ABC):
    """Abstract base class for all depth estimators."""
    
    def __init__(self):
        self.backend = "unknown"
        self.active_backend = "Unknown Backend"

    @abstractmethod
    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run inference on the input tensor.
        
        Args:
            input_tensor: np.ndarray of shape (1, 3, 518, 518) or (1, 518, 518, 3) depending on backend.
            
        Returns:
            np.ndarray of shape (1, 1, 518, 518)
        """
        pass
