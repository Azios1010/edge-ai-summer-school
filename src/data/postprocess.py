import cv2
import numpy as np
from src.core import config

def postprocess(raw_depth: np.ndarray, original_size: tuple[int, int],
                colormap: int = config.COLORMAP) -> tuple[np.ndarray, np.ndarray]:
    """
    Postprocess raw depth output to visualizable formats.
    """
    depth = np.squeeze(raw_depth)
    
    h, w = original_size
    if depth.shape[0] != h or depth.shape[1] != w:
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    
    depth_gray = cv2.normalize(depth, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_color = cv2.applyColorMap(depth_gray, colormap)
    
    return depth_gray, depth_color
