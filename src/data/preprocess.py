import cv2
import numpy as np

# Module-level constants for normalization to avoid recreating them every frame
# Pre-calculate scaled mean and std for single-step normalization
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
# To do (img/255 - mean)/std = img / (255*std) - mean/std
_SCALE = 1.0 / (255.0 * _STD)
_OFFSET = _MEAN / _STD

_NPU_SCALE = np.float32(1.0 / 255.0)
_MODEL_SIZE = (518, 518)

def preprocess(image_path: str = None, image_bgr: np.ndarray = None, image_rgb: np.ndarray = None, target_size: tuple[int, int] = None, backend: str = "cpu") -> tuple[np.ndarray, tuple[int, int]]:
    """
    Preprocess image for Depth Anything V2 model.
    """
    is_rgb = False
    if image_path is not None:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
    elif image_bgr is not None:
        img = image_bgr
    elif image_rgb is not None:
        img = image_rgb
        is_rgb = True
    else:
        raise ValueError("Must provide either image_path, image_bgr, or image_rgb")

    if target_size is not None:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)

    h, w = img.shape[:2]
    original_size = (h, w)

    if (w, h) != _MODEL_SIZE:
        img_resized = cv2.resize(img, _MODEL_SIZE, interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img
    
    if is_rgb:
        img_rgb = img_resized
    else:
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    if backend in ["npu", "qnn"]:
        input_tensor = np.multiply(img_rgb, _NPU_SCALE, dtype=np.float32)
        input_tensor = np.expand_dims(input_tensor, axis=0)
    else:
        img_norm = img_rgb.astype(np.float32) * _SCALE - _OFFSET
        input_tensor = np.transpose(img_norm, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
    
    return input_tensor, original_size

