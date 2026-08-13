import cv2
import numpy as np

def create_sidebyside(img_left: np.ndarray, img_right: np.ndarray) -> np.ndarray:
    """Create side-by-side visualization of left and right images."""
    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    
    if h1 != h2:
        img_right = cv2.resize(img_right, (w1, h1), interpolation=cv2.INTER_LINEAR)
        
    side_by_side = np.hstack((img_left, img_right))
    
    # Text overlays removed per user request to provide an unobstructed view
    return side_by_side

def create_live_display(img_left: np.ndarray, img_right: np.ndarray, fps: float, backend_info: str) -> np.ndarray:
    """Create side-by-side visualization with FPS and backend overlay."""
    side_by_side = create_sidebyside(img_left, img_right)
    
    # FPS and Backend overlays removed per user request
    
    return side_by_side

def save_sidebyside(rgb: np.ndarray, depth_color: np.ndarray, output_path: str) -> None:
    """Save side-by-side image to file."""
    img = create_sidebyside(rgb, depth_color)
    cv2.imwrite(output_path, img)

def show_sidebyside(rgb: np.ndarray, depth_color: np.ndarray, window_name: str = "Depth Anything V2") -> None:
    """Show side-by-side image in OpenCV window."""
    img = create_sidebyside(rgb, depth_color)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, img)
    cv2.waitKey(1)
