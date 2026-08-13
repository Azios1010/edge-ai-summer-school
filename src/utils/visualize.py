import cv2
import numpy as np

def create_sidebyside(img_left: np.ndarray, img_right: np.ndarray) -> np.ndarray:
    """Create side-by-side visualization of left and right images."""
    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    
    if h1 != h2:
        img_right = cv2.resize(img_right, (w1, h1), interpolation=cv2.INTER_LINEAR)
        
    side_by_side = np.hstack((img_left, img_right))
    
    cv2.rectangle(side_by_side, (5, 5), (80, 40), (0, 0, 0), -1)
    cv2.putText(side_by_side, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    cv2.rectangle(side_by_side, (w1 + 5, 5), (w1 + 105, 40), (0, 0, 0), -1)
    cv2.putText(side_by_side, "Depth", (w1 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return side_by_side

def create_live_display(img_left: np.ndarray, img_right: np.ndarray, fps: float, backend_info: str) -> np.ndarray:
    """Create side-by-side visualization with FPS and backend overlay."""
    side_by_side = create_sidebyside(img_left, img_right)
    
    cv2.rectangle(side_by_side, (5, 50), (450, 115), (0, 0, 0), -1)
    cv2.putText(side_by_side, f"FPS: {fps:.1f}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(side_by_side, f"Backend: {backend_info}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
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
