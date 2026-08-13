import os
os.environ["OPENCV_LOG_LEVEL"] = "OFF"
import cv2
import threading
import time
import numpy as np

def find_working_camera(default_source: int = 2) -> int:
    cap = cv2.VideoCapture(default_source)
    if cap.isOpened():
        ret, _ = cap.read()
        cap.release()
        if ret:
            return default_source
            
    for idx in [2, 0, 1, 3, 4, 5]:
        if idx == default_source:
            continue
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"[CameraStream] Auto-detected working camera at index {idx}")
                return idx
    return default_source

class CameraStream:
    def __init__(self, source: str | int = 2, width: int = 1280, height: int = 720):
        if isinstance(source, int):
            self.source = find_working_camera(source)
        else:
            self.source = source
            
        self.width = width
        self.height = height
        
        self.cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            
        self.frame = None
        self.frame_sequence = 0
        self.frame_timestamp = 0.0
        self.running = True
        self.lock = threading.Lock()
        
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if not self.cap.isOpened():
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.source)
                continue
                
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.frame_sequence += 1
                    self.frame_timestamp = time.perf_counter()
            else:
                # If RTSP stream disconnects, try to reconnect
                self.cap.release()
                time.sleep(2)

    def read(self, copy: bool = False) -> np.ndarray | None:
        with self.lock:
            if self.frame is not None:
                return self.frame.copy() if copy else self.frame
            return None

    def read_latest(self, after_sequence: int = -1, copy: bool = False):
        """Return only a frame newer than ``after_sequence``.

        The capture thread stores a single latest frame, so camera frames are
        dropped instead of queued while inference is busy.
        """
        with self.lock:
            if self.frame is None or self.frame_sequence == after_sequence:
                return None, after_sequence, self.frame_timestamp
            frame = self.frame.copy() if copy else self.frame
            return frame, self.frame_sequence, self.frame_timestamp

    def release(self) -> None:
        self.running = False
        self.thread.join(timeout=2.0)
        if self.cap.isOpened():
            self.cap.release()
