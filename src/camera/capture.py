"""
Camera capture module for WallSignal.
"""

import cv2
import time
import threading
from typing import Optional, Tuple
import numpy as np
from loguru import logger


class CameraCapture:
    """
    Handles camera capture with timestamp synchronization.
    
    Features:
    - Thread-safe frame capture
    - Timestamp synchronization
    - Auto-reconnection
    - FPS tracking
    """
    
    def __init__(
        self,
        device_id: int = 0,
        resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30,
        flip_horizontal: bool = False,
        backend: Optional[int] = None,
    ):
        """
        Initialize camera capture.
        
        Args:
            device_id: Camera device ID (0 for default)
            resolution: (width, height) tuple
            fps: Target frames per second
            flip_horizontal: Flip frame horizontally
            backend: OpenCV backend (auto-detect if None)
        """
        self.device_id = device_id
        self.resolution = resolution
        self.target_fps = fps
        self.flip_horizontal = flip_horizontal
        self.backend = backend
        
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame_count = 0
        self._start_time: Optional[float] = None
        self._last_frame_time: float = 0
        
        self._initialize()
    
    def _initialize(self) -> bool:
        """Initialize the camera capture."""
        try:
            # Select backend
            if self.backend is None:
                # Try DirectShow on Windows for better performance
                import platform
                if platform.system() == 'Windows':
                    self.backend = cv2.CAP_DSHOW
                else:
                    self.backend = cv2.CAP_ANY
            
            self._cap = cv2.VideoCapture(self.device_id, self.backend)
            
            if not self._cap.isOpened():
                logger.error(f"Failed to open camera {self.device_id}")
                return False
            
            # Set resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # Verify settings
            actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(
                f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS"
            )
            
            self._start_time = time.time()
            return True
            
        except Exception as e:
            logger.error(f"Camera initialization error: {e}")
            return False
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Read a frame from the camera.
        
        Returns:
            Tuple of (success, frame, timestamp)
        """
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None, 0.0
            
            ret, frame = self._cap.read()
            timestamp = time.time()
            
            if not ret:
                logger.warning("Failed to read frame, attempting reconnection...")
                self._reconnect()
                return False, None, timestamp
            
            # Flip if needed
            if self.flip_horizontal:
                frame = cv2.flip(frame, 1)
            
            # Update stats
            self._frame_count += 1
            self._last_frame_time = timestamp
            
            return True, frame, timestamp
    
    def _reconnect(self):
        """Attempt to reconnect to the camera."""
        logger.info("Attempting camera reconnection...")
        
        if self._cap is not None:
            self._cap.release()
        
        time.sleep(0.5)
        self._initialize()
    
    def release(self):
        """Release camera resources."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
                logger.info("Camera released")
    
    @property
    def is_opened(self) -> bool:
        """Check if camera is opened."""
        return self._cap is not None and self._cap.isOpened()
    
    @property
    def fps(self) -> float:
        """Get actual FPS."""
        if self._start_time is None or self._frame_count == 0:
            return 0.0
        elapsed = time.time() - self._start_time
        return self._frame_count / elapsed if elapsed > 0 else 0.0
    
    @property
    def frame_count(self) -> int:
        """Get total frame count."""
        return self._frame_count
    
    def get_frame_sync(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Get frame with precise timing for synchronization.
        
        Returns:
            Tuple of (success, frame, timestamp_ms)
        """
        ret, frame, timestamp = self.read()
        return ret, frame, timestamp * 1000  # Convert to milliseconds
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False
