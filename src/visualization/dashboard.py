"""
Real-time Visualization Dashboard.

Provides a unified visualization interface for camera pose,
WiFi heatmaps, and fused outputs.
"""

import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict, Any
from collections import deque
from loguru import logger


# Color palettes
COLORS = {
    'skeleton': (0, 255, 0),      # Green
    'keypoint': (255, 0, 0),      # Blue (BGR)
    'wifi_skeleton': (0, 165, 255),  # Orange
    'bbox': (0, 255, 255),        # Yellow
    'text': (255, 255, 255),      # White
    'background': (30, 30, 30),   # Dark gray
    'panel': (45, 45, 45),        # Panel gray
    'accent': (255, 128, 0),      # Accent orange
    'success': (0, 200, 0),       # Success green
    'warning': (0, 200, 255),     # Warning orange
    'error': (0, 0, 255),         # Error red
}

# COCO skeleton connections
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),     # Nose to eyes
    (1, 3), (2, 4),     # Eyes to ears
    (5, 6),             # Shoulders
    (5, 7), (7, 9),     # Left arm
    (6, 8), (8, 10),    # Right arm
    (5, 11), (6, 12),   # Shoulders to hips
    (11, 12),           # Hips
    (11, 13), (13, 15), # Left leg
    (12, 14), (14, 16), # Right leg
]


class Dashboard:
    """
    Real-time visualization dashboard.
    
    Displays:
    - Camera view with pose overlay
    - WiFi sensing heatmap
    - Metrics and statistics
    - Mode indicators
    """
    
    def __init__(
        self,
        config=None,
        window_size: Tuple[int, int] = (1600, 900),
        window_name: str = "WallSignal",
    ):
        """
        Initialize dashboard.
        
        Args:
            config: Visualization configuration
            window_size: Window dimensions (width, height)
            window_name: Window title
        """
        self.config = config
        self.window_size = window_size
        self.window_name = window_name
        
        # Layout dimensions
        self.camera_area = (0, 0, int(window_size[0] * 0.65), int(window_size[1] * 0.75))
        self.heatmap_area = (int(window_size[0] * 0.65), 0, int(window_size[0] * 0.35), int(window_size[1] * 0.5))
        self.metrics_area = (int(window_size[0] * 0.65), int(window_size[1] * 0.5), int(window_size[0] * 0.35), int(window_size[1] * 0.5))
        self.footer_area = (0, int(window_size[1] * 0.75), int(window_size[0] * 0.65), int(window_size[1] * 0.25))
        
        # FPS tracking
        self._fps_history = deque(maxlen=30)
        self._last_frame_time = time.time()
        
        # State
        self._running = False
        self._last_sensor_data = None
        self._frame_buffer = None
        
        # Initialize window
        self._init_window()
    
    def _init_window(self):
        """Initialize OpenCV window."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, *self.window_size)
        
        # Create blank frame
        self._frame_buffer = np.zeros(
            (self.window_size[1], self.window_size[0], 3),
            dtype=np.uint8
        )
        self._frame_buffer[:] = COLORS['background']
        
        logger.info(f"Dashboard initialized: {self.window_size[0]}x{self.window_size[1]}")
    
    def update(self, sensor_data):
        """
        Update dashboard with new sensor data.
        
        Args:
            sensor_data: SensorData object from main system
        """
        self._last_sensor_data = sensor_data
        
        # Calculate FPS
        now = time.time()
        fps = 1.0 / (now - self._last_frame_time + 1e-6)
        self._fps_history.append(fps)
        self._last_frame_time = now
        
        # Render frame
        self._render()
    
    def _render(self):
        """Render the complete dashboard frame."""
        # Create fresh frame
        frame = np.zeros(
            (self.window_size[1], self.window_size[0], 3),
            dtype=np.uint8
        )
        frame[:] = COLORS['background']
        
        data = self._last_sensor_data
        
        if data is not None:
            # Render camera view
            self._render_camera_view(frame, data)
            
            # Render WiFi heatmap
            self._render_heatmap(frame, data)
            
            # Render metrics panel
            self._render_metrics(frame, data)
            
            # Render activity panel
            self._render_activity_panel(frame, data)
        
        # Render header
        self._render_header(frame)
        
        self._frame_buffer = frame
    
    def _render_camera_view(self, frame: np.ndarray, data):
        """Render camera view with pose overlay."""
        x, y, w, h = self.camera_area
        
        if data.frame is not None:
            # Resize camera frame to fit area
            camera_frame = cv2.resize(data.frame, (w, h))
            
            # Draw pose skeleton on camera frame
            if data.pose_keypoints is not None:
                camera_frame = self._draw_skeletons(
                    camera_frame, data.pose_keypoints,
                    scale_x=w / 1280, scale_y=h / 720,
                    color=COLORS['skeleton'],
                )
            
            # Draw WiFi-estimated skeleton if no camera pose
            elif data.fused_skeleton is not None:
                camera_frame = self._draw_skeletons(
                    camera_frame, data.fused_skeleton,
                    scale_x=w / 1280, scale_y=h / 720,
                    color=COLORS['wifi_skeleton'],
                )
            
            frame[y:y+h, x:x+w] = camera_frame
        else:
            # No camera frame - show placeholder
            cv2.rectangle(frame, (x, y), (x+w, y+h), COLORS['panel'], -1)
            cv2.putText(
                frame, "No Camera Feed",
                (x + w//2 - 100, y + h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS['text'], 2
            )
        
        # Draw border
        cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), COLORS['accent'], 2)
        
        # Label
        cv2.putText(
            frame, "CAMERA VIEW",
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['accent'], 2
        )
    
    def _render_heatmap(self, frame: np.ndarray, data):
        """Render WiFi position heatmap."""
        x, y, w, h = self.heatmap_area
        
        # Draw panel background
        cv2.rectangle(frame, (x, y), (x+w, y+h), COLORS['panel'], -1)
        
        # Get position heatmap
        heatmap = None
        if data.fused_position is not None:
            heatmap = data.fused_position
        elif data.wifi_position is not None:
            heatmap = data.wifi_position
        
        if heatmap is not None:
            # Resize and colorize heatmap
            heatmap_vis = self._colorize_heatmap(heatmap, (w - 20, h - 50))
            
            # Place on frame
            hx, hy = x + 10, y + 40
            frame[hy:hy+heatmap_vis.shape[0], hx:hx+heatmap_vis.shape[1]] = heatmap_vis
            
            # Draw peak position marker
            peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
            marker_x = hx + int(peak[1] / heatmap.shape[1] * (w - 20))
            marker_y = hy + int(peak[0] / heatmap.shape[0] * (h - 50))
            cv2.circle(frame, (marker_x, marker_y), 8, COLORS['success'], 2)
            cv2.circle(frame, (marker_x, marker_y), 3, COLORS['success'], -1)
        else:
            cv2.putText(
                frame, "No Position Data",
                (x + w//2 - 80, y + h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 1
            )
        
        # Border and label
        cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), COLORS['accent'], 2)
        cv2.putText(
            frame, "WIFI HEATMAP",
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['accent'], 2
        )
    
    def _render_metrics(self, frame: np.ndarray, data):
        """Render metrics panel."""
        x, y, w, h = self.metrics_area
        
        # Draw panel background
        cv2.rectangle(frame, (x, y), (x+w, y+h), COLORS['panel'], -1)
        
        # Metrics to display
        metrics = []
        
        # FPS
        avg_fps = np.mean(list(self._fps_history)) if self._fps_history else 0
        metrics.append(("FPS", f"{avg_fps:.1f}"))
        
        # Presence
        presence = data.fused_presence if data.fused_presence is not None else data.wifi_presence
        if presence is not None:
            presence_pct = presence * 100
            metrics.append(("Presence", f"{presence_pct:.0f}%"))
        
        # Activity
        activity = data.fused_activity or data.camera_activity or data.wifi_activity
        if activity:
            metrics.append(("Activity", activity.capitalize()))
        
        # Modality status
        camera_status = "ON" if data.frame is not None else "OFF"
        wifi_status = "ON" if data.wifi_presence is not None else "OFF"
        metrics.append(("Camera", camera_status))
        metrics.append(("WiFi", wifi_status))
        
        # Draw metrics
        line_height = 30
        start_y = y + 45
        
        for i, (label, value) in enumerate(metrics):
            text_y = start_y + i * line_height
            
            # Label
            cv2.putText(
                frame, f"{label}:",
                (x + 15, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text'], 1
            )
            
            # Value
            value_color = COLORS['success'] if value not in ['OFF', '0%'] else COLORS['warning']
            cv2.putText(
                frame, value,
                (x + 120, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, value_color, 1
            )
        
        # Border and label
        cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), COLORS['accent'], 2)
        cv2.putText(
            frame, "METRICS",
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['accent'], 2
        )
    
    def _render_activity_panel(self, frame: np.ndarray, data):
        """Render activity visualization panel."""
        x, y, w, h = self.footer_area
        
        # Draw panel background
        cv2.rectangle(frame, (x, y), (x+w, y+h), COLORS['panel'], -1)
        
        # Activity icons/indicators
        activities = ['standing', 'sitting', 'walking', 'idle']
        current_activity = (data.fused_activity or data.camera_activity or 
                           data.wifi_activity or 'idle').lower()
        
        icon_width = w // len(activities)
        icon_height = h - 40
        
        for i, activity in enumerate(activities):
            ix = x + i * icon_width + 10
            iy = y + 35
            iw = icon_width - 20
            ih = icon_height
            
            # Highlight current activity
            is_active = activity == current_activity
            color = COLORS['success'] if is_active else COLORS['panel']
            border_color = COLORS['accent'] if is_active else (80, 80, 80)
            
            # Draw activity box
            cv2.rectangle(frame, (ix, iy), (ix+iw, iy+ih), color, -1)
            cv2.rectangle(frame, (ix, iy), (ix+iw, iy+ih), border_color, 2)
            
            # Activity icon (simplified stick figure)
            self._draw_activity_icon(frame, (ix + iw//2, iy + ih//2), activity, is_active)
            
            # Label
            label_x = ix + iw//2 - len(activity) * 4
            cv2.putText(
                frame, activity.upper(),
                (label_x, iy + ih + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                COLORS['text'] if is_active else (100, 100, 100), 1
            )
        
        # Border and label
        cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), COLORS['accent'], 2)
        cv2.putText(
            frame, "ACTIVITY DETECTION",
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['accent'], 2
        )
    
    def _render_header(self, frame: np.ndarray):
        """Render header/title bar."""
        # Title
        title = "WallSignal - WiFi-Assisted Human Sensing"
        cv2.putText(
            frame, title,
            (self.window_size[0] // 2 - 200, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['accent'], 2
        )
    
    def _draw_skeletons(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        point_radius: int = 4,
    ) -> np.ndarray:
        """Draw pose skeletons on frame."""
        for person_kp in keypoints:
            # Draw skeleton lines
            for start_idx, end_idx in SKELETON_CONNECTIONS:
                if start_idx >= len(person_kp) or end_idx >= len(person_kp):
                    continue
                
                start_kp = person_kp[start_idx]
                end_kp = person_kp[end_idx]
                
                # Check confidence
                if start_kp[2] < 0.3 or end_kp[2] < 0.3:
                    continue
                
                start_pt = (int(start_kp[0] * scale_x), int(start_kp[1] * scale_y))
                end_pt = (int(end_kp[0] * scale_x), int(end_kp[1] * scale_y))
                
                cv2.line(frame, start_pt, end_pt, color, thickness)
            
            # Draw keypoints
            for kp in person_kp:
                if kp[2] < 0.3:
                    continue
                
                pt = (int(kp[0] * scale_x), int(kp[1] * scale_y))
                cv2.circle(frame, pt, point_radius, COLORS['keypoint'], -1)
        
        return frame
    
    def _colorize_heatmap(
        self,
        heatmap: np.ndarray,
        size: Tuple[int, int],
    ) -> np.ndarray:
        """Convert heatmap to colored visualization."""
        # Normalize
        heatmap = np.clip(heatmap, 0, 1)
        
        # Resize
        heatmap_resized = cv2.resize(heatmap, size, interpolation=cv2.INTER_CUBIC)
        
        # Apply colormap
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        return colored
    
    def _draw_activity_icon(
        self,
        frame: np.ndarray,
        center: Tuple[int, int],
        activity: str,
        is_active: bool,
    ):
        """Draw simplified stick figure for activity."""
        cx, cy = center
        color = COLORS['text'] if is_active else (80, 80, 80)
        
        # Scale factor
        s = 15
        
        if activity == 'standing':
            # Head
            cv2.circle(frame, (cx, cy - s*2), s//2, color, -1)
            # Body
            cv2.line(frame, (cx, cy - s*2 + s//2), (cx, cy + s), color, 2)
            # Arms
            cv2.line(frame, (cx - s, cy - s), (cx + s, cy - s), color, 2)
            # Legs
            cv2.line(frame, (cx, cy + s), (cx - s//2, cy + s*2), color, 2)
            cv2.line(frame, (cx, cy + s), (cx + s//2, cy + s*2), color, 2)
            
        elif activity == 'sitting':
            # Head
            cv2.circle(frame, (cx, cy - s), s//2, color, -1)
            # Body
            cv2.line(frame, (cx, cy - s + s//2), (cx, cy + s//2), color, 2)
            # Arms
            cv2.line(frame, (cx - s, cy), (cx + s, cy), color, 2)
            # Legs (bent)
            cv2.line(frame, (cx, cy + s//2), (cx - s, cy + s), color, 2)
            cv2.line(frame, (cx - s, cy + s), (cx - s, cy + s*2), color, 2)
            cv2.line(frame, (cx, cy + s//2), (cx + s, cy + s), color, 2)
            cv2.line(frame, (cx + s, cy + s), (cx + s, cy + s*2), color, 2)
            
        elif activity == 'walking':
            # Head
            cv2.circle(frame, (cx, cy - s*2), s//2, color, -1)
            # Body
            cv2.line(frame, (cx, cy - s*2 + s//2), (cx, cy + s//2), color, 2)
            # Arms (one forward, one back)
            cv2.line(frame, (cx, cy - s), (cx - s, cy), color, 2)
            cv2.line(frame, (cx, cy - s), (cx + s, cy - s*2 + s), color, 2)
            # Legs (apart)
            cv2.line(frame, (cx, cy + s//2), (cx - s, cy + s*2), color, 2)
            cv2.line(frame, (cx, cy + s//2), (cx + s, cy + s*2), color, 2)
            
        else:  # idle
            # Head
            cv2.circle(frame, (cx, cy - s*2), s//2, color, -1)
            # Body
            cv2.line(frame, (cx, cy - s*2 + s//2), (cx, cy + s), color, 2)
            # Arms (down)
            cv2.line(frame, (cx, cy - s), (cx - s//2, cy + s//2), color, 2)
            cv2.line(frame, (cx, cy - s), (cx + s//2, cy + s//2), color, 2)
            # Legs
            cv2.line(frame, (cx, cy + s), (cx, cy + s*2), color, 2)
    
    def run(self):
        """Run the dashboard event loop."""
        self._running = True
        logger.info("Dashboard running. Press 'q' to quit.")
        
        while self._running:
            # Show frame
            cv2.imshow(self.window_name, self._frame_buffer)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # q or ESC
                self._running = False
                break
            elif key == ord('f'):  # Toggle fullscreen
                self._toggle_fullscreen()
            elif key == ord('s'):  # Screenshot
                self._save_screenshot()
        
        self.close()
    
    def _toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        current = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN)
        if current == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        else:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    def _save_screenshot(self):
        """Save current frame as screenshot."""
        import os
        from datetime import datetime
        
        os.makedirs("screenshots", exist_ok=True)
        filename = f"screenshots/wallsignal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(filename, self._frame_buffer)
        logger.info(f"Screenshot saved: {filename}")
    
    def close(self):
        """Close the dashboard."""
        self._running = False
        cv2.destroyWindow(self.window_name)
        logger.info("Dashboard closed")
