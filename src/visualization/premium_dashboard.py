"""
Premium Visualization Dashboard for WallSignal.

Modern, professional UI with:
- Glassmorphism effects
- Gradient backgrounds
- Real-time graphs
- Animated elements
- Professional color scheme
"""

import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict, Any, List
from collections import deque
from dataclasses import dataclass
from loguru import logger


# Premium Color Palette
class Colors:
    """Modern color palette for premium UI."""
    
    # Primary gradients
    PRIMARY_START = (102, 126, 234)      # Purple-blue
    PRIMARY_END = (118, 75, 162)         # Deep purple
    
    # Accent colors
    ACCENT_CYAN = (224, 195, 30)         # Bright cyan (BGR)
    ACCENT_PINK = (180, 105, 255)        # Pink
    ACCENT_GREEN = (127, 255, 0)         # Lime green
    ACCENT_ORANGE = (0, 165, 255)        # Orange
    ACCENT_GOLD = (0, 215, 255)          # Gold
    
    # Semantic colors
    SUCCESS = (100, 200, 100)            # Green
    WARNING = (50, 200, 255)             # Yellow-orange
    ERROR = (80, 80, 255)                # Red
    INFO = (255, 180, 100)               # Blue
    
    # UI elements
    BACKGROUND = (20, 20, 25)            # Near black
    CARD = (35, 35, 45)                  # Dark gray
    CARD_BORDER = (60, 60, 80)           # Light border
    TEXT_PRIMARY = (255, 255, 255)       # White
    TEXT_SECONDARY = (180, 180, 200)     # Light gray
    TEXT_MUTED = (100, 100, 120)         # Muted
    
    # Skeleton colors
    SKELETON_BODY = (0, 255, 170)        # Cyan-green
    SKELETON_HAND_L = (255, 200, 0)      # Orange
    SKELETON_HAND_R = (0, 200, 255)      # Yellow
    SKELETON_FACE = (200, 150, 255)      # Light purple
    
    # Gradients
    GRADIENT_PURPLE = [(102, 126, 234), (118, 75, 162)]
    GRADIENT_CYAN = [(224, 255, 100), (50, 200, 255)]
    GRADIENT_FIRE = [(0, 100, 255), (0, 200, 255), (0, 255, 255)]


@dataclass
class UIMetrics:
    """Container for UI metrics display."""
    fps: float = 0.0
    landmarks: int = 0
    presence: float = 0.0
    activity: str = "idle"
    gesture_left: str = ""
    gesture_right: str = ""
    camera_on: bool = False
    wifi_on: bool = False
    face_detected: bool = False
    hands_detected: int = 0


class PremiumDashboard:
    """
    Premium visualization dashboard with modern UI design.
    
    Features:
    - Glassmorphism card effects
    - Gradient backgrounds
    - Real-time FPS graph
    - Activity indicators
    - Professional typography
    """
    
    def __init__(
        self,
        window_size: Tuple[int, int] = (1920, 1080),
        window_name: str = "WallSignal Pro",
    ):
        """Initialize premium dashboard."""
        self.window_size = window_size
        self.window_name = window_name
        self.width, self.height = window_size
        
        # Layout regions
        self._calculate_layout()
        
        # FPS tracking
        self._fps_history = deque(maxlen=60)
        self._landmark_history = deque(maxlen=60)
        self._last_frame_time = time.time()
        
        # UI state
        self._metrics = UIMetrics()
        self._running = False
        self._frame_buffer = None
        self._last_sensor_data = None
        
        # Animation state
        self._animation_frame = 0
        self._pulse_phase = 0.0
        
        # Cache for gradients
        self._gradient_cache = {}
        
        self._init_window()
    
    def _calculate_layout(self):
        """Calculate responsive layout regions."""
        w, h = self.width, self.height
        
        # Main camera view (left 70%)
        cam_w = int(w * 0.68)
        cam_h = int(h * 0.78)
        self.camera_region = (20, 80, cam_w, cam_h)
        
        # Right panel (30%)
        panel_x = cam_w + 40
        panel_w = w - panel_x - 20
        
        # Info cards in right panel
        card_h = 120
        gap = 15
        y = 80
        
        self.metrics_region = (panel_x, y, panel_w, card_h)
        y += card_h + gap
        
        self.landmarks_region = (panel_x, y, panel_w, card_h)
        y += card_h + gap
        
        self.activity_region = (panel_x, y, panel_w, card_h + 30)
        y += card_h + 30 + gap
        
        self.gesture_region = (panel_x, y, panel_w, card_h)
        y += card_h + gap
        
        self.graph_region = (panel_x, y, panel_w, h - y - 20)
        
        # Bottom status bar
        self.status_region = (20, h - 50, w - 40, 40)
        
        # Top header
        self.header_region = (0, 0, w, 70)
    
    def _init_window(self):
        """Initialize OpenCV window."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, *self.window_size)
        
        # Create base frame
        self._frame_buffer = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        logger.info(f"Premium Dashboard initialized: {self.width}x{self.height}")
    
    def _create_gradient(
        self,
        width: int,
        height: int,
        color1: Tuple[int, int, int],
        color2: Tuple[int, int, int],
        horizontal: bool = True,
    ) -> np.ndarray:
        """Create a gradient background."""
        cache_key = (width, height, color1, color2, horizontal)
        if cache_key in self._gradient_cache:
            return self._gradient_cache[cache_key].copy()
        
        if horizontal:
            gradient = np.zeros((height, width, 3), dtype=np.uint8)
            for x in range(width):
                ratio = x / width
                color = tuple(int(c1 + (c2 - c1) * ratio) for c1, c2 in zip(color1, color2))
                gradient[:, x] = color
        else:
            gradient = np.zeros((height, width, 3), dtype=np.uint8)
            for y in range(height):
                ratio = y / height
                color = tuple(int(c1 + (c2 - c1) * ratio) for c1, c2 in zip(color1, color2))
                gradient[y, :] = color
        
        self._gradient_cache[cache_key] = gradient
        return gradient.copy()
    
    def _draw_glass_card(
        self,
        frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        alpha: float = 0.6,
        border_radius: int = 15,
        glow: bool = False,
        glow_color: Tuple[int, int, int] = Colors.ACCENT_CYAN,
    ):
        """Draw a glassmorphism card effect."""
        # Create overlay
        overlay = frame.copy()
        
        # Draw rounded rectangle (simplified as regular rect for performance)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), Colors.CARD, -1)
        
        # Blend
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + w, y + h), Colors.CARD_BORDER, 1)
        
        # Glow effect
        if glow:
            # Top edge glow
            for i in range(3):
                alpha_line = 0.3 - i * 0.1
                cv2.line(frame, (x + 5, y + i), (x + w - 5, y + i),
                        glow_color, 1, cv2.LINE_AA)
    
    def _draw_text(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        font_scale: float = 0.6,
        color: Tuple[int, int, int] = Colors.TEXT_PRIMARY,
        thickness: int = 1,
        shadow: bool = True,
    ):
        """Draw text with optional shadow."""
        x, y = position
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        if shadow:
            cv2.putText(frame, text, (x + 1, y + 1), font, font_scale,
                       (0, 0, 0), thickness + 1, cv2.LINE_AA)
        
        cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    
    def _draw_header(self, frame: np.ndarray):
        """Draw premium header."""
        x, y, w, h = self.header_region
        
        # Gradient header background
        gradient = self._create_gradient(w, h, (30, 30, 40), (20, 20, 30), horizontal=False)
        frame[y:y+h, x:x+w] = gradient
        
        # Logo/Title
        title = "WALLSIGNAL PRO"
        self._draw_text(frame, title, (30, 50), 1.2, Colors.ACCENT_CYAN, 2)
        
        # Subtitle
        subtitle = "Advanced Human Pose & Motion Analysis"
        self._draw_text(frame, subtitle, (320, 48), 0.5, Colors.TEXT_SECONDARY, 1)
        
        # Time
        current_time = time.strftime("%H:%M:%S")
        self._draw_text(frame, current_time, (self.width - 120, 48), 0.7, Colors.TEXT_PRIMARY, 1)
        
        # Separator line
        cv2.line(frame, (0, h - 1), (w, h - 1), Colors.CARD_BORDER, 1)
    
    def _draw_camera_view(self, frame: np.ndarray, camera_frame: Optional[np.ndarray]):
        """Draw camera view with skeleton overlay."""
        x, y, w, h = self.camera_region
        
        # Draw card background
        self._draw_glass_card(frame, x, y, w, h, alpha=0.4, glow=True)
        
        # Title
        self._draw_text(frame, "LIVE DETECTION", (x + 15, y - 10), 0.5, Colors.ACCENT_CYAN, 1)
        
        if camera_frame is not None:
            # Resize camera frame to fit
            inner_margin = 10
            cam_w = w - inner_margin * 2
            cam_h = h - inner_margin * 2
            
            resized = cv2.resize(camera_frame, (cam_w, cam_h))
            frame[y + inner_margin:y + inner_margin + cam_h,
                  x + inner_margin:x + inner_margin + cam_w] = resized
        else:
            # No camera placeholder
            center = (x + w // 2, y + h // 2)
            cv2.circle(frame, center, 50, Colors.TEXT_MUTED, 2)
            self._draw_text(frame, "No Camera", (center[0] - 45, center[1] + 5),
                           0.6, Colors.TEXT_MUTED, 1)
    
    def _draw_metrics_card(self, frame: np.ndarray):
        """Draw metrics card."""
        x, y, w, h = self.metrics_region
        
        self._draw_glass_card(frame, x, y, w, h, glow=True, glow_color=Colors.SUCCESS)
        
        # Title
        self._draw_text(frame, "PERFORMANCE", (x + 15, y + 25), 0.5, Colors.ACCENT_GREEN, 1)
        
        # FPS
        fps_color = Colors.SUCCESS if self._metrics.fps > 20 else Colors.WARNING
        self._draw_text(frame, f"FPS", (x + 15, y + 55), 0.5, Colors.TEXT_SECONDARY, 1)
        self._draw_text(frame, f"{self._metrics.fps:.0f}", (x + 15, y + 90), 1.2, fps_color, 2)
        
        # Landmarks
        self._draw_text(frame, "LANDMARKS", (x + 100, y + 55), 0.5, Colors.TEXT_SECONDARY, 1)
        self._draw_text(frame, f"{self._metrics.landmarks}", (x + 100, y + 90), 1.2, Colors.ACCENT_CYAN, 2)
        
        # Status indicator
        status_color = Colors.SUCCESS if self._metrics.camera_on else Colors.ERROR
        cv2.circle(frame, (x + w - 25, y + 25), 8, status_color, -1)
    
    def _draw_landmarks_card(self, frame: np.ndarray):
        """Draw landmarks detection status card."""
        x, y, w, h = self.landmarks_region
        
        self._draw_glass_card(frame, x, y, w, h)
        
        self._draw_text(frame, "DETECTION STATUS", (x + 15, y + 25), 0.5, Colors.ACCENT_PINK, 1)
        
        # Detection indicators
        indicators = [
            ("BODY", self._metrics.landmarks > 0, x + 15),
            ("FACE", self._metrics.face_detected, x + 90),
            ("HANDS", self._metrics.hands_detected > 0, x + 165),
        ]
        
        for label, active, ix in indicators:
            color = Colors.SUCCESS if active else Colors.TEXT_MUTED
            
            # Circle indicator
            cv2.circle(frame, (ix + 25, y + 60), 15, color, -1 if active else 2)
            
            # Animated pulse for active
            if active:
                pulse = int(10 * (0.5 + 0.5 * np.sin(self._pulse_phase)))
                cv2.circle(frame, (ix + 25, y + 60), 15 + pulse, color, 1)
            
            # Label
            self._draw_text(frame, label, (ix + 5, y + 100), 0.4, color, 1)
    
    def _draw_activity_card(self, frame: np.ndarray):
        """Draw activity recognition card."""
        x, y, w, h = self.activity_region
        
        self._draw_glass_card(frame, x, y, w, h)
        
        self._draw_text(frame, "ACTIVITY", (x + 15, y + 25), 0.5, Colors.ACCENT_ORANGE, 1)
        
        # Activity buttons
        activities = ["STAND", "SIT", "WALK", "IDLE"]
        btn_w = (w - 30) // 4 - 5
        
        for i, act in enumerate(activities):
            bx = x + 15 + i * (btn_w + 5)
            by = y + 45
            bh = 40
            
            is_active = self._metrics.activity.upper().startswith(act[:4])
            bg_color = Colors.ACCENT_ORANGE if is_active else Colors.CARD
            text_color = Colors.BACKGROUND if is_active else Colors.TEXT_MUTED
            
            cv2.rectangle(frame, (bx, by), (bx + btn_w, by + bh), bg_color, -1)
            cv2.rectangle(frame, (bx, by), (bx + btn_w, by + bh), Colors.CARD_BORDER, 1)
            
            # Centered text
            text_size = cv2.getTextSize(act, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            tx = bx + (btn_w - text_size[0]) // 2
            ty = by + (bh + text_size[1]) // 2
            self._draw_text(frame, act, (tx, ty), 0.4, text_color, 1, shadow=False)
        
        # Current activity icon
        activity_icon = self._get_activity_icon(self._metrics.activity)
        self._draw_text(frame, activity_icon, (x + w // 2 - 20, y + 120), 1.5, Colors.TEXT_PRIMARY, 2)
    
    def _draw_gesture_card(self, frame: np.ndarray):
        """Draw gesture recognition card."""
        x, y, w, h = self.gesture_region
        
        self._draw_glass_card(frame, x, y, w, h)
        
        self._draw_text(frame, "GESTURES", (x + 15, y + 25), 0.5, Colors.ACCENT_GOLD, 1)
        
        # Left hand
        left_gesture = self._metrics.gesture_left or "---"
        self._draw_text(frame, "LEFT", (x + 30, y + 55), 0.4, Colors.TEXT_SECONDARY, 1)
        self._draw_text(frame, left_gesture.upper(), (x + 20, y + 85), 0.6, Colors.SKELETON_HAND_L, 1)
        
        # Right hand
        right_gesture = self._metrics.gesture_right or "---"
        self._draw_text(frame, "RIGHT", (x + w // 2 + 20, y + 55), 0.4, Colors.TEXT_SECONDARY, 1)
        self._draw_text(frame, right_gesture.upper(), (x + w // 2 + 10, y + 85), 0.6, Colors.SKELETON_HAND_R, 1)
    
    def _draw_fps_graph(self, frame: np.ndarray):
        """Draw real-time FPS graph."""
        x, y, w, h = self.graph_region
        
        self._draw_glass_card(frame, x, y, w, h, alpha=0.5)
        
        self._draw_text(frame, "PERFORMANCE GRAPH", (x + 15, y + 20), 0.4, Colors.TEXT_SECONDARY, 1)
        
        if len(self._fps_history) < 2:
            return
        
        # Graph area
        gx = x + 20
        gy = y + 40
        gw = w - 40
        gh = h - 60
        
        # Draw grid
        for i in range(5):
            line_y = gy + int(gh * i / 4)
            cv2.line(frame, (gx, line_y), (gx + gw, line_y), Colors.CARD_BORDER, 1)
        
        # Draw FPS line
        fps_list = list(self._fps_history)
        max_fps = max(max(fps_list), 30)
        
        points = []
        for i, fps in enumerate(fps_list):
            px = gx + int(gw * i / (len(fps_list) - 1)) if len(fps_list) > 1 else gx
            py = gy + gh - int(gh * min(fps / max_fps, 1.0))
            points.append([px, py])
        
        if len(points) > 1:
            points = np.array(points, dtype=np.int32)
            cv2.polylines(frame, [points], False, Colors.ACCENT_CYAN, 2, cv2.LINE_AA)
            
            # Fill under curve
            fill_points = np.vstack([points, [[gx + gw, gy + gh], [gx, gy + gh]]])
            overlay = frame.copy()
            cv2.fillPoly(overlay, [fill_points], Colors.ACCENT_CYAN)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    
    def _draw_status_bar(self, frame: np.ndarray):
        """Draw bottom status bar."""
        x, y, w, h = self.status_region
        
        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + h), Colors.CARD, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), Colors.CARD_BORDER, 1)
        
        # Status items
        items = [
            (f"Camera: {'ON' if self._metrics.camera_on else 'OFF'}",
             Colors.SUCCESS if self._metrics.camera_on else Colors.ERROR),
            (f"WiFi: {'ON' if self._metrics.wifi_on else 'OFF'}",
             Colors.SUCCESS if self._metrics.wifi_on else Colors.TEXT_MUTED),
            (f"Presence: {self._metrics.presence*100:.0f}%",
             Colors.SUCCESS if self._metrics.presence > 0.5 else Colors.TEXT_MUTED),
        ]
        
        item_x = x + 20
        for text, color in items:
            cv2.circle(frame, (item_x, y + h // 2), 5, color, -1)
            self._draw_text(frame, text, (item_x + 15, y + h // 2 + 5), 0.45, color, 1)
            item_x += 180
        
        # Help text
        help_text = "Press 'Q' to quit | 'S' for screenshot | 'F' for fullscreen"
        self._draw_text(frame, help_text, (x + w - 400, y + h // 2 + 5), 0.4, Colors.TEXT_MUTED, 1)
    
    def _get_activity_icon(self, activity: str) -> str:
        """Get icon representation for activity."""
        icons = {
            'standing': '/|\\',
            'sitting': '_|_',
            'walking': '/\\/',
            'idle': '...',
        }
        return icons.get(activity.lower(), '?')
    
    def update(self, sensor_data, holistic_result=None):
        """Update dashboard with new data."""
        self._last_sensor_data = sensor_data
        
        # Update metrics
        now = time.time()
        dt = now - self._last_frame_time
        fps = 1.0 / dt if dt > 0 else 0
        self._fps_history.append(fps)
        self._metrics.fps = np.mean(list(self._fps_history)[-10:])
        self._last_frame_time = now
        
        if holistic_result:
            self._metrics.landmarks = holistic_result.total_landmarks
            self._metrics.face_detected = holistic_result.has_face
            self._metrics.hands_detected = int(holistic_result.has_left_hand) + int(holistic_result.has_right_hand)
        
        if sensor_data:
            self._metrics.camera_on = sensor_data.frame is not None
            self._metrics.wifi_on = sensor_data.wifi_presence is not None
            self._metrics.presence = sensor_data.fused_presence or sensor_data.wifi_presence or 0.0
            self._metrics.activity = sensor_data.fused_activity or sensor_data.camera_activity or "idle"
        
        # Update animation
        self._animation_frame += 1
        self._pulse_phase += 0.15
        
        # Render
        self._render()
    
    def _render(self):
        """Render the complete dashboard."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = Colors.BACKGROUND
        
        # Draw components
        self._draw_header(frame)
        
        # Camera view with skeleton
        camera_frame = None
        if self._last_sensor_data and self._last_sensor_data.frame is not None:
            camera_frame = self._last_sensor_data.frame.copy()
        self._draw_camera_view(frame, camera_frame)
        
        # Right panel cards
        self._draw_metrics_card(frame)
        self._draw_landmarks_card(frame)
        self._draw_activity_card(frame)
        self._draw_gesture_card(frame)
        self._draw_fps_graph(frame)
        
        # Status bar
        self._draw_status_bar(frame)
        
        self._frame_buffer = frame
    
    def run(self):
        """Run dashboard event loop."""
        self._running = True
        logger.info("Premium Dashboard running. Press 'Q' to quit.")
        
        while self._running:
            if self._frame_buffer is not None:
                cv2.imshow(self.window_name, self._frame_buffer)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                self._running = False
            elif key == ord('f'):
                self._toggle_fullscreen()
            elif key == ord('s'):
                self._save_screenshot()
        
        self.close()
    
    def _toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        prop = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN)
        if prop == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        else:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    def _save_screenshot(self):
        """Save screenshot."""
        import os
        from datetime import datetime
        
        os.makedirs("screenshots", exist_ok=True)
        filename = f"screenshots/wallsignal_pro_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(filename, self._frame_buffer)
        logger.info(f"Screenshot saved: {filename}")
    
    def close(self):
        """Close dashboard."""
        self._running = False
        cv2.destroyWindow(self.window_name)
        logger.info("Premium Dashboard closed")
