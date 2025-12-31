"""
Visualization Overlays.

Provides overlay rendering functions for pose and heatmap visualization.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional


# Color definitions
POSE_COLORS = {
    'skeleton': (0, 255, 0),     # Green
    'keypoint': (0, 0, 255),     # Red
    'bbox': (255, 255, 0),       # Cyan
    'text': (255, 255, 255),     # White
}

HEATMAP_COLORS = {
    'low': (0, 0, 128),         # Dark blue
    'mid': (0, 255, 255),       # Yellow
    'high': (0, 0, 255),        # Red
}


class PoseOverlay:
    """
    Draws pose overlays on frames.
    """
    
    # COCO skeleton connections
    SKELETON = [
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
    
    # Limb colors for visualization
    LIMB_COLORS = [
        (255, 0, 0),    # Blue
        (255, 85, 0),
        (255, 170, 0),
        (255, 255, 0),
        (170, 255, 0),
        (85, 255, 0),
        (0, 255, 0),    # Green
        (0, 255, 85),
        (0, 255, 170),
        (0, 255, 255),
        (0, 170, 255),
        (0, 85, 255),
        (0, 0, 255),    # Red
        (85, 0, 255),
        (170, 0, 255),
        (255, 0, 255),
    ]
    
    @classmethod
    def draw(
        cls,
        frame: np.ndarray,
        keypoints: np.ndarray,
        confidence_threshold: float = 0.3,
        skeleton_color: Optional[Tuple[int, int, int]] = None,
        keypoint_color: Optional[Tuple[int, int, int]] = None,
        line_thickness: int = 2,
        point_radius: int = 4,
        show_confidence: bool = False,
        colorful: bool = True,
    ) -> np.ndarray:
        """
        Draw pose skeleton on frame.
        
        Args:
            frame: Input frame (will be modified in place)
            keypoints: Keypoints array (N, 17, 3) or (17, 3)
            confidence_threshold: Minimum confidence to draw
            skeleton_color: Override skeleton color
            keypoint_color: Override keypoint color
            line_thickness: Skeleton line thickness
            point_radius: Keypoint circle radius
            show_confidence: Show confidence values
            colorful: Use colorful limbs
            
        Returns:
            Frame with pose overlay
        """
        if keypoints.ndim == 2:
            keypoints = keypoints[np.newaxis, ...]
        
        for person_kp in keypoints:
            # Draw skeleton
            for i, (start_idx, end_idx) in enumerate(cls.SKELETON):
                if start_idx >= len(person_kp) or end_idx >= len(person_kp):
                    continue
                
                start_kp = person_kp[start_idx]
                end_kp = person_kp[end_idx]
                
                if start_kp[2] < confidence_threshold or end_kp[2] < confidence_threshold:
                    continue
                
                start_pt = (int(start_kp[0]), int(start_kp[1]))
                end_pt = (int(end_kp[0]), int(end_kp[1]))
                
                color = skeleton_color or (cls.LIMB_COLORS[i % len(cls.LIMB_COLORS)] if colorful else POSE_COLORS['skeleton'])
                cv2.line(frame, start_pt, end_pt, color, line_thickness)
            
            # Draw keypoints
            for i, kp in enumerate(person_kp):
                if kp[2] < confidence_threshold:
                    continue
                
                pt = (int(kp[0]), int(kp[1]))
                color = keypoint_color or POSE_COLORS['keypoint']
                
                cv2.circle(frame, pt, point_radius, color, -1)
                cv2.circle(frame, pt, point_radius + 1, (0, 0, 0), 1)
                
                if show_confidence:
                    cv2.putText(
                        frame, f"{kp[2]:.1f}",
                        (pt[0] + 5, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                        POSE_COLORS['text'], 1
                    )
        
        return frame
    
    @classmethod
    def draw_bbox(
        cls,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
        label: str = "",
        color: Tuple[int, int, int] = (255, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw bounding box with label."""
        x1, y1, x2, y2 = map(int, bbox)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        
        if label:
            # Background for text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw + 5, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
        
        return frame


class HeatmapOverlay:
    """
    Draws heatmap overlays on frames.
    """
    
    @classmethod
    def draw(
        cls,
        frame: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """
        Overlay heatmap on frame.
        
        Args:
            frame: Input frame
            heatmap: Heatmap array (H, W) normalized to [0, 1]
            alpha: Blend alpha
            colormap: OpenCV colormap
            region: Optional (x, y, w, h) region to place heatmap
            
        Returns:
            Frame with heatmap overlay
        """
        if region is None:
            # Full frame
            target_size = (frame.shape[1], frame.shape[0])
            x, y = 0, 0
        else:
            x, y, w, h = region
            target_size = (w, h)
        
        # Resize and colorize
        heatmap_resized = cv2.resize(heatmap, target_size, interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = (np.clip(heatmap_resized, 0, 1) * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        
        # Blend
        if region is None:
            frame = cv2.addWeighted(frame, 1 - alpha, heatmap_colored, alpha, 0)
        else:
            roi = frame[y:y+target_size[1], x:x+target_size[0]]
            blended = cv2.addWeighted(roi, 1 - alpha, heatmap_colored, alpha, 0)
            frame[y:y+target_size[1], x:x+target_size[0]] = blended
        
        return frame
    
    @classmethod
    def draw_position_marker(
        cls,
        frame: np.ndarray,
        heatmap: np.ndarray,
        frame_region: Tuple[int, int, int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        marker_size: int = 10,
    ) -> np.ndarray:
        """
        Draw position marker at heatmap peak.
        
        Args:
            frame: Input frame
            heatmap: Position heatmap
            frame_region: (x, y, w, h) region where heatmap is displayed
            color: Marker color
            marker_size: Size of marker
            
        Returns:
            Frame with marker
        """
        x, y, w, h = frame_region
        
        # Find peak
        peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
        
        # Convert to frame coordinates
        marker_x = x + int(peak[1] / heatmap.shape[1] * w)
        marker_y = y + int(peak[0] / heatmap.shape[0] * h)
        
        # Draw crosshair marker
        cv2.circle(frame, (marker_x, marker_y), marker_size, color, 2)
        cv2.circle(frame, (marker_x, marker_y), marker_size // 3, color, -1)
        cv2.line(frame, (marker_x - marker_size, marker_y), 
                (marker_x + marker_size, marker_y), color, 1)
        cv2.line(frame, (marker_x, marker_y - marker_size), 
                (marker_x, marker_y + marker_size), color, 1)
        
        return frame


class MetricsOverlay:
    """
    Draws metrics and statistics overlay.
    """
    
    @classmethod
    def draw_fps(
        cls,
        frame: np.ndarray,
        fps: float,
        position: Tuple[int, int] = (10, 30),
    ) -> np.ndarray:
        """Draw FPS counter."""
        text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        return frame
    
    @classmethod
    def draw_presence(
        cls,
        frame: np.ndarray,
        presence: float,
        position: Tuple[int, int] = (10, 60),
    ) -> np.ndarray:
        """Draw presence probability."""
        color = (0, 255, 0) if presence > 0.5 else (0, 0, 255)
        text = f"Presence: {presence*100:.0f}%"
        cv2.putText(
            frame, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )
        return frame
    
    @classmethod
    def draw_activity(
        cls,
        frame: np.ndarray,
        activity: str,
        position: Tuple[int, int] = (10, 90),
    ) -> np.ndarray:
        """Draw activity label."""
        text = f"Activity: {activity.capitalize()}"
        cv2.putText(
            frame, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        return frame
    
    @classmethod
    def draw_modality_status(
        cls,
        frame: np.ndarray,
        camera_on: bool,
        wifi_on: bool,
        position: Tuple[int, int] = (10, 120),
    ) -> np.ndarray:
        """Draw modality status indicators."""
        # Camera indicator
        cam_color = (0, 255, 0) if camera_on else (0, 0, 255)
        cv2.circle(frame, position, 8, cam_color, -1)
        cv2.putText(
            frame, "CAM", (position[0] + 15, position[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, cam_color, 1
        )
        
        # WiFi indicator
        wifi_pos = (position[0] + 70, position[1])
        wifi_color = (0, 255, 0) if wifi_on else (0, 0, 255)
        cv2.circle(frame, wifi_pos, 8, wifi_color, -1)
        cv2.putText(
            frame, "WIFI", (wifi_pos[0] + 15, wifi_pos[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, wifi_color, 1
        )
        
        return frame
