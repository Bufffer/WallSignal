#!/usr/bin/env python3
"""
WallSignal Pro - Advanced Human Pose Detection

Premium version with:
- Full body skeleton (33 landmarks)
- Hand tracking with fingers (21 landmarks per hand)
- Face mesh with detailed features (468 landmarks)
- Premium glassmorphism UI
- Real-time performance graphs
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from loguru import logger
from dataclasses import dataclass
from typing import Optional


@dataclass
class SensorData:
    """Simplified sensor data for pro version."""
    frame: Optional[np.ndarray] = None
    timestamp: float = 0.0
    pose_keypoints: Optional[np.ndarray] = None
    camera_activity: str = "idle"
    wifi_presence: Optional[float] = None
    fused_presence: Optional[float] = None
    fused_activity: Optional[str] = None


def parse_args():
    parser = argparse.ArgumentParser(description="WallSignal Pro - Advanced Human Pose Detection")
    
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID')
    parser.add_argument('--width', type=int, default=1280, help='Camera width')
    parser.add_argument('--height', type=int, default=720, help='Camera height')
    parser.add_argument('--model-complexity', type=int, default=1, choices=[0, 1, 2],
                       help='Model complexity: 0=Lite, 1=Full, 2=Heavy')
    parser.add_argument('--no-face', action='store_true', help='Disable face detection')
    parser.add_argument('--no-hands', action='store_true', help='Disable hand detection')
    parser.add_argument('--fullscreen', action='store_true', help='Start in fullscreen')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Banner
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   ██╗    ██╗ █████╗ ██╗     ██╗     ███████╗██╗ ██████╗       ║
    ║   ██║    ██║██╔══██╗██║     ██║     ██╔════╝██║██╔════╝       ║
    ║   ██║ █╗ ██║███████║██║     ██║     ███████╗██║██║  ███╗      ║
    ║   ██║███╗██║██╔══██║██║     ██║     ╚════██║██║██║   ██║      ║
    ║   ╚███╔███╔╝██║  ██║███████╗███████╗███████║██║╚██████╔╝      ║
    ║    ╚══╝╚══╝ ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝ ╚═════╝       ║
    ║                                                               ║
    ║                    P R O   E D I T I O N                      ║
    ║                                                               ║
    ║   ✓ Full Body Skeleton (33 landmarks)                        ║
    ║   ✓ Hand Tracking with Fingers (42 landmarks)                ║
    ║   ✓ Face Mesh with Details (468 landmarks)                   ║
    ║   ✓ Premium Glassmorphism UI                                 ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Check for MediaPipe
    try:
        import mediapipe as mp
        logger.info("MediaPipe loaded successfully")
    except ImportError:
        logger.error("MediaPipe not installed!")
        logger.info("Installing MediaPipe...")
        os.system("pip install mediapipe")
        import mediapipe as mp
    
    # Import our modules
    from src.camera.holistic_estimator import HolisticEstimator, HolisticResult
    from src.visualization.premium_dashboard import PremiumDashboard
    
    # Initialize camera
    logger.info(f"Opening camera {args.camera}...")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        logger.error("Failed to open camera!")
        return 1
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"Camera opened: {actual_width}x{actual_height}")
    
    # Initialize holistic estimator
    logger.info("Initializing MediaPipe Holistic...")
    estimator = HolisticEstimator(
        model_complexity=args.model_complexity,
        refine_face_landmarks=not args.no_face,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    
    # Initialize premium dashboard
    logger.info("Initializing Premium Dashboard...")
    dashboard = PremiumDashboard(
        window_size=(1920, 1080),
        window_name="WallSignal Pro"
    )
    
    if args.fullscreen:
        cv2.setWindowProperty(dashboard.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    logger.info("System ready! Press 'Q' to quit.")
    
    # Main loop
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame")
                continue
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Estimate pose
            result = estimator.estimate(
                frame,
                use_detailed_hands=not args.no_hands,
                use_detailed_face=not args.no_face,
            )
            
            # Draw landmarks on frame
            annotated_frame = estimator.draw_landmarks(
                frame, result,
                draw_pose=True,
                draw_hands=not args.no_hands,
                draw_face=not args.no_face,
            )
            
            # Get gestures
            gesture_left = ""
            gesture_right = ""
            if result.left_hand_landmarks is not None:
                gesture_left = estimator.get_gesture(result.left_hand_landmarks)
            if result.right_hand_landmarks is not None:
                gesture_right = estimator.get_gesture(result.right_hand_landmarks)
            
            # Determine activity
            activity = "idle"
            if result.has_pose and result.pose_landmarks is not None:
                # Simple activity detection based on pose
                landmarks = result.pose_landmarks
                
                # Check if standing (hips above knees)
                if len(landmarks) > 26:
                    left_hip = landmarks[23]
                    left_knee = landmarks[25]
                    
                    if left_hip[2] > 0.3 and left_knee[2] > 0.3:
                        hip_y = left_hip[1]
                        knee_y = left_knee[1]
                        
                        if hip_y < knee_y - 50:  # Standing
                            activity = "standing"
                        elif hip_y > knee_y - 20:  # Sitting
                            activity = "sitting"
            
            # Create sensor data
            sensor_data = SensorData(
                frame=annotated_frame,
                timestamp=time.time(),
                camera_activity=activity,
                fused_activity=activity,
                fused_presence=1.0 if result.has_pose else 0.0,
            )
            
            # Update dashboard
            dashboard._metrics.gesture_left = gesture_left
            dashboard._metrics.gesture_right = gesture_right
            dashboard.update(sensor_data, result)
            
            # Display
            cv2.imshow(dashboard.window_name, dashboard._frame_buffer)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('f'):
                dashboard._toggle_fullscreen()
            elif key == ord('s'):
                dashboard._save_screenshot()
            
            frame_count += 1
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    finally:
        # Cleanup
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        
        logger.info(f"Session stats: {frame_count} frames, {avg_fps:.1f} avg FPS")
        
        cap.release()
        estimator.release()
        cv2.destroyAllWindows()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
