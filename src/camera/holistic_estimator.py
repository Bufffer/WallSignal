"""
Holistic Pose Estimation with MediaPipe.

Detects full body, hands, and face landmarks for comprehensive
human pose analysis including:
- 33 body pose landmarks
- 21 landmarks per hand (42 total)
- 478 face mesh landmarks
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
from dataclasses import dataclass
from loguru import logger

MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_LEGACY = False

try:
    import mediapipe as mp
    # Check for new API (0.10.x)
    if hasattr(mp, 'solutions'):
        MEDIAPIPE_AVAILABLE = True
        MEDIAPIPE_LEGACY = True
        logger.info("MediaPipe legacy API detected")
    elif hasattr(mp.tasks, 'vision'):
        MEDIAPIPE_AVAILABLE = True
        MEDIAPIPE_LEGACY = False
        logger.info("MediaPipe tasks API detected")
    else:
        logger.warning("MediaPipe API not recognized")
except ImportError:
    logger.warning("MediaPipe not available. Install with: pip install mediapipe")
except Exception as e:
    logger.warning(f"MediaPipe check failed: {e}")


@dataclass
class HolisticResult:
    """Container for holistic detection results."""
    # Body pose (33 landmarks)
    pose_landmarks: Optional[np.ndarray] = None
    pose_world_landmarks: Optional[np.ndarray] = None
    
    # Hands (21 landmarks each)
    left_hand_landmarks: Optional[np.ndarray] = None
    right_hand_landmarks: Optional[np.ndarray] = None
    
    # Face (478 landmarks)
    face_landmarks: Optional[np.ndarray] = None
    
    # Detected flags
    has_pose: bool = False
    has_left_hand: bool = False
    has_right_hand: bool = False
    has_face: bool = False
    
    # Confidence scores
    pose_confidence: float = 0.0
    face_confidence: float = 0.0
    
    @property
    def total_landmarks(self) -> int:
        """Get total number of detected landmarks."""
        count = 0
        if self.pose_landmarks is not None:
            count += len(self.pose_landmarks)
        if self.left_hand_landmarks is not None:
            count += len(self.left_hand_landmarks)
        if self.right_hand_landmarks is not None:
            count += len(self.right_hand_landmarks)
        if self.face_landmarks is not None:
            count += len(self.face_landmarks)
        return count


class HolisticEstimator:
    """
    Full body, hands, and face landmark detection using MediaPipe.
    
    Supports both legacy (solutions) and new (tasks) API.
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        smooth_segmentation: bool = True,
        refine_face_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize Holistic estimator."""
        self.model_complexity = model_complexity
        self.refine_face = refine_face_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        self.pose_detector = None
        self.hand_detector = None
        self.face_detector = None
        
        self._frame_width = 1280
        self._frame_height = 720
        
        if MEDIAPIPE_AVAILABLE:
            if MEDIAPIPE_LEGACY:
                self._init_legacy_models()
            else:
                self._init_tasks_models()
    
    def _init_legacy_models(self):
        """Initialize MediaPipe legacy solutions API."""
        try:
            self.mp_pose = mp.solutions.pose
            self.mp_hands = mp.solutions.hands
            self.mp_face_mesh = mp.solutions.face_mesh
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            # Pose detector
            self.pose_detector = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=self.model_complexity,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            
            # Hand detector
            self.hand_detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            
            # Face mesh detector
            if self.refine_face:
                self.face_detector = self.mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
            
            logger.info("MediaPipe legacy models initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe legacy: {e}")
    
    def _init_tasks_models(self):
        """Initialize MediaPipe tasks API (new version)."""
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            # For tasks API, we'd need to download model files
            # This is more complex, so we'll use a simpler approach
            logger.info("MediaPipe tasks API - using simplified detection")
            
            # We'll use OpenCV's DNN module as fallback
            self._use_opencv_fallback = True
            
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe tasks: {e}")
    
    def estimate(
        self,
        frame: np.ndarray,
        use_detailed_hands: bool = True,
        use_detailed_face: bool = True,
    ) -> HolisticResult:
        """
        Estimate full body, hands, and face landmarks.
        
        Args:
            frame: BGR input frame
            use_detailed_hands: Use hand detection
            use_detailed_face: Use face mesh detection
            
        Returns:
            HolisticResult with all landmarks
        """
        result = HolisticResult()
        
        self._frame_height, self._frame_width = frame.shape[:2]
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if not MEDIAPIPE_AVAILABLE:
            return result
        
        if MEDIAPIPE_LEGACY:
            return self._estimate_legacy(rgb_frame, result, use_detailed_hands, use_detailed_face)
        else:
            return self._estimate_simple(frame, result)
    
    def _estimate_legacy(
        self,
        rgb_frame: np.ndarray,
        result: HolisticResult,
        use_hands: bool,
        use_face: bool,
    ) -> HolisticResult:
        """Estimate using legacy MediaPipe API."""
        h, w = rgb_frame.shape[:2]
        
        # Pose detection
        if self.pose_detector:
            pose_results = self.pose_detector.process(rgb_frame)
            
            if pose_results.pose_landmarks:
                result.has_pose = True
                result.pose_landmarks = self._landmarks_to_array(
                    pose_results.pose_landmarks.landmark, w, h
                )
                # Calculate confidence
                confidences = [lm.visibility for lm in pose_results.pose_landmarks.landmark]
                result.pose_confidence = np.mean(confidences)
            
            if pose_results.pose_world_landmarks:
                result.pose_world_landmarks = self._landmarks_to_array(
                    pose_results.pose_world_landmarks.landmark, 1, 1, world=True
                )
        
        # Hand detection
        if use_hands and self.hand_detector:
            hand_results = self.hand_detector.process(rgb_frame)
            
            if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    hand_results.multi_hand_landmarks,
                    hand_results.multi_handedness
                ):
                    hand_array = self._landmarks_to_array(hand_landmarks.landmark, w, h)
                    hand_label = handedness.classification[0].label
                    
                    # Note: MediaPipe returns labels from camera perspective
                    # Since we flip the image, we need to swap
                    if hand_label == 'Right':  # Appears as left in flipped view
                        result.left_hand_landmarks = hand_array
                        result.has_left_hand = True
                    else:
                        result.right_hand_landmarks = hand_array
                        result.has_right_hand = True
        
        # Face detection
        if use_face and self.face_detector:
            face_results = self.face_detector.process(rgb_frame)
            
            if face_results.multi_face_landmarks:
                result.has_face = True
                result.face_landmarks = self._landmarks_to_array(
                    face_results.multi_face_landmarks[0].landmark, w, h
                )
                result.face_confidence = 1.0
        
        return result
    
    def _estimate_simple(
        self,
        frame: np.ndarray,
        result: HolisticResult,
    ) -> HolisticResult:
        """Simple estimation fallback."""
        # Just return empty result if tasks API isn't set up
        return result
    
    def _landmarks_to_array(
        self,
        landmarks,
        width: int,
        height: int,
        world: bool = False,
    ) -> np.ndarray:
        """Convert MediaPipe landmarks to numpy array."""
        if world:
            return np.array([
                [lm.x, lm.y, lm.z, getattr(lm, 'visibility', 1.0)]
                for lm in landmarks
            ], dtype=np.float32)
        else:
            return np.array([
                [lm.x * width, lm.y * height, getattr(lm, 'visibility', 1.0)]
                for lm in landmarks
            ], dtype=np.float32)
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        result: HolisticResult,
        draw_pose: bool = True,
        draw_hands: bool = True,
        draw_face: bool = True,
        pose_color: Tuple[int, int, int] = (0, 255, 170),
        hand_color_left: Tuple[int, int, int] = (255, 200, 0),
        hand_color_right: Tuple[int, int, int] = (0, 200, 255),
        face_color: Tuple[int, int, int] = (200, 150, 255),
    ) -> np.ndarray:
        """Draw all landmarks on frame."""
        annotated = frame.copy()
        
        # Draw pose skeleton
        if draw_pose and result.pose_landmarks is not None:
            self._draw_pose_skeleton(annotated, result.pose_landmarks, pose_color)
        
        # Draw hands
        if draw_hands:
            if result.left_hand_landmarks is not None:
                self._draw_hand(annotated, result.left_hand_landmarks, hand_color_left)
            if result.right_hand_landmarks is not None:
                self._draw_hand(annotated, result.right_hand_landmarks, hand_color_right)
        
        # Draw face
        if draw_face and result.face_landmarks is not None:
            self._draw_face_mesh(annotated, result.face_landmarks, face_color)
        
        return annotated
    
    def _draw_pose_skeleton(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        color: Tuple[int, int, int],
    ):
        """Draw body pose skeleton."""
        # MediaPipe Pose connections
        connections = [
            # Face
            (0, 1), (1, 2), (2, 3), (3, 7),  # Left eye
            (0, 4), (4, 5), (5, 6), (6, 8),  # Right eye
            (9, 10),  # Mouth
            # Torso
            (11, 12), (11, 23), (12, 24), (23, 24),
            # Left arm
            (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
            # Right arm
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
            # Left leg
            (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
            # Right leg
            (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
        ]
        
        # Draw connections with gradient effect
        for start_idx, end_idx in connections:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                
                if start[2] > 0.3 and end[2] > 0.3:
                    pt1 = (int(start[0]), int(start[1]))
                    pt2 = (int(end[0]), int(end[1]))
                    cv2.line(frame, pt1, pt2, color, 3, cv2.LINE_AA)
        
        # Draw landmark points
        for i, lm in enumerate(landmarks):
            if lm[2] > 0.3:
                pt = (int(lm[0]), int(lm[1]))
                
                # Larger points for key joints
                key_joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
                radius = 6 if i in key_joints else 4
                
                cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
                cv2.circle(frame, pt, radius + 1, (255, 255, 255), 1, cv2.LINE_AA)
    
    def _draw_hand(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        color: Tuple[int, int, int],
    ):
        """Draw hand with finger connections."""
        # Hand connections
        connections = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle
            (0, 9), (9, 10), (10, 11), (11, 12),
            # Ring
            (0, 13), (13, 14), (14, 15), (15, 16),
            # Pinky
            (0, 17), (17, 18), (18, 19), (19, 20),
            # Palm
            (5, 9), (9, 13), (13, 17),
        ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                pt1 = (int(landmarks[start_idx][0]), int(landmarks[start_idx][1]))
                pt2 = (int(landmarks[end_idx][0]), int(landmarks[end_idx][1]))
                cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)
        
        # Draw landmarks
        fingertip_indices = [4, 8, 12, 16, 20]
        for i, lm in enumerate(landmarks):
            pt = (int(lm[0]), int(lm[1]))
            radius = 6 if i in fingertip_indices else 3
            cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
            if i in fingertip_indices:
                cv2.circle(frame, pt, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
    
    def _draw_face_mesh(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        color: Tuple[int, int, int],
    ):
        """Draw face mesh with key features."""
        # Face contour
        face_oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                     397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                     172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        
        # Draw face outline
        points = []
        for idx in face_oval:
            if idx < len(landmarks):
                points.append([int(landmarks[idx][0]), int(landmarks[idx][1])])
        
        if len(points) > 2:
            points = np.array(points)
            cv2.polylines(frame, [points], True, color, 1, cv2.LINE_AA)
        
        # Draw lips
        lips = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                409, 270, 269, 267, 0, 37, 39, 40, 185]
        self._draw_contour(frame, landmarks, lips, (0, 128, 255), True)
        
        # Draw eyes
        left_eye = [33, 7, 163, 144, 145, 153, 154, 155, 133]
        right_eye = [362, 382, 381, 380, 374, 373, 390, 249, 263]
        self._draw_contour(frame, landmarks, left_eye, (0, 255, 255), True, 1)
        self._draw_contour(frame, landmarks, right_eye, (0, 255, 255), True, 1)
        
        # Draw eyebrows
        left_brow = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
        right_brow = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
        self._draw_contour(frame, landmarks, left_brow, (180, 180, 180), False)
        self._draw_contour(frame, landmarks, right_brow, (180, 180, 180), False)
        
        # Draw nose
        nose = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
        self._draw_contour(frame, landmarks, nose, color, False)
    
    def _draw_contour(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        indices: List[int],
        color: Tuple[int, int, int],
        closed: bool = False,
        thickness: int = 1,
    ):
        """Draw a contour from landmark indices."""
        points = []
        for idx in indices:
            if idx < len(landmarks):
                points.append([int(landmarks[idx][0]), int(landmarks[idx][1])])
        
        if len(points) > 1:
            points = np.array(points)
            cv2.polylines(frame, [points], closed, color, thickness, cv2.LINE_AA)
    
    def get_gesture(self, hand_landmarks: np.ndarray) -> str:
        """Detect hand gesture."""
        if hand_landmarks is None or len(hand_landmarks) < 21:
            return ""
        
        # Fingertip and base positions
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        
        fingers_up = 0
        
        # Check each finger (except thumb)
        for tip_idx, pip_idx in zip(tips[1:], pips[1:]):
            if hand_landmarks[tip_idx][1] < hand_landmarks[pip_idx][1]:
                fingers_up += 1
        
        # Check thumb (horizontal)
        thumb_tip = hand_landmarks[4]
        thumb_ip = hand_landmarks[3]
        wrist = hand_landmarks[0]
        
        # Check if thumb is extended
        if abs(thumb_tip[0] - wrist[0]) > abs(thumb_ip[0] - wrist[0]):
            fingers_up += 1
        
        # Determine gesture
        if fingers_up == 5:
            return "open"
        elif fingers_up == 0:
            return "fist"
        elif fingers_up == 1:
            # Check which finger
            if hand_landmarks[8][1] < hand_landmarks[6][1]:  # Index
                return "pointing"
            elif hand_landmarks[20][1] < hand_landmarks[18][1]:  # Pinky
                return "pinky"
        elif fingers_up == 2:
            # Check for peace sign
            if (hand_landmarks[8][1] < hand_landmarks[6][1] and 
                hand_landmarks[12][1] < hand_landmarks[10][1]):
                return "peace"
            return "two"
        elif fingers_up == 3:
            return "three"
        elif fingers_up == 4:
            return "four"
        
        return ""
    
    def release(self):
        """Release resources."""
        if self.pose_detector:
            self.pose_detector.close()
        if self.hand_detector:
            self.hand_detector.close()
        if self.face_detector:
            self.face_detector.close()
        logger.info("MediaPipe models released")
