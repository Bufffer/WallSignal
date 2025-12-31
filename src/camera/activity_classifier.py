"""
Activity classification from pose data.
"""

import numpy as np
from typing import Optional, List, Dict, Tuple
from collections import deque
from loguru import logger


# Activity labels
ACTIVITY_LABELS = [
    "standing",
    "sitting", 
    "walking",
    "idle",
    "exercising",
    "lying_down",
]


class ActivityClassifier:
    """
    Classifies human activity from pose sequences.
    
    Uses heuristic rules and temporal analysis to determine
    activity state from skeletal pose data.
    """
    
    def __init__(
        self,
        history_size: int = 30,
        movement_threshold: float = 20.0,
        sitting_angle_threshold: float = 120.0,
    ):
        """
        Initialize activity classifier.
        
        Args:
            history_size: Number of frames to keep for temporal analysis
            movement_threshold: Pixel movement threshold for walking detection
            sitting_angle_threshold: Knee angle threshold for sitting detection
        """
        self.history_size = history_size
        self.movement_threshold = movement_threshold
        self.sitting_angle_threshold = np.radians(sitting_angle_threshold)
        
        # Pose history for temporal analysis
        self._pose_history: deque = deque(maxlen=history_size)
        self._position_history: deque = deque(maxlen=history_size)
        
        # State tracking
        self._current_activity = "idle"
        self._activity_confidence = 0.0
        self._last_keypoints: Optional[np.ndarray] = None
    
    def classify(
        self,
        keypoints: np.ndarray,
        confidences: Optional[np.ndarray] = None,
    ) -> Tuple[str, float]:
        """
        Classify activity from pose keypoints.
        
        Args:
            keypoints: 17x3 keypoint array (x, y, confidence)
            confidences: Optional separate confidence array
            
        Returns:
            Tuple of (activity_label, confidence)
        """
        if keypoints is None or len(keypoints) == 0:
            return "unknown", 0.0
        
        # For multiple people, analyze the first person
        if keypoints.ndim == 3:
            keypoints = keypoints[0]
        
        # Update history
        self._pose_history.append(keypoints.copy())
        center = self._get_body_center(keypoints)
        if center is not None:
            self._position_history.append(center)
        
        # Calculate features
        features = self._extract_features(keypoints)
        
        # Rule-based classification
        activity, confidence = self._classify_rules(keypoints, features)
        
        # Update state
        self._current_activity = activity
        self._activity_confidence = confidence
        self._last_keypoints = keypoints.copy()
        
        return activity, confidence
    
    def _get_body_center(self, keypoints: np.ndarray) -> Optional[Tuple[float, float]]:
        """Get body center from keypoints."""
        # Use hip center
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        
        if left_hip[2] > 0.3 and right_hip[2] > 0.3:
            center_x = (left_hip[0] + right_hip[0]) / 2
            center_y = (left_hip[1] + right_hip[1]) / 2
            return (center_x, center_y)
        
        return None
    
    def _extract_features(self, keypoints: np.ndarray) -> Dict[str, float]:
        """Extract activity-relevant features from keypoints."""
        features = {}
        
        # Vertical ratio (head-to-feet vs width)
        head = keypoints[0]  # nose
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        
        if head[2] > 0.3 and left_ankle[2] > 0.3 and right_ankle[2] > 0.3:
            ankle_y = (left_ankle[1] + right_ankle[1]) / 2
            height = abs(ankle_y - head[1])
            
            if left_shoulder[2] > 0.3 and right_shoulder[2] > 0.3:
                width = abs(right_shoulder[0] - left_shoulder[0])
                features['aspect_ratio'] = height / (width + 1e-6)
            
            features['body_height'] = height
        
        # Knee angles
        left_knee_angle = self._calculate_angle(keypoints, 11, 13, 15)
        right_knee_angle = self._calculate_angle(keypoints, 12, 14, 16)
        
        features['left_knee_angle'] = left_knee_angle
        features['right_knee_angle'] = right_knee_angle
        features['avg_knee_angle'] = (left_knee_angle + right_knee_angle) / 2
        
        # Hip-knee vertical distance
        left_hip = keypoints[11]
        left_knee = keypoints[13]
        if left_hip[2] > 0.3 and left_knee[2] > 0.3:
            features['hip_knee_diff'] = abs(left_hip[1] - left_knee[1])
        else:
            features['hip_knee_diff'] = 100  # Default to standing
        
        # Movement speed (from history)
        if len(self._position_history) >= 2:
            positions = list(self._position_history)
            deltas = []
            for i in range(1, len(positions)):
                dx = positions[i][0] - positions[i-1][0]
                dy = positions[i][1] - positions[i-1][1]
                deltas.append(np.sqrt(dx**2 + dy**2))
            
            features['avg_movement'] = np.mean(deltas)
            features['max_movement'] = np.max(deltas)
        else:
            features['avg_movement'] = 0.0
            features['max_movement'] = 0.0
        
        return features
    
    def _calculate_angle(
        self,
        keypoints: np.ndarray,
        p1_idx: int,
        vertex_idx: int,
        p2_idx: int,
    ) -> float:
        """Calculate angle at vertex between p1 and p2."""
        p1 = keypoints[p1_idx]
        vertex = keypoints[vertex_idx]
        p2 = keypoints[p2_idx]
        
        # Check confidence
        if p1[2] < 0.3 or vertex[2] < 0.3 or p2[2] < 0.3:
            return np.pi  # Default to straight
        
        v1 = p1[:2] - vertex[:2]
        v2 = p2[:2] - vertex[:2]
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        angle = np.arccos(np.clip(cos_angle, -1, 1))
        
        return angle
    
    def _classify_rules(
        self,
        keypoints: np.ndarray,
        features: Dict[str, float],
    ) -> Tuple[str, float]:
        """Rule-based activity classification."""
        
        # Check for lying down
        aspect_ratio = features.get('aspect_ratio', 2.0)
        if aspect_ratio < 1.0:
            return "lying_down", 0.8
        
        # Check for sitting
        avg_knee_angle = features.get('avg_knee_angle', np.pi)
        hip_knee_diff = features.get('hip_knee_diff', 100)
        
        if avg_knee_angle < self.sitting_angle_threshold and hip_knee_diff < 50:
            return "sitting", 0.85
        
        # Check for walking/moving
        avg_movement = features.get('avg_movement', 0)
        if avg_movement > self.movement_threshold:
            return "walking", 0.75
        
        # Check for exercising (large movements)
        max_movement = features.get('max_movement', 0)
        if max_movement > self.movement_threshold * 3:
            return "exercising", 0.7
        
        # Default cases
        if avg_knee_angle > np.radians(160):
            return "standing", 0.8
        
        if avg_movement < self.movement_threshold * 0.2:
            return "idle", 0.75
        
        return "standing", 0.6
    
    def get_activity_history(self, window: int = 10) -> List[str]:
        """Get recent activity history."""
        if len(self._pose_history) < window:
            return [self._current_activity] * len(self._pose_history)
        
        activities = []
        for kp in list(self._pose_history)[-window:]:
            if kp is not None:
                features = self._extract_features(kp)
                activity, _ = self._classify_rules(kp, features)
                activities.append(activity)
        
        return activities
    
    def get_smoothed_activity(self) -> Tuple[str, float]:
        """Get temporally smoothed activity label."""
        history = self.get_activity_history(window=10)
        
        if not history:
            return self._current_activity, self._activity_confidence
        
        # Count occurrences
        from collections import Counter
        counts = Counter(history)
        most_common = counts.most_common(1)[0]
        
        activity = most_common[0]
        confidence = most_common[1] / len(history)
        
        return activity, confidence
    
    def reset(self):
        """Reset classifier state."""
        self._pose_history.clear()
        self._position_history.clear()
        self._current_activity = "idle"
        self._activity_confidence = 0.0
        self._last_keypoints = None
    
    @staticmethod
    def label_to_index(label: str) -> int:
        """Convert activity label to index."""
        return ACTIVITY_LABELS.index(label.lower())
    
    @staticmethod
    def index_to_label(index: int) -> str:
        """Convert index to activity label."""
        return ACTIVITY_LABELS[index]
