"""
Pose estimation module using YOLOv8-Pose.
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from loguru import logger

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("Ultralytics YOLO not available. Install with: pip install ultralytics")


# COCO Keypoint names
COCO_KEYPOINTS = [
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

# Skeleton connections for visualization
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

# Keypoint colors for visualization (RGB)
KEYPOINT_COLORS = {
    'head': (255, 0, 0),       # Red
    'torso': (0, 255, 0),      # Green
    'arms': (0, 0, 255),       # Blue
    'legs': (255, 255, 0),     # Yellow
}


class PoseEstimator:
    """
    Human pose estimation using YOLOv8-Pose.
    
    Features:
    - Real-time 2D skeletal pose estimation
    - Multi-person detection
    - Confidence scoring
    - Person tracking (optional)
    """
    
    def __init__(
        self,
        model_name: str = "yolov8m-pose",
        device: str = "cuda",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        max_detections: int = 10,
        track: bool = True,
    ):
        """
        Initialize pose estimator.
        
        Args:
            model_name: YOLOv8 pose model name (n, s, m, l, x variants)
            device: Device to run on ('cuda', 'cpu', 'mps')
            confidence_threshold: Detection confidence threshold
            iou_threshold: NMS IoU threshold
            max_detections: Maximum number of detections per frame
            track: Enable person tracking across frames
        """
        self.model_name = model_name
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.track = track
        
        self.model: Optional[YOLO] = None
        self._frame_count = 0
        
        if YOLO_AVAILABLE:
            self._load_model()
        else:
            logger.error("YOLO not available. Pose estimation disabled.")
    
    def _load_model(self):
        """Load YOLOv8 pose model."""
        try:
            logger.info(f"Loading {self.model_name} model...")
            
            # Download/load model
            self.model = YOLO(f"{self.model_name}.pt")
            
            # Determine the best available device
            import torch
            if self.device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA not available, falling back to CPU")
                self.device = "cpu"
            elif self.device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                logger.warning("MPS not available, falling back to CPU")
                self.device = "cpu"
            
            # Move to device
            self.model.to(self.device)
            
            # Warm up
            logger.info(f"Warming up model on {self.device}...")
            dummy_input = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model(dummy_input, verbose=False)
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Try CPU as last resort
            try:
                logger.info("Attempting to load model on CPU...")
                self.device = "cpu"
                self.model = YOLO(f"{self.model_name}.pt")
                self.model.to("cpu")
                dummy_input = np.zeros((480, 640, 3), dtype=np.uint8)
                self.model(dummy_input, verbose=False)
                logger.info("Model loaded successfully on CPU")
            except Exception as e2:
                logger.error(f"Failed to load model on CPU: {e2}")
                self.model = None
    
    def estimate(
        self,
        frame: np.ndarray,
        return_visualization: bool = False,
    ) -> Tuple[List[Dict], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Estimate poses in a frame.
        
        Args:
            frame: Input BGR frame
            return_visualization: Whether to return annotated frame
            
        Returns:
            Tuple of (poses, keypoints_array, confidences_array)
            - poses: List of pose dictionaries with metadata
            - keypoints_array: Nx17x3 array of keypoint (x, y, conf)
            - confidences_array: N array of overall pose confidences
        """
        if self.model is None:
            return [], None, None
        
        try:
            # Run inference
            if self.track:
                results = self.model.track(
                    frame,
                    persist=True,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    max_det=self.max_detections,
                    verbose=False,
                )
            else:
                results = self.model(
                    frame,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    max_det=self.max_detections,
                    verbose=False,
                )
            
            self._frame_count += 1
            
            # Extract poses
            poses = []
            all_keypoints = []
            all_confidences = []
            
            for result in results:
                if result.keypoints is None:
                    continue
                
                keypoints_data = result.keypoints.data.cpu().numpy()
                boxes = result.boxes
                
                for i in range(len(keypoints_data)):
                    keypoints = keypoints_data[i]  # 17x3 (x, y, conf)
                    
                    # Get bounding box
                    if boxes is not None and i < len(boxes):
                        box = boxes.xyxy[i].cpu().numpy()
                        box_conf = boxes.conf[i].cpu().numpy()
                        track_id = None
                        if hasattr(boxes, 'id') and boxes.id is not None:
                            track_id = int(boxes.id[i].cpu().numpy())
                    else:
                        box = None
                        box_conf = 0.0
                        track_id = None
                    
                    # Calculate mean keypoint confidence
                    kp_conf = np.mean(keypoints[:, 2])
                    
                    pose = {
                        'keypoints': keypoints,
                        'bbox': box,
                        'confidence': float(box_conf),
                        'keypoint_confidence': float(kp_conf),
                        'track_id': track_id,
                        'frame_id': self._frame_count,
                    }
                    
                    poses.append(pose)
                    all_keypoints.append(keypoints)
                    all_confidences.append(kp_conf)
            
            # Convert to arrays
            keypoints_array = np.array(all_keypoints) if all_keypoints else None
            confidences_array = np.array(all_confidences) if all_confidences else None
            
            return poses, keypoints_array, confidences_array
            
        except Exception as e:
            logger.error(f"Pose estimation error: {e}")
            return [], None, None
    
    def get_annotated_frame(
        self,
        frame: np.ndarray,
        poses: List[Dict],
        skeleton_color: Tuple[int, int, int] = (0, 255, 0),
        keypoint_color: Tuple[int, int, int] = (255, 0, 0),
        line_thickness: int = 2,
        point_radius: int = 5,
        show_confidence: bool = True,
    ) -> np.ndarray:
        """
        Draw pose annotations on frame.
        
        Args:
            frame: Input frame
            poses: List of pose dictionaries
            skeleton_color: BGR color for skeleton lines
            keypoint_color: BGR color for keypoints
            line_thickness: Line thickness for skeleton
            point_radius: Radius for keypoint circles
            show_confidence: Show confidence values
            
        Returns:
            Annotated frame
        """
        import cv2
        
        annotated = frame.copy()
        
        for pose in poses:
            keypoints = pose['keypoints']
            
            # Draw skeleton
            for start_idx, end_idx in SKELETON_CONNECTIONS:
                start_kp = keypoints[start_idx]
                end_kp = keypoints[end_idx]
                
                # Check confidence threshold
                if start_kp[2] < 0.3 or end_kp[2] < 0.3:
                    continue
                
                start_point = (int(start_kp[0]), int(start_kp[1]))
                end_point = (int(end_kp[0]), int(end_kp[1]))
                
                cv2.line(annotated, start_point, end_point, skeleton_color, line_thickness)
            
            # Draw keypoints
            for i, kp in enumerate(keypoints):
                if kp[2] < 0.3:
                    continue
                
                point = (int(kp[0]), int(kp[1]))
                cv2.circle(annotated, point, point_radius, keypoint_color, -1)
            
            # Draw bounding box and info
            if pose.get('bbox') is not None:
                bbox = pose['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
                
                # Show info
                if show_confidence:
                    info_text = f"ID:{pose.get('track_id', '?')} Conf:{pose['confidence']:.2f}"
                    cv2.putText(
                        annotated, info_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                    )
        
        return annotated
    
    def extract_pose_features(
        self,
        keypoints: np.ndarray,
        normalize: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Extract feature vector from pose keypoints.
        
        Args:
            keypoints: 17x3 keypoint array
            normalize: Normalize coordinates to [0, 1]
            
        Returns:
            Feature vector
        """
        if keypoints is None or len(keypoints) == 0:
            return None
        
        features = []
        
        # Flatten keypoint coordinates
        coords = keypoints[:, :2].flatten()
        
        if normalize:
            # Normalize by bounding box
            min_x, min_y = coords[::2].min(), coords[1::2].min()
            max_x, max_y = coords[::2].max(), coords[1::2].max()
            
            if max_x > min_x and max_y > min_y:
                coords[::2] = (coords[::2] - min_x) / (max_x - min_x)
                coords[1::2] = (coords[1::2] - min_y) / (max_y - min_y)
        
        features.extend(coords)
        
        # Add confidences
        features.extend(keypoints[:, 2])
        
        # Add joint angles
        angles = self._calculate_joint_angles(keypoints)
        features.extend(angles)
        
        return np.array(features, dtype=np.float32)
    
    def _calculate_joint_angles(self, keypoints: np.ndarray) -> List[float]:
        """Calculate key joint angles from keypoints."""
        angles = []
        
        # Define angle joints: (point1, vertex, point2)
        angle_joints = [
            (5, 7, 9),    # Left elbow
            (6, 8, 10),   # Right elbow
            (11, 13, 15), # Left knee
            (12, 14, 16), # Right knee
            (7, 5, 11),   # Left shoulder
            (8, 6, 12),   # Right shoulder
        ]
        
        for p1_idx, vertex_idx, p2_idx in angle_joints:
            p1 = keypoints[p1_idx][:2]
            vertex = keypoints[vertex_idx][:2]
            p2 = keypoints[p2_idx][:2]
            
            # Check if points are valid
            if keypoints[p1_idx][2] < 0.3 or keypoints[vertex_idx][2] < 0.3 or keypoints[p2_idx][2] < 0.3:
                angles.append(0.0)
                continue
            
            # Calculate angle
            v1 = p1 - vertex
            v2 = p2 - vertex
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            angles.append(float(angle))
        
        return angles
    
    @staticmethod
    def keypoint_index(name: str) -> int:
        """Get keypoint index by name."""
        return COCO_KEYPOINTS.index(name.lower())
    
    @staticmethod
    def keypoint_name(index: int) -> str:
        """Get keypoint name by index."""
        return COCO_KEYPOINTS[index]
