"""Camera module for capture and pose estimation."""

from src.camera.capture import CameraCapture
from src.camera.pose_estimator import PoseEstimator
from src.camera.activity_classifier import ActivityClassifier

__all__ = ["CameraCapture", "PoseEstimator", "ActivityClassifier"]
