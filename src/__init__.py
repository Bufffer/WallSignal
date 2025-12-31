"""
WallSignal - WiFi-Assisted Human Pose and Through-Wall Localization System

A hybrid AI system combining camera-based pose estimation with WiFi CSI
for through-wall human sensing and localization.
"""

__version__ = "1.0.0"
__author__ = "WallSignal Research Team"
__description__ = "Advanced Multimodal AI for Human Sensing"

from src.core.system import WallSignalSystem
from src.core.config import Config

__all__ = [
    "WallSignalSystem",
    "Config",
    "__version__"
]
