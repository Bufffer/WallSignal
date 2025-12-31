#!/usr/bin/env python3
"""
Download pretrained models for WallSignal.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger


def download_yolo_pose():
    """Download YOLOv8 pose models."""
    try:
        from ultralytics import YOLO
        
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        # Download different model sizes
        model_names = [
            "yolov8n-pose",
            "yolov8s-pose",
            "yolov8m-pose",
        ]
        
        for name in model_names:
            logger.info(f"Downloading {name}...")
            model = YOLO(f"{name}.pt")
            logger.info(f"Downloaded {name} successfully")
        
        return True
        
    except ImportError:
        logger.error("Ultralytics not installed. Run: pip install ultralytics")
        return False
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False


def main():
    logger.info("Downloading pretrained models...")
    
    success = download_yolo_pose()
    
    if success:
        logger.info("All models downloaded successfully!")
    else:
        logger.warning("Some models failed to download")
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
