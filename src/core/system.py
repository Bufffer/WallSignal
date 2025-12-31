"""
WallSignal Main System - Orchestrates all components.
"""

import time
import threading
import queue
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
from loguru import logger

from src.core.config import Config
from src.camera.capture import CameraCapture
from src.camera.pose_estimator import PoseEstimator
from src.wifi.csi_receiver import CSIReceiver
from src.wifi.csi_processor import CSIProcessor
from src.wifi.wifi_model import WiFiSensingModel
from src.fusion.cross_modal import CrossModalFusion
from src.visualization.dashboard import Dashboard
from src.utils.sync import DataSynchronizer


@dataclass
class SensorData:
    """Container for synchronized sensor data."""
    timestamp: float
    
    # Camera data
    frame: Optional[np.ndarray] = None
    poses: Optional[list] = None
    pose_keypoints: Optional[np.ndarray] = None
    pose_confidences: Optional[np.ndarray] = None
    
    # WiFi data
    csi_amplitude: Optional[np.ndarray] = None
    csi_phase: Optional[np.ndarray] = None
    csi_features: Optional[np.ndarray] = None
    
    # Predictions
    camera_activity: Optional[str] = None
    camera_position: Optional[tuple] = None
    wifi_presence: Optional[float] = None
    wifi_position: Optional[np.ndarray] = None
    wifi_activity: Optional[str] = None
    
    # Fusion results
    fused_presence: Optional[float] = None
    fused_position: Optional[np.ndarray] = None
    fused_activity: Optional[str] = None
    fused_skeleton: Optional[np.ndarray] = None


class WallSignalSystem:
    """
    Main system class that orchestrates camera, WiFi, and fusion modules.
    
    Handles:
    - Component initialization
    - Data synchronization
    - Real-time processing pipeline
    - Visualization
    """
    
    def __init__(self, config: Config):
        """
        Initialize the WallSignal system.
        
        Args:
            config: System configuration
        """
        self.config = config
        self.running = False
        self._setup_logging()
        
        # Data queues for thread-safe communication
        self._camera_queue: queue.Queue = queue.Queue(maxsize=30)
        self._wifi_queue: queue.Queue = queue.Queue(maxsize=100)
        self._output_queue: queue.Queue = queue.Queue(maxsize=30)
        
        # Components
        self.camera: Optional[CameraCapture] = None
        self.pose_estimator: Optional[PoseEstimator] = None
        self.csi_receiver: Optional[CSIReceiver] = None
        self.csi_processor: Optional[CSIProcessor] = None
        self.wifi_model: Optional[WiFiSensingModel] = None
        self.fusion: Optional[CrossModalFusion] = None
        self.dashboard: Optional[Dashboard] = None
        self.synchronizer: Optional[DataSynchronizer] = None
        
        # Threads
        self._camera_thread: Optional[threading.Thread] = None
        self._wifi_thread: Optional[threading.Thread] = None
        self._processing_thread: Optional[threading.Thread] = None
        
        # Callbacks
        self._frame_callbacks: list[Callable] = []
        
        # Statistics
        self.stats = {
            'frames_processed': 0,
            'wifi_samples_processed': 0,
            'start_time': None,
            'camera_fps': 0.0,
            'wifi_fps': 0.0,
            'processing_fps': 0.0,
        }
        
        logger.info(f"WallSignal System v{config.version} initialized")
    
    def _setup_logging(self):
        """Configure logging based on config."""
        logger.remove()
        logger.add(
            lambda msg: print(msg, end=""),
            level=self.config.log_level,
            format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
            colorize=True,
        )
        
        # File logging
        if self.config.logs_dir:
            import os
            os.makedirs(self.config.logs_dir, exist_ok=True)
            logger.add(
                f"{self.config.logs_dir}/wallsignal_{{time}}.log",
                level="DEBUG",
                rotation="10 MB",
                retention="7 days",
            )
    
    def initialize(self, mode: str = "hybrid") -> bool:
        """
        Initialize system components based on mode.
        
        Args:
            mode: Operating mode - 'camera', 'wifi', or 'hybrid'
            
        Returns:
            True if initialization successful
        """
        logger.info(f"Initializing WallSignal in '{mode}' mode")
        
        try:
            # Initialize synchronizer
            self.synchronizer = DataSynchronizer(
                max_offset_ms=self.config.fusion.max_offset_ms
            )
            
            # Initialize camera components
            if mode in ['camera', 'hybrid'] and self.config.camera.enabled:
                self._init_camera()
            
            # Initialize WiFi components
            if mode in ['wifi', 'hybrid'] and self.config.wifi.enabled:
                self._init_wifi()
            
            # Initialize fusion module
            if mode == 'hybrid' and self.config.fusion.enabled:
                self._init_fusion()
            
            # Initialize visualization
            if self.config.visualization.enabled:
                self._init_visualization()
            
            logger.info("System initialization complete")
            return True
            
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False
    
    def _init_camera(self):
        """Initialize camera and pose estimation components."""
        logger.info("Initializing camera components...")
        
        # Camera capture
        self.camera = CameraCapture(
            device_id=self.config.camera.device_id,
            resolution=self.config.camera.resolution,
            fps=self.config.camera.fps,
            flip_horizontal=self.config.camera.flip_horizontal,
        )
        
        # Pose estimator
        self.pose_estimator = PoseEstimator(
            model_name=self.config.camera.pose_model,
            device=self.config.device,
            confidence_threshold=self.config.camera.confidence_threshold,
            iou_threshold=self.config.camera.iou_threshold,
        )
        
        logger.info("Camera components initialized")
    
    def _init_wifi(self):
        """Initialize WiFi CSI components."""
        logger.info("Initializing WiFi components...")
        
        # CSI receiver
        self.csi_receiver = CSIReceiver(
            port=self.config.wifi.esp32_port,
            baud_rate=self.config.wifi.baud_rate,
            timeout=self.config.wifi.timeout,
        )
        
        # CSI processor
        self.csi_processor = CSIProcessor(
            subcarriers=self.config.wifi.subcarriers,
            sample_rate=self.config.wifi.sample_rate,
            window_size=self.config.wifi.window_size,
            use_amplitude=self.config.wifi.use_amplitude,
            use_phase=self.config.wifi.use_phase,
            apply_filter=self.config.wifi.apply_butterworth_filter,
            filter_params={
                'order': self.config.wifi.filter_order,
                'low': self.config.wifi.low_cutoff,
                'high': self.config.wifi.high_cutoff,
            }
        )
        
        # WiFi sensing model
        self.wifi_model = WiFiSensingModel(
            config=self.config.model,
            device=self.config.device,
        )
        
        logger.info("WiFi components initialized")
    
    def _init_fusion(self):
        """Initialize cross-modal fusion module."""
        logger.info("Initializing fusion module...")
        
        self.fusion = CrossModalFusion(
            config=self.config.fusion,
            model_config=self.config.model,
            device=self.config.device,
        )
        
        logger.info("Fusion module initialized")
    
    def _init_visualization(self):
        """Initialize visualization dashboard."""
        logger.info("Initializing visualization...")
        
        self.dashboard = Dashboard(
            config=self.config.visualization,
            window_size=(
                self.config.visualization.window_width,
                self.config.visualization.window_height,
            ),
        )
        
        logger.info("Visualization initialized")
    
    def start(self):
        """Start the processing pipeline."""
        if self.running:
            logger.warning("System already running")
            return
        
        logger.info("Starting WallSignal system...")
        self.running = True
        self.stats['start_time'] = time.time()
        
        # Start camera thread
        if self.camera is not None:
            self._camera_thread = threading.Thread(
                target=self._camera_loop,
                name="CameraThread",
                daemon=True,
            )
            self._camera_thread.start()
            logger.info("Camera thread started")
        
        # Start WiFi thread
        if self.csi_receiver is not None:
            self._wifi_thread = threading.Thread(
                target=self._wifi_loop,
                name="WiFiThread",
                daemon=True,
            )
            self._wifi_thread.start()
            logger.info("WiFi thread started")
        
        # Start processing thread
        self._processing_thread = threading.Thread(
            target=self._processing_loop,
            name="ProcessingThread",
            daemon=True,
        )
        self._processing_thread.start()
        logger.info("Processing thread started")
        
        logger.info("System started successfully")
    
    def stop(self):
        """Stop the processing pipeline."""
        if not self.running:
            return
        
        logger.info("Stopping WallSignal system...")
        self.running = False
        
        # Wait for threads to finish
        if self._camera_thread and self._camera_thread.is_alive():
            self._camera_thread.join(timeout=2.0)
        
        if self._wifi_thread and self._wifi_thread.is_alive():
            self._wifi_thread.join(timeout=2.0)
        
        if self._processing_thread and self._processing_thread.is_alive():
            self._processing_thread.join(timeout=2.0)
        
        # Clean up resources
        if self.camera:
            self.camera.release()
        
        if self.csi_receiver:
            self.csi_receiver.close()
        
        if self.dashboard:
            self.dashboard.close()
        
        logger.info("System stopped")
    
    def _camera_loop(self):
        """Camera capture and pose estimation loop."""
        fps_timer = time.time()
        frame_count = 0
        
        while self.running:
            try:
                # Capture frame
                ret, frame, timestamp = self.camera.read()
                
                if not ret:
                    continue
                
                # Run pose estimation
                poses, keypoints, confidences = self.pose_estimator.estimate(frame)
                
                # Classify activity from poses
                activity = self._classify_camera_activity(keypoints)
                
                # Calculate center position
                position = self._calculate_center_position(keypoints)
                
                # Create sensor data
                data = SensorData(
                    timestamp=timestamp,
                    frame=frame,
                    poses=poses,
                    pose_keypoints=keypoints,
                    pose_confidences=confidences,
                    camera_activity=activity,
                    camera_position=position,
                )
                
                # Queue for processing
                try:
                    self._camera_queue.put_nowait(data)
                except queue.Full:
                    self._camera_queue.get_nowait()
                    self._camera_queue.put_nowait(data)
                
                # Update FPS
                frame_count += 1
                if time.time() - fps_timer >= 1.0:
                    self.stats['camera_fps'] = frame_count
                    frame_count = 0
                    fps_timer = time.time()
                    
            except Exception as e:
                logger.error(f"Camera loop error: {e}")
    
    def _wifi_loop(self):
        """WiFi CSI reception and processing loop."""
        sample_timer = time.time()
        sample_count = 0
        
        while self.running:
            try:
                # Read CSI data from ESP32
                csi_data = self.csi_receiver.read()
                
                if csi_data is None:
                    continue
                
                timestamp = time.time()
                
                # Process CSI data
                amplitude, phase = self.csi_processor.process_sample(csi_data)
                
                # Check if we have a full window
                if self.csi_processor.has_window():
                    features = self.csi_processor.get_features()
                    
                    # Run WiFi sensing model
                    predictions = self.wifi_model.predict(features)
                    
                    # Create sensor data
                    data = SensorData(
                        timestamp=timestamp,
                        csi_amplitude=amplitude,
                        csi_phase=phase,
                        csi_features=features,
                        wifi_presence=predictions.get('presence'),
                        wifi_position=predictions.get('position'),
                        wifi_activity=predictions.get('activity'),
                    )
                    
                    # Queue for processing
                    try:
                        self._wifi_queue.put_nowait(data)
                    except queue.Full:
                        self._wifi_queue.get_nowait()
                        self._wifi_queue.put_nowait(data)
                
                # Update stats
                sample_count += 1
                if time.time() - sample_timer >= 1.0:
                    self.stats['wifi_fps'] = sample_count
                    sample_count = 0
                    sample_timer = time.time()
                    
            except Exception as e:
                logger.error(f"WiFi loop error: {e}")
    
    def _processing_loop(self):
        """Main processing and fusion loop."""
        fps_timer = time.time()
        frame_count = 0
        
        while self.running:
            try:
                # Get data from queues
                camera_data = None
                wifi_data = None
                
                try:
                    camera_data = self._camera_queue.get(timeout=0.01)
                except queue.Empty:
                    pass
                
                try:
                    wifi_data = self._wifi_queue.get(timeout=0.01)
                except queue.Empty:
                    pass
                
                if camera_data is None and wifi_data is None:
                    continue
                
                # Synchronize data
                if camera_data and wifi_data:
                    synced_data = self.synchronizer.synchronize(camera_data, wifi_data)
                else:
                    synced_data = camera_data or wifi_data
                
                # Run fusion if available
                if self.fusion and camera_data and wifi_data:
                    fusion_result = self.fusion.fuse(synced_data)
                    synced_data.fused_presence = fusion_result.get('presence')
                    synced_data.fused_position = fusion_result.get('position')
                    synced_data.fused_activity = fusion_result.get('activity')
                    synced_data.fused_skeleton = fusion_result.get('skeleton')
                
                # Update dashboard
                if self.dashboard:
                    self.dashboard.update(synced_data)
                
                # Notify callbacks
                for callback in self._frame_callbacks:
                    callback(synced_data)
                
                # Update stats
                self.stats['frames_processed'] += 1
                frame_count += 1
                
                if time.time() - fps_timer >= 1.0:
                    self.stats['processing_fps'] = frame_count
                    frame_count = 0
                    fps_timer = time.time()
                    
            except Exception as e:
                logger.error(f"Processing loop error: {e}")
    
    def _classify_camera_activity(self, keypoints: Optional[np.ndarray]) -> Optional[str]:
        """Classify activity from pose keypoints."""
        if keypoints is None or len(keypoints) == 0:
            return None
        
        # Simple heuristic-based activity classification
        # For a single person, analyze their pose
        kp = keypoints[0] if len(keypoints) > 0 else None
        if kp is None:
            return None
        
        # Check if keypoints are valid (have x, y coordinates)
        if len(kp) < 17:
            return "unknown"
        
        # Get key body part positions
        # COCO format: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
        left_hip = kp[11][:2] if len(kp) > 11 else None
        right_hip = kp[12][:2] if len(kp) > 12 else None
        left_knee = kp[13][:2] if len(kp) > 13 else None
        right_knee = kp[14][:2] if len(kp) > 14 else None
        left_ankle = kp[15][:2] if len(kp) > 15 else None
        right_ankle = kp[16][:2] if len(kp) > 16 else None
        
        if all(x is not None for x in [left_hip, right_hip, left_knee, right_knee]):
            # Calculate hip-knee angle to determine sitting vs standing
            hip_y = (left_hip[1] + right_hip[1]) / 2
            knee_y = (left_knee[1] + right_knee[1]) / 2
            
            # If knees are close to hip height, likely sitting
            if abs(hip_y - knee_y) < 50:
                return "sitting"
            else:
                return "standing"
        
        return "idle"
    
    def _calculate_center_position(self, keypoints: Optional[np.ndarray]) -> Optional[tuple]:
        """Calculate the center position of detected person."""
        if keypoints is None or len(keypoints) == 0:
            return None
        
        # Use hip center as body center
        kp = keypoints[0]
        if len(kp) > 12:
            left_hip = kp[11][:2]
            right_hip = kp[12][:2]
            center_x = (left_hip[0] + right_hip[0]) / 2
            center_y = (left_hip[1] + right_hip[1]) / 2
            return (center_x, center_y)
        
        return None
    
    def run(self):
        """Run the system with visualization (blocking)."""
        self.start()
        
        try:
            if self.dashboard:
                # Run dashboard event loop
                self.dashboard.run()
            else:
                # Just run in background
                while self.running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        finally:
            self.stop()
    
    def add_frame_callback(self, callback: Callable[[SensorData], None]):
        """Add callback for processed frames."""
        self._frame_callbacks.append(callback)
    
    def remove_frame_callback(self, callback: Callable):
        """Remove frame callback."""
        if callback in self._frame_callbacks:
            self._frame_callbacks.remove(callback)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        stats = self.stats.copy()
        if stats['start_time']:
            stats['uptime'] = time.time() - stats['start_time']
        return stats
