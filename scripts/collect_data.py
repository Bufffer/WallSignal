#!/usr/bin/env python3
"""
Data collection script for WallSignal.

Collects synchronized camera and WiFi CSI data for training.
"""

import os
import sys
import time
import argparse
import json
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import h5py
from loguru import logger

from src.core.config import load_config
from src.camera.capture import CameraCapture
from src.camera.pose_estimator import PoseEstimator
from src.wifi.csi_receiver import CSIReceiver, CSISimulator
from src.wifi.csi_processor import CSIProcessor


def parse_args():
    parser = argparse.ArgumentParser(description="Collect training data for WallSignal")
    
    parser.add_argument(
        '--scenario',
        type=str,
        choices=['los', 'nlos', 'through_wall', 'empty', 'walking', 'sitting'],
        default='los',
        help='Data collection scenario'
    )
    
    parser.add_argument(
        '--duration',
        type=int,
        default=60,
        help='Recording duration in seconds'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/collected',
        help='Output directory'
    )
    
    parser.add_argument(
        '--esp32-port',
        type=str,
        default=None,
        help='ESP32 serial port'
    )
    
    parser.add_argument(
        '--simulate-wifi',
        action='store_true',
        help='Use simulated WiFi data'
    )
    
    parser.add_argument(
        '--camera-only',
        action='store_true',
        help='Collect camera data only'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Configuration file path'
    )
    
    return parser.parse_args()


class DataCollector:
    """Collects and saves synchronized multimodal data."""
    
    def __init__(
        self,
        config,
        output_dir: str,
        scenario: str,
        use_camera: bool = True,
        use_wifi: bool = True,
        simulate_wifi: bool = False,
    ):
        self.config = config
        self.output_dir = Path(output_dir)
        self.scenario = scenario
        self.use_camera = use_camera
        self.use_wifi = use_wifi
        self.simulate_wifi = simulate_wifi
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Components
        self.camera = None
        self.pose_estimator = None
        self.csi_receiver = None
        self.csi_processor = None
        
        # Data buffers
        self.camera_data = []
        self.pose_data = []
        self.csi_data = []
        self.timestamps = []
        
        # Statistics
        self.frame_count = 0
        self.csi_count = 0
    
    def setup(self):
        """Initialize data collection components."""
        logger.info("Setting up data collector...")
        
        # Camera
        if self.use_camera:
            self.camera = CameraCapture(
                device_id=self.config.camera.device_id,
                resolution=self.config.camera.resolution,
                fps=self.config.camera.fps,
            )
            
            self.pose_estimator = PoseEstimator(
                model_name=self.config.camera.pose_model,
                device=self.config.device,
            )
        
        # WiFi
        if self.use_wifi:
            if self.simulate_wifi:
                self.csi_receiver = CSISimulator(
                    subcarriers=self.config.wifi.subcarriers,
                    sample_rate=self.config.wifi.sample_rate,
                )
                self.csi_receiver.start(
                    scenario='walking' if 'walk' in self.scenario else 'presence'
                )
            else:
                self.csi_receiver = CSIReceiver(
                    port=self.config.wifi.esp32_port,
                    baud_rate=self.config.wifi.baud_rate,
                )
                self.csi_receiver.connect()
                self.csi_receiver.start()
            
            self.csi_processor = CSIProcessor(
                subcarriers=self.config.wifi.subcarriers,
                sample_rate=self.config.wifi.sample_rate,
                window_size=self.config.wifi.window_size,
            )
        
        logger.info("Data collector setup complete")
    
    def collect(self, duration: int, preview: bool = True):
        """
        Collect data for specified duration.
        
        Args:
            duration: Collection duration in seconds
            preview: Show preview window
        """
        import cv2
        
        logger.info(f"Starting data collection for {duration} seconds...")
        logger.info(f"Scenario: {self.scenario}")
        
        start_time = time.time()
        
        while time.time() - start_time < duration:
            timestamp = time.time()
            
            # Collect camera data
            if self.use_camera:
                ret, frame, cam_ts = self.camera.read()
                
                if ret:
                    # Run pose estimation
                    poses, keypoints, confidences = self.pose_estimator.estimate(frame)
                    
                    # Store data
                    self.camera_data.append({
                        'timestamp': cam_ts,
                        'frame_shape': frame.shape,
                    })
                    
                    if keypoints is not None:
                        self.pose_data.append({
                            'timestamp': cam_ts,
                            'keypoints': keypoints.tolist(),
                            'confidences': confidences.tolist() if confidences is not None else None,
                        })
                    
                    self.timestamps.append(cam_ts)
                    self.frame_count += 1
                    
                    # Preview
                    if preview:
                        if keypoints is not None:
                            frame = self.pose_estimator.get_annotated_frame(
                                frame, poses
                            )
                        
                        # Add info overlay
                        elapsed = time.time() - start_time
                        remaining = duration - elapsed
                        
                        cv2.putText(
                            frame,
                            f"Recording: {self.scenario} | {remaining:.1f}s remaining",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                        )
                        cv2.putText(
                            frame,
                            f"Frames: {self.frame_count} | CSI: {self.csi_count}",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                        )
                        
                        cv2.imshow("Data Collection", frame)
                        
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            logger.info("Collection stopped by user")
                            break
            
            # Collect CSI data
            if self.use_wifi:
                csi_frame = self.csi_receiver.read()
                
                if csi_frame is not None:
                    # Process CSI
                    self.csi_processor.process_sample(csi_frame)
                    
                    self.csi_data.append({
                        'timestamp': csi_frame.timestamp,
                        'amplitude': csi_frame.amplitude.tolist(),
                        'phase': csi_frame.phase.tolist(),
                        'rssi': csi_frame.rssi,
                    })
                    
                    self.csi_count += 1
        
        if preview:
            cv2.destroyAllWindows()
        
        logger.info(f"Collection complete. Frames: {self.frame_count}, CSI: {self.csi_count}")
    
    def save(self, format: str = 'hdf5'):
        """Save collected data to file."""
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.scenario}_{timestamp_str}"
        
        if format == 'hdf5':
            self._save_hdf5(filename)
        elif format == 'json':
            self._save_json(filename)
        else:
            self._save_npz(filename)
    
    def _save_hdf5(self, filename: str):
        """Save data in HDF5 format."""
        filepath = self.output_dir / f"{filename}.h5"
        
        with h5py.File(filepath, 'w') as f:
            # Metadata
            f.attrs['scenario'] = self.scenario
            f.attrs['timestamp'] = datetime.now().isoformat()
            f.attrs['frame_count'] = self.frame_count
            f.attrs['csi_count'] = self.csi_count
            
            # Pose data
            if self.pose_data:
                pose_group = f.create_group('poses')
                
                timestamps = np.array([p['timestamp'] for p in self.pose_data])
                pose_group.create_dataset('timestamps', data=timestamps)
                
                # Stack keypoints
                keypoints_list = [np.array(p['keypoints']) for p in self.pose_data if p['keypoints']]
                if keypoints_list:
                    # Pad to same shape
                    max_persons = max(k.shape[0] for k in keypoints_list)
                    padded = []
                    for k in keypoints_list:
                        if k.shape[0] < max_persons:
                            pad = np.zeros((max_persons - k.shape[0], *k.shape[1:]))
                            k = np.concatenate([k, pad], axis=0)
                        padded.append(k)
                    
                    keypoints_array = np.stack(padded)
                    pose_group.create_dataset('keypoints', data=keypoints_array)
            
            # CSI data
            if self.csi_data:
                csi_group = f.create_group('csi')
                
                timestamps = np.array([c['timestamp'] for c in self.csi_data])
                csi_group.create_dataset('timestamps', data=timestamps)
                
                amplitudes = np.array([c['amplitude'] for c in self.csi_data])
                phases = np.array([c['phase'] for c in self.csi_data])
                rssi = np.array([c['rssi'] for c in self.csi_data])
                
                csi_group.create_dataset('amplitude', data=amplitudes)
                csi_group.create_dataset('phase', data=phases)
                csi_group.create_dataset('rssi', data=rssi)
        
        logger.info(f"Data saved to {filepath}")
    
    def _save_json(self, filename: str):
        """Save data in JSON format."""
        filepath = self.output_dir / f"{filename}.json"
        
        data = {
            'metadata': {
                'scenario': self.scenario,
                'timestamp': datetime.now().isoformat(),
                'frame_count': self.frame_count,
                'csi_count': self.csi_count,
            },
            'poses': self.pose_data,
            'csi': self.csi_data,
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f)
        
        logger.info(f"Data saved to {filepath}")
    
    def _save_npz(self, filename: str):
        """Save data in NPZ format."""
        filepath = self.output_dir / f"{filename}.npz"
        
        save_dict = {
            'scenario': self.scenario,
        }
        
        if self.pose_data:
            save_dict['pose_timestamps'] = np.array([p['timestamp'] for p in self.pose_data])
        
        if self.csi_data:
            save_dict['csi_timestamps'] = np.array([c['timestamp'] for c in self.csi_data])
            save_dict['csi_amplitude'] = np.array([c['amplitude'] for c in self.csi_data])
            save_dict['csi_phase'] = np.array([c['phase'] for c in self.csi_data])
        
        np.savez_compressed(filepath, **save_dict)
        logger.info(f"Data saved to {filepath}")
    
    def cleanup(self):
        """Clean up resources."""
        if self.camera:
            self.camera.release()
        
        if self.csi_receiver:
            self.csi_receiver.close()
        
        logger.info("Cleanup complete")


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    if args.esp32_port:
        config.wifi.esp32_port = args.esp32_port
    
    # Create collector
    collector = DataCollector(
        config=config,
        output_dir=args.output_dir,
        scenario=args.scenario,
        use_camera=True,
        use_wifi=not args.camera_only,
        simulate_wifi=args.simulate_wifi,
    )
    
    try:
        collector.setup()
        collector.collect(duration=args.duration, preview=True)
        collector.save(format='hdf5')
    finally:
        collector.cleanup()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
