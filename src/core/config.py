"""
Configuration management for WallSignal system.
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from loguru import logger


@dataclass
class CameraConfig:
    """Camera capture configuration."""
    enabled: bool = True
    device_id: int = 0
    resolution: Tuple[int, int] = (1280, 720)
    fps: int = 30
    flip_horizontal: bool = False
    
    # Pose estimation
    pose_model: str = "yolov8m-pose"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    max_detections: int = 10
    track_persons: bool = True


@dataclass
class WiFiConfig:
    """WiFi CSI configuration."""
    enabled: bool = True
    
    # ESP32 connection
    esp32_port: str = "COM3"
    baud_rate: int = 921600
    timeout: float = 1.0
    
    # CSI parameters
    subcarriers: int = 52
    sample_rate: int = 100
    window_size: int = 100
    stride: int = 10
    
    # Preprocessing
    remove_null_subcarriers: bool = True
    apply_butterworth_filter: bool = True
    filter_order: int = 4
    low_cutoff: float = 0.5
    high_cutoff: float = 20.0
    normalize: bool = True
    
    # Features
    use_amplitude: bool = True
    use_phase: bool = True
    use_doppler: bool = True


@dataclass
class ModelConfig:
    """Neural network model configuration."""
    # WiFi model architecture
    architecture: str = "cnn_lstm"
    
    # CNN settings
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    cnn_kernel_sizes: List[int] = field(default_factory=lambda: [3, 3, 3])
    cnn_dropout: float = 0.3
    
    # LSTM settings
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    lstm_bidirectional: bool = True
    lstm_dropout: float = 0.3
    
    # Output heads
    presence_classes: int = 2
    position_grid_size: Tuple[int, int] = (8, 8)
    activity_classes: int = 4


@dataclass
class FusionConfig:
    """Cross-modal fusion configuration."""
    enabled: bool = True
    strategy: str = "teacher_student"
    
    # Teacher-Student
    temperature: float = 3.0
    alpha: float = 0.5
    
    # Feature fusion
    attention_heads: int = 8
    fusion_dim: int = 512
    
    # Temporal alignment
    max_offset_ms: int = 100
    sync_method: str = "timestamp"


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 100
    batch_size: int = 32
    num_workers: int = 4
    
    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    
    # Scheduler
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 0.00001
    
    # Loss weights
    presence_weight: float = 1.0
    position_weight: float = 1.0
    activity_weight: float = 0.5
    consistency_weight: float = 0.5
    distillation_weight: float = 0.3


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    enabled: bool = True
    window_width: int = 1600
    window_height: int = 900
    fullscreen: bool = False
    
    # Camera view
    show_skeleton: bool = True
    show_keypoints: bool = True
    show_confidence: bool = True
    skeleton_color: Tuple[int, int, int] = (0, 255, 0)
    keypoint_color: Tuple[int, int, int] = (255, 0, 0)
    line_thickness: int = 2
    point_radius: int = 5
    
    # WiFi heatmap
    colormap: str = "jet"
    heatmap_opacity: float = 0.7
    
    # Metrics
    show_fps: bool = True
    show_presence: bool = True
    show_activity: bool = True


@dataclass
class Config:
    """Main configuration container."""
    # System
    name: str = "WallSignal"
    version: str = "1.0.0"
    device: str = "cuda"
    seed: int = 42
    log_level: str = "INFO"
    
    # Sub-configurations
    camera: CameraConfig = field(default_factory=CameraConfig)
    wifi: WiFiConfig = field(default_factory=WiFiConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # Paths
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return cls()
        
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        return cls._from_dict(yaml_config)
    
    @classmethod
    def _from_dict(cls, d: Dict[str, Any]) -> "Config":
        """Create config from dictionary."""
        config = cls()
        
        # System settings
        if 'system' in d:
            sys = d['system']
            config.name = sys.get('name', config.name)
            config.version = sys.get('version', config.version)
            config.device = sys.get('device', config.device)
            config.seed = sys.get('seed', config.seed)
            config.log_level = sys.get('log_level', config.log_level)
        
        # Camera settings
        if 'camera' in d:
            cam = d['camera']
            config.camera = CameraConfig(
                enabled=cam.get('enabled', True),
                device_id=cam.get('device_id', 0),
                resolution=tuple(cam.get('resolution', {}).values()) if isinstance(cam.get('resolution'), dict) else (1280, 720),
                fps=cam.get('fps', 30),
                flip_horizontal=cam.get('flip_horizontal', False),
                pose_model=cam.get('pose', {}).get('model', 'yolov8m-pose'),
                confidence_threshold=cam.get('pose', {}).get('confidence_threshold', 0.5),
                iou_threshold=cam.get('pose', {}).get('iou_threshold', 0.45),
                max_detections=cam.get('pose', {}).get('max_detections', 10),
                track_persons=cam.get('pose', {}).get('track_persons', True),
            )
        
        # WiFi settings
        if 'wifi' in d:
            wifi = d['wifi']
            esp32 = wifi.get('esp32', {})
            csi = wifi.get('csi', {})
            prep = wifi.get('preprocessing', {})
            feat = wifi.get('features', {})
            
            config.wifi = WiFiConfig(
                enabled=wifi.get('enabled', True),
                esp32_port=esp32.get('port', 'COM3'),
                baud_rate=esp32.get('baud_rate', 921600),
                timeout=esp32.get('timeout', 1.0),
                subcarriers=csi.get('subcarriers', 52),
                sample_rate=csi.get('sample_rate', 100),
                window_size=csi.get('window_size', 100),
                stride=csi.get('stride', 10),
                remove_null_subcarriers=prep.get('remove_null_subcarriers', True),
                apply_butterworth_filter=prep.get('apply_butterworth_filter', True),
                filter_order=prep.get('filter_order', 4),
                low_cutoff=prep.get('low_cutoff', 0.5),
                high_cutoff=prep.get('high_cutoff', 20.0),
                normalize=prep.get('normalize', True),
                use_amplitude=feat.get('use_amplitude', True),
                use_phase=feat.get('use_phase', True),
                use_doppler=feat.get('use_doppler', True),
            )
        
        # Model settings
        if 'wifi_model' in d:
            model = d['wifi_model']
            cnn = model.get('cnn', {})
            lstm = model.get('lstm', {})
            heads = model.get('heads', {})
            
            config.model = ModelConfig(
                architecture=model.get('architecture', 'cnn_lstm'),
                cnn_channels=cnn.get('channels', [64, 128, 256]),
                cnn_kernel_sizes=cnn.get('kernel_sizes', [3, 3, 3]),
                cnn_dropout=cnn.get('dropout', 0.3),
                lstm_hidden_size=lstm.get('hidden_size', 256),
                lstm_num_layers=lstm.get('num_layers', 2),
                lstm_bidirectional=lstm.get('bidirectional', True),
                lstm_dropout=lstm.get('dropout', 0.3),
                presence_classes=heads.get('presence', {}).get('num_classes', 2),
                position_grid_size=tuple(heads.get('position', {}).get('grid_size', [8, 8])),
                activity_classes=heads.get('activity', {}).get('num_classes', 4),
            )
        
        # Fusion settings
        if 'fusion' in d:
            fusion = d['fusion']
            ts = fusion.get('teacher_student', {})
            ff = fusion.get('feature_fusion', {})
            temp = fusion.get('temporal', {})
            
            config.fusion = FusionConfig(
                enabled=fusion.get('enabled', True),
                strategy=fusion.get('strategy', 'teacher_student'),
                temperature=ts.get('temperature', 3.0),
                alpha=ts.get('alpha', 0.5),
                attention_heads=ff.get('attention_heads', 8),
                fusion_dim=ff.get('fusion_dim', 512),
                max_offset_ms=temp.get('max_offset_ms', 100),
                sync_method=temp.get('sync_method', 'timestamp'),
            )
        
        # Training settings
        if 'training' in d:
            train = d['training']
            opt = train.get('optimizer', {})
            sched = train.get('scheduler', {})
            losses = train.get('losses', {})
            
            config.training = TrainingConfig(
                epochs=train.get('epochs', 100),
                batch_size=train.get('batch_size', 32),
                num_workers=train.get('num_workers', 4),
                optimizer=opt.get('name', 'adamw'),
                learning_rate=opt.get('lr', 0.001),
                weight_decay=opt.get('weight_decay', 0.01),
                scheduler=sched.get('name', 'cosine'),
                warmup_epochs=sched.get('warmup_epochs', 5),
                min_lr=sched.get('min_lr', 0.00001),
                presence_weight=losses.get('presence_weight', 1.0),
                position_weight=losses.get('position_weight', 1.0),
                activity_weight=losses.get('activity_weight', 0.5),
                consistency_weight=losses.get('consistency_weight', 0.5),
                distillation_weight=losses.get('distillation_weight', 0.3),
            )
        
        # Visualization settings
        if 'visualization' in d:
            viz = d['visualization']
            win = viz.get('window', {})
            cam_view = viz.get('views', {}).get('camera', {})
            wifi_view = viz.get('views', {}).get('wifi_heatmap', {})
            metrics = viz.get('views', {}).get('metrics', {})
            
            config.visualization = VisualizationConfig(
                enabled=viz.get('enabled', True),
                window_width=win.get('width', 1600),
                window_height=win.get('height', 900),
                fullscreen=win.get('fullscreen', False),
                show_skeleton=cam_view.get('show_skeleton', True),
                show_keypoints=cam_view.get('show_keypoints', True),
                show_confidence=cam_view.get('show_confidence', True),
                skeleton_color=tuple(cam_view.get('skeleton_color', [0, 255, 0])),
                keypoint_color=tuple(cam_view.get('keypoint_color', [255, 0, 0])),
                line_thickness=cam_view.get('line_thickness', 2),
                point_radius=cam_view.get('point_radius', 5),
                colormap=wifi_view.get('colormap', 'jet'),
                heatmap_opacity=wifi_view.get('opacity', 0.7),
                show_fps=metrics.get('show_fps', True),
                show_presence=metrics.get('show_presence', True),
                show_activity=metrics.get('show_activity', True),
            )
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        import dataclasses
        
        def _to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
            elif isinstance(obj, (list, tuple)):
                return [_to_dict(v) for v in obj]
            return obj
        
        return _to_dict(self)
    
    def save(self, path: str):
        """Save configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
        
        logger.info(f"Configuration saved to {path}")


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or return defaults."""
    if config_path is None:
        # Try default locations
        default_paths = [
            "configs/default_config.yaml",
            "config.yaml",
            "../configs/default_config.yaml",
        ]
        for path in default_paths:
            if Path(path).exists():
                config_path = path
                break
    
    if config_path and Path(config_path).exists():
        logger.info(f"Loading configuration from {config_path}")
        return Config.from_yaml(config_path)
    
    logger.info("Using default configuration")
    return Config()
