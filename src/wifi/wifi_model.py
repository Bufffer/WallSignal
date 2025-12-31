"""
WiFi CSI Deep Learning Models for Human Sensing.

Implements CNN-LSTM architecture for presence detection,
position estimation, and activity recognition from CSI data.
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. Install with: pip install torch")


if TORCH_AVAILABLE:
    
    class CSIFeatureExtractor(nn.Module):
        """
        CNN-based feature extractor for CSI data.
        
        Extracts spatial-frequency features from CSI amplitude/phase data.
        """
        
        def __init__(
            self,
            in_channels: int = 3,
            channels: List[int] = [64, 128, 256],
            kernel_sizes: List[int] = [3, 3, 3],
            dropout: float = 0.3,
        ):
            super().__init__()
            
            self.in_channels = in_channels
            self.out_channels = channels[-1]
            
            layers = []
            prev_channels = in_channels
            
            for i, (ch, ks) in enumerate(zip(channels, kernel_sizes)):
                # Conv block
                layers.append(nn.Conv2d(
                    prev_channels, ch, kernel_size=ks, padding=ks//2
                ))
                layers.append(nn.BatchNorm2d(ch))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                layers.append(nn.Dropout2d(p=dropout))
                prev_channels = ch
            
            self.conv = nn.Sequential(*layers)
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Forward pass.
            
            Args:
                x: Input tensor (batch, channels, time, freq)
                
            Returns:
                Feature tensor (batch, features)
            """
            x = self.conv(x)
            # Global average pooling
            x = F.adaptive_avg_pool2d(x, 1)
            x = x.view(x.size(0), -1)
            return x
    
    
    class TemporalEncoder(nn.Module):
        """
        LSTM-based temporal encoder for CSI sequences.
        
        Captures temporal dependencies in CSI variations.
        """
        
        def __init__(
            self,
            input_size: int = 256,
            hidden_size: int = 256,
            num_layers: int = 2,
            bidirectional: bool = True,
            dropout: float = 0.3,
        ):
            super().__init__()
            
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.bidirectional = bidirectional
            self.num_directions = 2 if bidirectional else 1
            
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout if num_layers > 1 else 0,
            )
            
            self.out_size = hidden_size * self.num_directions
            
        def forward(
            self,
            x: torch.Tensor,
            hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            """
            Forward pass.
            
            Args:
                x: Input tensor (batch, seq_len, features)
                hidden: Optional initial hidden state
                
            Returns:
                Tuple of (output, (hidden, cell))
            """
            output, (hidden, cell) = self.lstm(x, hidden)
            return output, (hidden, cell)
        
        def get_last_output(self, output: torch.Tensor) -> torch.Tensor:
            """Get last timestep output."""
            if self.bidirectional:
                # Concatenate forward and backward last outputs
                forward = output[:, -1, :self.hidden_size]
                backward = output[:, 0, self.hidden_size:]
                return torch.cat([forward, backward], dim=1)
            else:
                return output[:, -1, :]
    
    
    class PresenceHead(nn.Module):
        """Classification head for human presence detection."""
        
        def __init__(self, in_features: int, num_classes: int = 2):
            super().__init__()
            
            self.fc = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)
    
    
    class PositionHead(nn.Module):
        """Regression head for position heatmap estimation."""
        
        def __init__(
            self,
            in_features: int,
            grid_size: Tuple[int, int] = (8, 8),
        ):
            super().__init__()
            
            self.grid_size = grid_size
            out_size = grid_size[0] * grid_size[1]
            
            self.fc = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, out_size),
                nn.Sigmoid(),
            )
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc(x)
            return x.view(-1, *self.grid_size)
    
    
    class ActivityHead(nn.Module):
        """Classification head for activity recognition."""
        
        def __init__(self, in_features: int, num_classes: int = 4):
            super().__init__()
            
            self.fc = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)
    
    
    class WiFiSensingNetwork(nn.Module):
        """
        Complete WiFi CSI sensing network.
        
        Architecture:
        - CNN feature extractor for spatial-frequency features
        - LSTM encoder for temporal dependencies
        - Multiple output heads for different tasks
        """
        
        def __init__(
            self,
            in_channels: int = 3,
            cnn_channels: List[int] = [64, 128, 256],
            lstm_hidden: int = 256,
            lstm_layers: int = 2,
            bidirectional: bool = True,
            num_presence_classes: int = 2,
            num_activity_classes: int = 4,
            position_grid: Tuple[int, int] = (8, 8),
            dropout: float = 0.3,
        ):
            super().__init__()
            
            # Feature extractor
            self.feature_extractor = CSIFeatureExtractor(
                in_channels=in_channels,
                channels=cnn_channels,
                dropout=dropout,
            )
            
            # Temporal encoder
            self.temporal_encoder = TemporalEncoder(
                input_size=cnn_channels[-1],
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                bidirectional=bidirectional,
                dropout=dropout,
            )
            
            # Output heads
            encoder_out_size = self.temporal_encoder.out_size
            
            self.presence_head = PresenceHead(
                encoder_out_size, num_presence_classes
            )
            self.position_head = PositionHead(
                encoder_out_size, position_grid
            )
            self.activity_head = ActivityHead(
                encoder_out_size, num_activity_classes
            )
            
        def forward(
            self,
            x: torch.Tensor,
            return_features: bool = False,
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                x: Input tensor (batch, seq_len, channels, time, freq)
                   or (batch, channels, time, freq) for single frame
                return_features: Return intermediate features
                
            Returns:
                Dictionary of predictions
            """
            batch_size = x.size(0)
            
            # Handle sequence input
            if x.dim() == 5:
                seq_len = x.size(1)
                # Process each frame through CNN
                x = x.view(-1, *x.shape[2:])
                features = self.feature_extractor(x)
                features = features.view(batch_size, seq_len, -1)
                
                # Temporal encoding
                temporal_out, _ = self.temporal_encoder(features)
                encoded = self.temporal_encoder.get_last_output(temporal_out)
            else:
                # Single frame
                features = self.feature_extractor(x)
                encoded = features
            
            # Output heads
            presence_logits = self.presence_head(encoded)
            position_heatmap = self.position_head(encoded)
            activity_logits = self.activity_head(encoded)
            
            outputs = {
                'presence_logits': presence_logits,
                'presence_prob': F.softmax(presence_logits, dim=1)[:, 1],
                'position_heatmap': position_heatmap,
                'activity_logits': activity_logits,
                'activity_prob': F.softmax(activity_logits, dim=1),
            }
            
            if return_features:
                outputs['features'] = encoded
            
            return outputs


class WiFiSensingModel:
    """
    High-level wrapper for WiFi sensing neural network.
    
    Handles:
    - Model loading/saving
    - Inference
    - Device management
    """
    
    def __init__(
        self,
        config=None,
        device: str = "cuda",
        model_path: Optional[str] = None,
    ):
        """
        Initialize WiFi sensing model.
        
        Args:
            config: Model configuration
            device: Device to run on ('cuda', 'cpu', 'mps')
            model_path: Path to pretrained weights
        """
        self.config = config
        self.device_name = device
        self.model_path = model_path
        
        self.model: Optional[nn.Module] = None
        self.device: Optional[torch.device] = None
        
        # Activity labels
        self.activity_labels = ['standing', 'sitting', 'walking', 'idle']
        
        if TORCH_AVAILABLE:
            self._init_model()
    
    def _init_model(self):
        """Initialize the neural network."""
        # Select device
        if self.device_name == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif self.device_name == "mps" and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        
        logger.info(f"Using device: {self.device}")
        
        # Build model
        if self.config:
            self.model = WiFiSensingNetwork(
                in_channels=3,  # amp, phase, doppler
                cnn_channels=self.config.cnn_channels,
                lstm_hidden=self.config.lstm_hidden_size,
                lstm_layers=self.config.lstm_num_layers,
                bidirectional=self.config.lstm_bidirectional,
                num_presence_classes=self.config.presence_classes,
                num_activity_classes=self.config.activity_classes,
                position_grid=self.config.position_grid_size,
                dropout=self.config.cnn_dropout,
            )
        else:
            # Default configuration
            self.model = WiFiSensingNetwork()
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Load weights if provided
        if self.model_path:
            self.load_weights(self.model_path)
        
        logger.info("WiFi sensing model initialized")
    
    def load_weights(self, path: str):
        """Load model weights from file."""
        try:
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            logger.info(f"Loaded weights from {path}")
        except Exception as e:
            logger.error(f"Failed to load weights: {e}")
    
    def save_weights(self, path: str):
        """Save model weights to file."""
        torch.save(self.model.state_dict(), path)
        logger.info(f"Saved weights to {path}")
    
    @torch.no_grad()
    def predict(
        self,
        features: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Run inference on CSI features.
        
        Args:
            features: Feature array from CSIProcessor
                     Shape: (channels, time, freq) or (batch, channels, time, freq)
                     
        Returns:
            Dictionary of predictions
        """
        if not TORCH_AVAILABLE or self.model is None:
            return self._fallback_predict(features)
        
        # Prepare input
        if features.ndim == 3:
            features = features[np.newaxis, ...]
        
        x = torch.from_numpy(features).float().to(self.device)
        
        # Run model
        outputs = self.model(x)
        
        # Extract predictions
        presence_prob = outputs['presence_prob'][0].cpu().numpy()
        position_heatmap = outputs['position_heatmap'][0].cpu().numpy()
        activity_probs = outputs['activity_prob'][0].cpu().numpy()
        
        activity_idx = np.argmax(activity_probs)
        activity_label = self.activity_labels[activity_idx]
        
        return {
            'presence': float(presence_prob),
            'position': position_heatmap,
            'activity': activity_label,
            'activity_probs': {
                label: float(prob)
                for label, prob in zip(self.activity_labels, activity_probs)
            },
        }
    
    def _fallback_predict(self, features: np.ndarray) -> Dict[str, Any]:
        """Fallback prediction without PyTorch."""
        # Simple statistical analysis
        variance = np.var(features)
        
        # Presence detection based on variance
        presence = min(variance / 10.0, 1.0)
        
        # Simple position estimation
        if features.ndim >= 3:
            amp = features[0] if features.shape[0] >= 1 else features
            position = np.var(amp, axis=0)
            position = position / (position.max() + 1e-6)
            # Resize to 8x8
            from scipy.ndimage import zoom
            h, w = position.shape
            position = zoom(position, (8/h, 8/w), order=1)
        else:
            position = np.random.rand(8, 8) * 0.1
        
        return {
            'presence': float(presence),
            'position': position[:8, :8],
            'activity': 'idle',
            'activity_probs': {
                'standing': 0.25,
                'sitting': 0.25,
                'walking': 0.25,
                'idle': 0.25,
            },
        }
    
    def set_training_mode(self, training: bool):
        """Set model training mode."""
        if self.model:
            self.model.train(training)
    
    def get_model(self) -> Optional[nn.Module]:
        """Get underlying PyTorch model."""
        return self.model
