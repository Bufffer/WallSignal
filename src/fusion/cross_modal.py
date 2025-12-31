"""
Cross-Modal Fusion Module.

Combines camera vision and WiFi CSI modalities for enhanced
human sensing, especially in through-wall scenarios.
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class FusionResult:
    """Container for fusion results."""
    presence: float
    position: np.ndarray
    activity: str
    skeleton: Optional[np.ndarray]
    confidence: float
    source: str  # 'camera', 'wifi', 'fused'


if TORCH_AVAILABLE:
    
    class AttentionFusion(nn.Module):
        """
        Attention-based feature fusion module.
        
        Uses cross-attention to combine camera and WiFi features.
        """
        
        def __init__(
            self,
            camera_dim: int = 256,
            wifi_dim: int = 512,
            hidden_dim: int = 512,
            num_heads: int = 8,
            dropout: float = 0.1,
        ):
            super().__init__()
            
            self.hidden_dim = hidden_dim
            
            # Project to common dimension
            self.camera_proj = nn.Linear(camera_dim, hidden_dim)
            self.wifi_proj = nn.Linear(wifi_dim, hidden_dim)
            
            # Cross-attention layers
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            
            # Fusion MLP
            self.fusion_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            
            # Layer norms
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
        
        def forward(
            self,
            camera_features: torch.Tensor,
            wifi_features: torch.Tensor,
        ) -> torch.Tensor:
            """
            Forward pass.
            
            Args:
                camera_features: Camera features (batch, camera_dim)
                wifi_features: WiFi features (batch, wifi_dim)
                
            Returns:
                Fused features (batch, hidden_dim)
            """
            # Project to common space
            camera_proj = self.camera_proj(camera_features).unsqueeze(1)
            wifi_proj = self.wifi_proj(wifi_features).unsqueeze(1)
            
            # Cross-attention: WiFi queries camera
            wifi_attended, _ = self.cross_attn(
                wifi_proj, camera_proj, camera_proj
            )
            wifi_attended = self.norm1(wifi_proj + wifi_attended)
            
            # Concatenate and fuse
            combined = torch.cat([
                camera_proj.squeeze(1),
                wifi_attended.squeeze(1),
            ], dim=1)
            
            fused = self.fusion_mlp(combined)
            fused = self.norm2(fused)
            
            return fused
    
    
    class GatedFusion(nn.Module):
        """
        Gated fusion for adaptive modality weighting.
        
        Learns to weight modalities based on their reliability.
        """
        
        def __init__(
            self,
            camera_dim: int = 256,
            wifi_dim: int = 512,
            hidden_dim: int = 512,
        ):
            super().__init__()
            
            self.hidden_dim = hidden_dim
            
            # Modality projections
            self.camera_proj = nn.Linear(camera_dim, hidden_dim)
            self.wifi_proj = nn.Linear(wifi_dim, hidden_dim)
            
            # Gate networks
            self.camera_gate = nn.Sequential(
                nn.Linear(camera_dim + wifi_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid(),
            )
            
            # Fusion layer
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        
        def forward(
            self,
            camera_features: Optional[torch.Tensor],
            wifi_features: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass with optional modalities.
            
            Args:
                camera_features: Camera features or None
                wifi_features: WiFi features or None
                
            Returns:
                Tuple of (fused_features, gate_weights)
            """
            if camera_features is None and wifi_features is None:
                raise ValueError("At least one modality required")
            
            batch_size = (camera_features if camera_features is not None 
                         else wifi_features).size(0)
            device = (camera_features if camera_features is not None 
                     else wifi_features).device
            
            # Handle single modality
            if camera_features is None:
                wifi_proj = self.wifi_proj(wifi_features)
                return self.fusion(wifi_proj), torch.zeros(batch_size, 1, device=device)
            
            if wifi_features is None:
                camera_proj = self.camera_proj(camera_features)
                return self.fusion(camera_proj), torch.ones(batch_size, 1, device=device)
            
            # Both modalities available
            camera_proj = self.camera_proj(camera_features)
            wifi_proj = self.wifi_proj(wifi_features)
            
            # Compute gate
            combined = torch.cat([camera_features, wifi_features], dim=1)
            gate = self.camera_gate(combined)
            
            # Weighted fusion
            fused = gate * camera_proj + (1 - gate) * wifi_proj
            fused = self.fusion(fused)
            
            return fused, gate


class CrossModalFusion:
    """
    High-level cross-modal fusion manager.
    
    Handles:
    - Modality availability management
    - Feature alignment
    - Fusion strategy selection
    - Graceful degradation
    """
    
    def __init__(
        self,
        config=None,
        model_config=None,
        device: str = "cuda",
    ):
        """
        Initialize cross-modal fusion.
        
        Args:
            config: Fusion configuration
            model_config: Model configuration
            device: Computation device
        """
        self.config = config
        self.model_config = model_config
        self.device_name = device
        
        self.fusion_network: Optional[nn.Module] = None
        self.device: Optional[torch.device] = None
        
        # State
        self._camera_available = True
        self._wifi_available = True
        self._last_camera_skeleton: Optional[np.ndarray] = None
        self._camera_confidence_history: List[float] = []
        self._wifi_confidence_history: List[float] = []
        
        if TORCH_AVAILABLE:
            self._init_fusion_network()
    
    def _init_fusion_network(self):
        """Initialize fusion neural network."""
        # Select device
        if self.device_name == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif self.device_name == "mps" and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        
        # Build fusion network
        strategy = self.config.strategy if self.config else "attention"
        
        if strategy == "attention":
            self.fusion_network = AttentionFusion(
                camera_dim=256,
                wifi_dim=512,
                hidden_dim=self.config.fusion_dim if self.config else 512,
                num_heads=self.config.attention_heads if self.config else 8,
            )
        else:
            self.fusion_network = GatedFusion(
                camera_dim=256,
                wifi_dim=512,
                hidden_dim=self.config.fusion_dim if self.config else 512,
            )
        
        self.fusion_network = self.fusion_network.to(self.device)
        self.fusion_network.eval()
        
        logger.info("Cross-modal fusion network initialized")
    
    def fuse(self, sensor_data) -> Dict[str, Any]:
        """
        Fuse multimodal sensor data.
        
        Args:
            sensor_data: SensorData object with camera and WiFi data
            
        Returns:
            Dictionary of fused predictions
        """
        result = {}
        
        # Check modality availability
        has_camera = (sensor_data.pose_keypoints is not None and 
                      len(sensor_data.pose_keypoints) > 0)
        has_wifi = sensor_data.wifi_presence is not None
        
        self._camera_available = has_camera
        self._wifi_available = has_wifi
        
        # Update skeleton history for WiFi-based skeleton estimation
        if has_camera:
            self._last_camera_skeleton = sensor_data.pose_keypoints
        
        # Fuse presence
        result['presence'] = self._fuse_presence(
            sensor_data.wifi_presence if has_wifi else None,
            has_camera,
        )
        
        # Fuse position
        result['position'] = self._fuse_position(
            sensor_data.camera_position if has_camera else None,
            sensor_data.wifi_position if has_wifi else None,
        )
        
        # Fuse activity
        result['activity'] = self._fuse_activity(
            sensor_data.camera_activity if has_camera else None,
            sensor_data.wifi_activity if has_wifi else None,
        )
        
        # Estimate skeleton (use camera if available, else estimate from WiFi)
        result['skeleton'] = self._estimate_skeleton(
            sensor_data.pose_keypoints if has_camera else None,
            sensor_data.wifi_position if has_wifi else None,
            result['activity'],
        )
        
        return result
    
    def _fuse_presence(
        self,
        wifi_presence: Optional[float],
        camera_detected: bool,
    ) -> float:
        """Fuse presence detection from both modalities."""
        
        if camera_detected and wifi_presence is not None:
            # Both available - weighted combination
            camera_conf = 0.8  # Camera is more reliable for presence
            wifi_conf = 0.6
            
            camera_presence = 1.0
            total = camera_conf + wifi_conf
            
            fused = (camera_conf * camera_presence + wifi_conf * wifi_presence) / total
            return float(fused)
        
        elif camera_detected:
            return 1.0
        
        elif wifi_presence is not None:
            return float(wifi_presence)
        
        return 0.0
    
    def _fuse_position(
        self,
        camera_position: Optional[Tuple[float, float]],
        wifi_position: Optional[np.ndarray],
    ) -> np.ndarray:
        """Fuse position estimates from both modalities."""
        
        grid_size = (8, 8)
        
        if camera_position is not None and wifi_position is not None:
            # Create camera position heatmap
            camera_heatmap = np.zeros(grid_size)
            
            # Normalize camera position to grid
            # Assuming camera resolution 1280x720
            grid_x = int(camera_position[0] / 1280 * (grid_size[1] - 1))
            grid_y = int(camera_position[1] / 720 * (grid_size[0] - 1))
            
            grid_x = np.clip(grid_x, 0, grid_size[1] - 1)
            grid_y = np.clip(grid_y, 0, grid_size[0] - 1)
            
            camera_heatmap[grid_y, grid_x] = 1.0
            
            # Apply Gaussian blur for soft position
            from scipy.ndimage import gaussian_filter
            camera_heatmap = gaussian_filter(camera_heatmap, sigma=1.0)
            camera_heatmap = camera_heatmap / (camera_heatmap.max() + 1e-6)
            
            # Weighted fusion
            alpha = 0.7  # Camera weight
            fused = alpha * camera_heatmap + (1 - alpha) * wifi_position
            fused = fused / (fused.max() + 1e-6)
            
            return fused
        
        elif camera_position is not None:
            heatmap = np.zeros(grid_size)
            grid_x = int(camera_position[0] / 1280 * (grid_size[1] - 1))
            grid_y = int(camera_position[1] / 720 * (grid_size[0] - 1))
            grid_x = np.clip(grid_x, 0, grid_size[1] - 1)
            grid_y = np.clip(grid_y, 0, grid_size[0] - 1)
            heatmap[grid_y, grid_x] = 1.0
            
            from scipy.ndimage import gaussian_filter
            heatmap = gaussian_filter(heatmap, sigma=1.0)
            return heatmap / (heatmap.max() + 1e-6)
        
        elif wifi_position is not None:
            return wifi_position
        
        return np.zeros(grid_size)
    
    def _fuse_activity(
        self,
        camera_activity: Optional[str],
        wifi_activity: Optional[str],
    ) -> str:
        """Fuse activity recognition from both modalities."""
        
        if camera_activity is not None and wifi_activity is not None:
            # Prefer camera when available
            return camera_activity
        
        elif camera_activity is not None:
            return camera_activity
        
        elif wifi_activity is not None:
            return wifi_activity
        
        return "unknown"
    
    def _estimate_skeleton(
        self,
        camera_skeleton: Optional[np.ndarray],
        wifi_position: Optional[np.ndarray],
        activity: str,
    ) -> Optional[np.ndarray]:
        """
        Estimate skeleton structure.
        
        Uses camera skeleton if available, otherwise estimates
        from WiFi position and activity.
        """
        
        if camera_skeleton is not None:
            return camera_skeleton
        
        # WiFi-based skeleton estimation (simplified)
        if wifi_position is not None and self._last_camera_skeleton is not None:
            # Use last known skeleton as template, adjust position
            peak_pos = np.unravel_index(wifi_position.argmax(), wifi_position.shape)
            
            # Convert grid position to pixel coordinates
            center_x = peak_pos[1] / wifi_position.shape[1] * 1280
            center_y = peak_pos[0] / wifi_position.shape[0] * 720
            
            # Shift last skeleton to new position
            skeleton = self._last_camera_skeleton.copy()
            
            if len(skeleton) > 0:
                # Calculate current center
                hips = skeleton[0][[11, 12]]  # Left and right hip
                current_center = hips.mean(axis=0)[:2]
                
                # Calculate offset
                offset = np.array([center_x - current_center[0], 
                                  center_y - current_center[1]])
                
                # Apply offset to all keypoints
                skeleton[0][:, :2] += offset
                
                # Modify pose based on activity
                skeleton = self._adjust_skeleton_for_activity(skeleton, activity)
            
            return skeleton
        
        return None
    
    def _adjust_skeleton_for_activity(
        self,
        skeleton: np.ndarray,
        activity: str,
    ) -> np.ndarray:
        """Adjust skeleton pose based on activity."""
        
        if activity == "sitting":
            # Lower the hip and knee positions
            skeleton[0][11, 1] += 30  # Lower left hip
            skeleton[0][12, 1] += 30  # Lower right hip
            skeleton[0][13, 1] += 20  # Adjust left knee
            skeleton[0][14, 1] += 20  # Adjust right knee
        
        elif activity == "lying_down":
            # Rotate skeleton horizontally
            center_y = skeleton[0][:, 1].mean()
            skeleton[0][:, 1] = center_y + (skeleton[0][:, 1] - center_y) * 0.2
        
        return skeleton
    
    def get_modality_status(self) -> Dict[str, bool]:
        """Get current modality availability."""
        return {
            'camera': self._camera_available,
            'wifi': self._wifi_available,
            'fused': self._camera_available or self._wifi_available,
        }
    
    def get_confidence(self) -> Dict[str, float]:
        """Get fusion confidence scores."""
        camera_conf = 1.0 if self._camera_available else 0.0
        wifi_conf = 0.8 if self._wifi_available else 0.0
        
        return {
            'camera': camera_conf,
            'wifi': wifi_conf,
            'fused': max(camera_conf, wifi_conf),
        }
