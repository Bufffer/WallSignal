"""
Loss functions for cross-modal fusion training.
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    
    class FusionLoss(nn.Module):
        """
        Combined loss for cross-modal fusion training.
        
        Includes:
        - Presence detection loss
        - Position estimation loss
        - Activity recognition loss
        - Cross-modal consistency loss
        - Temporal smoothness loss
        """
        
        def __init__(
            self,
            presence_weight: float = 1.0,
            position_weight: float = 1.0,
            activity_weight: float = 0.5,
            consistency_weight: float = 0.5,
            smoothness_weight: float = 0.1,
        ):
            super().__init__()
            
            self.presence_weight = presence_weight
            self.position_weight = position_weight
            self.activity_weight = activity_weight
            self.consistency_weight = consistency_weight
            self.smoothness_weight = smoothness_weight
            
            # Loss functions
            self.presence_loss_fn = nn.CrossEntropyLoss()
            self.activity_loss_fn = nn.CrossEntropyLoss()
            self.position_loss_fn = nn.MSELoss()
        
        def forward(
            self,
            predictions: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            camera_predictions: Optional[Dict[str, torch.Tensor]] = None,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            """
            Compute combined fusion loss.
            
            Args:
                predictions: Model predictions
                targets: Ground truth labels
                camera_predictions: Optional camera predictions for consistency
                
            Returns:
                Tuple of (total_loss, loss_breakdown)
            """
            losses = {}
            
            # Presence loss
            if 'presence_logits' in predictions and 'presence' in targets:
                losses['presence'] = self.presence_weight * self.presence_loss_fn(
                    predictions['presence_logits'],
                    targets['presence'],
                )
            
            # Position loss
            if 'position_heatmap' in predictions and 'position' in targets:
                losses['position'] = self.position_weight * self.position_loss_fn(
                    predictions['position_heatmap'],
                    targets['position'],
                )
            
            # Activity loss
            if 'activity_logits' in predictions and 'activity' in targets:
                losses['activity'] = self.activity_weight * self.activity_loss_fn(
                    predictions['activity_logits'],
                    targets['activity'],
                )
            
            # Cross-modal consistency loss
            if camera_predictions is not None:
                consistency_loss = self._consistency_loss(
                    predictions, camera_predictions
                )
                losses['consistency'] = self.consistency_weight * consistency_loss
            
            # Temporal smoothness
            if 'prev_position' in targets:
                smoothness_loss = self._smoothness_loss(
                    predictions['position_heatmap'],
                    targets['prev_position'],
                )
                losses['smoothness'] = self.smoothness_weight * smoothness_loss
            
            # Combine
            total_loss = sum(losses.values())
            
            loss_breakdown = {k: v.item() for k, v in losses.items()}
            loss_breakdown['total'] = total_loss.item()
            
            return total_loss, loss_breakdown
        
        def _consistency_loss(
            self,
            wifi_pred: Dict[str, torch.Tensor],
            camera_pred: Dict[str, torch.Tensor],
        ) -> torch.Tensor:
            """
            Cross-modal consistency loss.
            
            Encourages WiFi predictions to be consistent with camera.
            """
            loss = 0.0
            
            # Presence consistency
            if 'presence_prob' in wifi_pred and 'presence_prob' in camera_pred:
                loss = loss + F.mse_loss(
                    wifi_pred['presence_prob'],
                    camera_pred['presence_prob'].detach(),
                )
            
            # Position consistency
            if 'position_heatmap' in wifi_pred and 'position_heatmap' in camera_pred:
                loss = loss + F.mse_loss(
                    wifi_pred['position_heatmap'],
                    camera_pred['position_heatmap'].detach(),
                )
            
            # Activity consistency (KL divergence)
            if 'activity_prob' in wifi_pred and 'activity_prob' in camera_pred:
                loss = loss + F.kl_div(
                    wifi_pred['activity_prob'].log(),
                    camera_pred['activity_prob'].detach(),
                    reduction='batchmean',
                )
            
            return loss
        
        def _smoothness_loss(
            self,
            current_pos: torch.Tensor,
            prev_pos: torch.Tensor,
        ) -> torch.Tensor:
            """Temporal smoothness loss for position."""
            # L2 distance between consecutive frames
            return F.mse_loss(current_pos, prev_pos)
    
    
    class ContrastiveLoss(nn.Module):
        """
        Contrastive loss for cross-modal feature alignment.
        
        Pulls matching camera-WiFi pairs together,
        pushes non-matching pairs apart.
        """
        
        def __init__(
            self,
            temperature: float = 0.07,
            margin: float = 0.5,
        ):
            super().__init__()
            self.temperature = temperature
            self.margin = margin
        
        def forward(
            self,
            camera_features: torch.Tensor,
            wifi_features: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """
            Compute contrastive loss.
            
            Args:
                camera_features: Camera embeddings (batch, dim)
                wifi_features: WiFi embeddings (batch, dim)
                labels: Matching labels (1 for match, 0 for non-match)
                
            Returns:
                Contrastive loss
            """
            # Normalize features
            camera_features = F.normalize(camera_features, dim=1)
            wifi_features = F.normalize(wifi_features, dim=1)
            
            # Compute similarity
            similarity = torch.mm(camera_features, wifi_features.t()) / self.temperature
            
            if labels is None:
                # Self-supervised: diagonal elements are positive pairs
                labels = torch.arange(similarity.size(0), device=similarity.device)
            
            # Cross-entropy loss
            loss = F.cross_entropy(similarity, labels)
            
            return loss
    
    
    class TripletLoss(nn.Module):
        """
        Triplet loss for cross-modal alignment.
        
        Anchor: WiFi sample
        Positive: Matched camera sample
        Negative: Non-matched camera sample
        """
        
        def __init__(self, margin: float = 1.0):
            super().__init__()
            self.margin = margin
            self.triplet_loss = nn.TripletMarginLoss(margin=margin)
        
        def forward(
            self,
            anchor: torch.Tensor,
            positive: torch.Tensor,
            negative: torch.Tensor,
        ) -> torch.Tensor:
            """Compute triplet loss."""
            return self.triplet_loss(anchor, positive, negative)
    
    
    class FocalLoss(nn.Module):
        """
        Focal loss for handling class imbalance.
        
        Useful for presence detection with rare events.
        """
        
        def __init__(
            self,
            alpha: float = 0.25,
            gamma: float = 2.0,
        ):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
        
        def forward(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor,
        ) -> torch.Tensor:
            """Compute focal loss."""
            ce_loss = F.cross_entropy(predictions, targets, reduction='none')
            pt = torch.exp(-ce_loss)
            
            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
            
            return focal_loss.mean()
