"""
Teacher-Student Cross-Modal Learning.

Implements knowledge distillation from camera-based pose estimation
to WiFi-based human sensing for through-wall scenarios.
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


if TORCH_AVAILABLE:
    
    class DistillationLoss(nn.Module):
        """
        Knowledge distillation loss.
        
        Combines hard labels with soft teacher predictions.
        """
        
        def __init__(
            self,
            temperature: float = 3.0,
            alpha: float = 0.5,
        ):
            """
            Initialize distillation loss.
            
            Args:
                temperature: Softmax temperature for distillation
                alpha: Weight for distillation loss vs hard labels
            """
            super().__init__()
            self.temperature = temperature
            self.alpha = alpha
            
        def forward(
            self,
            student_logits: torch.Tensor,
            teacher_logits: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """
            Compute distillation loss.
            
            Args:
                student_logits: Student model output
                teacher_logits: Teacher model output
                labels: Optional hard labels
                
            Returns:
                Combined loss
            """
            # Soft targets from teacher
            soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
            soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
            
            # KL divergence for distillation
            distill_loss = F.kl_div(
                soft_student, soft_teacher, reduction='batchmean'
            ) * (self.temperature ** 2)
            
            if labels is not None:
                # Hard label loss
                hard_loss = F.cross_entropy(student_logits, labels)
                
                # Combine
                loss = self.alpha * distill_loss + (1 - self.alpha) * hard_loss
            else:
                loss = distill_loss
            
            return loss
    
    
    class PositionDistillationLoss(nn.Module):
        """
        Position heatmap distillation loss.
        
        Transfers position knowledge from camera to WiFi model.
        """
        
        def __init__(
            self,
            smoothing: float = 0.1,
        ):
            super().__init__()
            self.smoothing = smoothing
        
        def forward(
            self,
            student_heatmap: torch.Tensor,
            teacher_heatmap: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """
            Compute position distillation loss.
            
            Args:
                student_heatmap: WiFi model position output (batch, H, W)
                teacher_heatmap: Camera-derived position (batch, H, W)
                mask: Optional validity mask
                
            Returns:
                Position loss
            """
            # MSE loss
            mse_loss = F.mse_loss(
                student_heatmap, teacher_heatmap, reduction='none'
            )
            
            if mask is not None:
                mse_loss = mse_loss * mask
                mse_loss = mse_loss.sum() / (mask.sum() + 1e-6)
            else:
                mse_loss = mse_loss.mean()
            
            # Add smoothness regularization
            smooth_loss = self._smoothness_loss(student_heatmap)
            
            return mse_loss + self.smoothing * smooth_loss
        
        def _smoothness_loss(self, heatmap: torch.Tensor) -> torch.Tensor:
            """Total variation smoothness loss."""
            diff_x = torch.abs(heatmap[:, :, 1:] - heatmap[:, :, :-1])
            diff_y = torch.abs(heatmap[:, 1:, :] - heatmap[:, :-1, :])
            return diff_x.mean() + diff_y.mean()
    
    
    class SkeletonDistillationLoss(nn.Module):
        """
        Skeleton structure distillation loss.
        
        Transfers skeletal pose knowledge from camera to WiFi.
        """
        
        def __init__(
            self,
            joint_weight: float = 1.0,
            bone_weight: float = 0.5,
        ):
            super().__init__()
            self.joint_weight = joint_weight
            self.bone_weight = bone_weight
            
            # Bone connections (pairs of joint indices)
            self.bones = [
                (5, 7), (7, 9),    # Left arm
                (6, 8), (8, 10),   # Right arm
                (5, 11), (11, 13), (13, 15),  # Left side
                (6, 12), (12, 14), (14, 16),  # Right side
                (5, 6), (11, 12),  # Shoulders, hips
            ]
        
        def forward(
            self,
            student_joints: torch.Tensor,
            teacher_joints: torch.Tensor,
            confidence: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """
            Compute skeleton distillation loss.
            
            Args:
                student_joints: WiFi estimated joints (batch, 17, 2)
                teacher_joints: Camera detected joints (batch, 17, 2)
                confidence: Joint detection confidence (batch, 17)
                
            Returns:
                Skeleton loss
            """
            if confidence is None:
                confidence = torch.ones_like(teacher_joints[:, :, 0])
            
            # Joint position loss
            joint_loss = self._joint_loss(
                student_joints, teacher_joints, confidence
            )
            
            # Bone length consistency loss
            bone_loss = self._bone_loss(
                student_joints, teacher_joints, confidence
            )
            
            return self.joint_weight * joint_loss + self.bone_weight * bone_loss
        
        def _joint_loss(
            self,
            student: torch.Tensor,
            teacher: torch.Tensor,
            conf: torch.Tensor,
        ) -> torch.Tensor:
            """Weighted MSE loss for joint positions."""
            diff = (student - teacher) ** 2
            diff = diff.sum(dim=-1) * conf
            return diff.mean()
        
        def _bone_loss(
            self,
            student: torch.Tensor,
            teacher: torch.Tensor,
            conf: torch.Tensor,
        ) -> torch.Tensor:
            """Bone length consistency loss."""
            loss = 0.0
            
            for i, j in self.bones:
                # Student bone length
                student_bone = torch.norm(
                    student[:, i] - student[:, j], dim=-1
                )
                
                # Teacher bone length
                teacher_bone = torch.norm(
                    teacher[:, i] - teacher[:, j], dim=-1
                )
                
                # Weighted by minimum confidence
                weight = torch.min(conf[:, i], conf[:, j])
                
                loss = loss + (weight * (student_bone - teacher_bone) ** 2).mean()
            
            return loss / len(self.bones)


class TeacherStudentLearning:
    """
    Teacher-Student learning framework.
    
    Uses camera-based pose estimation as teacher to train
    WiFi-based sensing model for through-wall scenarios.
    """
    
    def __init__(
        self,
        wifi_model,
        temperature: float = 3.0,
        alpha: float = 0.5,
        device: str = "cuda",
    ):
        """
        Initialize teacher-student learning.
        
        Args:
            wifi_model: WiFi sensing model (student)
            temperature: Distillation temperature
            alpha: Balance between soft and hard labels
            device: Computation device
        """
        self.wifi_model = wifi_model
        self.temperature = temperature
        self.alpha = alpha
        
        # Set device
        if TORCH_AVAILABLE:
            if device == "cuda" and torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        
        # Loss functions
        if TORCH_AVAILABLE:
            self.presence_loss = DistillationLoss(temperature, alpha)
            self.position_loss = PositionDistillationLoss()
            self.skeleton_loss = SkeletonDistillationLoss()
            self.activity_loss = DistillationLoss(temperature, alpha)
        
        # Training state
        self._training_pairs: List[Dict] = []
        self._batch_losses: Dict[str, List[float]] = {
            'presence': [],
            'position': [],
            'activity': [],
            'total': [],
        }
    
    def collect_training_pair(
        self,
        camera_data: Dict[str, Any],
        wifi_data: Dict[str, Any],
        timestamp: float,
    ):
        """
        Collect aligned camera-WiFi pair for training.
        
        Args:
            camera_data: Camera pose estimation results
            wifi_data: WiFi CSI features
            timestamp: Synchronized timestamp
        """
        pair = {
            'timestamp': timestamp,
            'camera': camera_data,
            'wifi': wifi_data,
        }
        self._training_pairs.append(pair)
        
        # Limit buffer size
        if len(self._training_pairs) > 10000:
            self._training_pairs = self._training_pairs[-5000:]
    
    def create_teacher_labels(
        self,
        camera_data: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Create soft labels from camera teacher.
        
        Args:
            camera_data: Camera pose estimation output
            
        Returns:
            Dictionary of teacher labels
        """
        if not TORCH_AVAILABLE:
            return {}
        
        labels = {}
        
        # Presence label
        has_person = camera_data.get('keypoints') is not None
        labels['presence'] = torch.tensor([
            [0.1, 0.9] if has_person else [0.9, 0.1]
        ], device=self.device)
        
        # Position heatmap from keypoints
        keypoints = camera_data.get('keypoints')
        if keypoints is not None and len(keypoints) > 0:
            heatmap = self._keypoints_to_heatmap(keypoints[0])
            labels['position'] = torch.from_numpy(heatmap).float().to(self.device)
        else:
            labels['position'] = torch.zeros(8, 8, device=self.device)
        
        # Activity label
        activity = camera_data.get('activity', 'idle')
        activity_map = {'standing': 0, 'sitting': 1, 'walking': 2, 'idle': 3}
        activity_idx = activity_map.get(activity, 3)
        labels['activity'] = torch.tensor([activity_idx], device=self.device)
        
        # Skeleton joints
        if keypoints is not None and len(keypoints) > 0:
            joints = keypoints[0][:, :2]  # x, y positions
            labels['skeleton'] = torch.from_numpy(joints).float().to(self.device)
            labels['skeleton_conf'] = torch.from_numpy(
                keypoints[0][:, 2]
            ).float().to(self.device)
        
        return labels
    
    def _keypoints_to_heatmap(
        self,
        keypoints: np.ndarray,
        grid_size: Tuple[int, int] = (8, 8),
        image_size: Tuple[int, int] = (720, 1280),
    ) -> np.ndarray:
        """Convert keypoints to position heatmap."""
        from scipy.ndimage import gaussian_filter
        
        heatmap = np.zeros(grid_size)
        
        # Find body center (hips)
        if len(keypoints) > 12:
            left_hip = keypoints[11]
            right_hip = keypoints[12]
            
            if left_hip[2] > 0.3 and right_hip[2] > 0.3:
                center_x = (left_hip[0] + right_hip[0]) / 2
                center_y = (left_hip[1] + right_hip[1]) / 2
                
                # Map to grid
                grid_x = int(center_x / image_size[1] * grid_size[1])
                grid_y = int(center_y / image_size[0] * grid_size[0])
                
                grid_x = np.clip(grid_x, 0, grid_size[1] - 1)
                grid_y = np.clip(grid_y, 0, grid_size[0] - 1)
                
                heatmap[grid_y, grid_x] = 1.0
        
        # Apply Gaussian blur
        heatmap = gaussian_filter(heatmap, sigma=1.0)
        heatmap = heatmap / (heatmap.max() + 1e-6)
        
        return heatmap
    
    def compute_loss(
        self,
        wifi_output: Dict[str, torch.Tensor],
        teacher_labels: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task distillation loss.
        
        Args:
            wifi_output: WiFi model predictions
            teacher_labels: Labels from camera teacher
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        losses = {}
        
        # Presence distillation
        if 'presence' in teacher_labels:
            presence_loss = self.presence_loss(
                wifi_output['presence_logits'],
                teacher_labels['presence'],
            )
            losses['presence'] = presence_loss
        
        # Position distillation
        if 'position' in teacher_labels:
            position_loss = self.position_loss(
                wifi_output['position_heatmap'],
                teacher_labels['position'].unsqueeze(0),
            )
            losses['position'] = position_loss
        
        # Activity distillation
        if 'activity' in teacher_labels:
            # Create soft activity labels (one-hot smoothed)
            activity_soft = torch.zeros(1, 4, device=self.device)
            activity_soft[0, teacher_labels['activity']] = 1.0
            activity_soft = activity_soft * 0.9 + 0.025  # Label smoothing
            
            activity_loss = F.kl_div(
                F.log_softmax(wifi_output['activity_logits'], dim=1),
                activity_soft,
                reduction='batchmean',
            )
            losses['activity'] = activity_loss
        
        # Combine losses
        total_loss = sum(losses.values())
        
        # Track for logging
        loss_values = {k: v.item() for k, v in losses.items()}
        loss_values['total'] = total_loss.item()
        
        for k, v in loss_values.items():
            self._batch_losses[k].append(v)
        
        return total_loss, loss_values
    
    def get_loss_summary(self) -> Dict[str, float]:
        """Get summary of recent losses."""
        summary = {}
        
        for key, values in self._batch_losses.items():
            if values:
                summary[f'{key}_mean'] = np.mean(values[-100:])
                summary[f'{key}_std'] = np.std(values[-100:])
        
        return summary
    
    def training_step(
        self,
        wifi_features: np.ndarray,
        camera_data: Dict[str, Any],
        optimizer,
    ) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            wifi_features: WiFi CSI features
            camera_data: Camera teacher data
            optimizer: PyTorch optimizer
            
        Returns:
            Loss dictionary
        """
        if not TORCH_AVAILABLE:
            return {}
        
        self.wifi_model.set_training_mode(True)
        
        # Prepare input
        x = torch.from_numpy(wifi_features).float().unsqueeze(0).to(self.device)
        
        # Forward pass
        optimizer.zero_grad()
        wifi_output = self.wifi_model.get_model()(x)
        
        # Create teacher labels
        teacher_labels = self.create_teacher_labels(camera_data)
        
        # Compute loss
        loss, loss_values = self.compute_loss(wifi_output, teacher_labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        self.wifi_model.set_training_mode(False)
        
        return loss_values
    
    def clear_history(self):
        """Clear training history."""
        self._training_pairs.clear()
        for key in self._batch_losses:
            self._batch_losses[key].clear()
