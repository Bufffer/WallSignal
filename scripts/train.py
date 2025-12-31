#!/usr/bin/env python3
"""
Training script for WallSignal WiFi sensing model.

Trains the WiFi-based human sensing model using camera data as supervision.
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.error("PyTorch not available. Training requires PyTorch.")

import h5py
from src.core.config import load_config, TrainingConfig
from src.wifi.wifi_model import WiFiSensingNetwork


def parse_args():
    parser = argparse.ArgumentParser(description="Train WallSignal WiFi model")
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/collected',
        help='Training data directory'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Configuration file'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models',
        help='Model output directory'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['cuda', 'cpu', 'mps'],
        default='cuda',
        help='Training device'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume from checkpoint'
    )
    
    return parser.parse_args()


if TORCH_AVAILABLE:
    
    class WallSignalDataset(Dataset):
        """Dataset for WallSignal training data."""
        
        def __init__(
            self,
            data_dir: str,
            window_size: int = 100,
            stride: int = 10,
            transform=None,
        ):
            self.data_dir = Path(data_dir)
            self.window_size = window_size
            self.stride = stride
            self.transform = transform
            
            # Load all data files
            self.samples = []
            self._load_data()
        
        def _load_data(self):
            """Load data from HDF5 files."""
            h5_files = list(self.data_dir.glob("*.h5"))
            
            logger.info(f"Found {len(h5_files)} data files")
            
            for h5_path in h5_files:
                try:
                    with h5py.File(h5_path, 'r') as f:
                        scenario = f.attrs.get('scenario', 'unknown')
                        
                        # Load CSI data
                        if 'csi' in f:
                            csi = f['csi']
                            amplitude = np.array(csi['amplitude'])
                            phase = np.array(csi['phase'])
                            timestamps = np.array(csi['timestamps'])
                            
                            # Load pose data
                            keypoints = None
                            pose_timestamps = None
                            if 'poses' in f:
                                poses = f['poses']
                                if 'keypoints' in poses:
                                    keypoints = np.array(poses['keypoints'])
                                    pose_timestamps = np.array(poses['timestamps'])
                            
                            # Create windows
                            self._create_windows(
                                amplitude, phase, timestamps,
                                keypoints, pose_timestamps,
                                scenario,
                            )
                
                except Exception as e:
                    logger.warning(f"Error loading {h5_path}: {e}")
            
            logger.info(f"Total samples: {len(self.samples)}")
        
        def _create_windows(
            self,
            amplitude, phase, csi_timestamps,
            keypoints, pose_timestamps,
            scenario,
        ):
            """Create training windows from continuous data."""
            n_samples = len(amplitude)
            
            if n_samples < self.window_size:
                return
            
            for start in range(0, n_samples - self.window_size, self.stride):
                end = start + self.window_size
                
                # CSI window
                amp_window = amplitude[start:end]
                phase_window = phase[start:end]
                
                # Create feature tensor
                # Stack amplitude and phase
                features = np.stack([
                    amp_window,
                    np.diff(phase_window, axis=0, prepend=phase_window[:1]),
                    np.var(amp_window, axis=0, keepdims=True).repeat(self.window_size, axis=0),
                ], axis=0)  # (3, window, subcarriers)
                
                # Create labels
                mid_time = csi_timestamps[(start + end) // 2]
                
                # Find matching pose
                presence = 0
                position = np.zeros((8, 8))
                activity = 3  # idle
                
                if keypoints is not None and pose_timestamps is not None:
                    # Find closest pose
                    time_diff = np.abs(pose_timestamps - mid_time)
                    closest_idx = np.argmin(time_diff)
                    
                    if time_diff[closest_idx] < 0.1:  # Within 100ms
                        kp = keypoints[closest_idx]
                        
                        if len(kp) > 0 and np.any(kp):
                            presence = 1
                            
                            # Position from hip center
                            if kp.shape[0] > 0 and len(kp[0]) > 12:
                                left_hip = kp[0][11]
                                right_hip = kp[0][12]
                                if left_hip[2] > 0.3 and right_hip[2] > 0.3:
                                    cx = (left_hip[0] + right_hip[0]) / 2 / 1280
                                    cy = (left_hip[1] + right_hip[1]) / 2 / 720
                                    gx = int(cx * 7)
                                    gy = int(cy * 7)
                                    position[gy, gx] = 1.0
                else:
                    # Infer from variance
                    var = np.var(amp_window)
                    if var > 10:
                        presence = 1
                
                # Determine activity from scenario
                activity_map = {
                    'walking': 2,
                    'sitting': 1,
                    'standing': 0,
                    'idle': 3,
                    'los': 0,
                    'nlos': 3,
                }
                activity = activity_map.get(scenario, 3)
                
                self.samples.append({
                    'features': features.astype(np.float32),
                    'presence': presence,
                    'position': position.astype(np.float32),
                    'activity': activity,
                })
        
        def __len__(self):
            return len(self.samples)
        
        def __getitem__(self, idx):
            sample = self.samples[idx]
            
            features = torch.from_numpy(sample['features'])
            presence = torch.tensor(sample['presence'], dtype=torch.long)
            position = torch.from_numpy(sample['position'])
            activity = torch.tensor(sample['activity'], dtype=torch.long)
            
            if self.transform:
                features = self.transform(features)
            
            return features, presence, position, activity
    
    
    class Trainer:
        """Training manager for WiFi sensing model."""
        
        def __init__(
            self,
            model: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            config: TrainingConfig,
            device: torch.device,
            output_dir: str,
        ):
            self.model = model.to(device)
            self.train_loader = train_loader
            self.val_loader = val_loader
            self.config = config
            self.device = device
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            # Optimizer
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            
            # Scheduler
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.epochs,
                eta_min=config.min_lr,
            )
            
            # Loss functions
            self.presence_loss_fn = nn.CrossEntropyLoss()
            self.position_loss_fn = nn.MSELoss()
            self.activity_loss_fn = nn.CrossEntropyLoss()
            
            # Tracking
            self.best_val_loss = float('inf')
            self.train_losses = []
            self.val_losses = []
        
        def train_epoch(self) -> dict:
            """Train for one epoch."""
            self.model.train()
            
            total_loss = 0
            presence_loss_sum = 0
            position_loss_sum = 0
            activity_loss_sum = 0
            
            for batch_idx, (features, presence, position, activity) in enumerate(self.train_loader):
                features = features.to(self.device)
                presence = presence.to(self.device)
                position = position.to(self.device)
                activity = activity.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward
                outputs = self.model(features)
                
                # Losses
                presence_loss = self.presence_loss_fn(
                    outputs['presence_logits'], presence
                )
                position_loss = self.position_loss_fn(
                    outputs['position_heatmap'], position
                )
                activity_loss = self.activity_loss_fn(
                    outputs['activity_logits'], activity
                )
                
                loss = (
                    self.config.presence_weight * presence_loss +
                    self.config.position_weight * position_loss +
                    self.config.activity_weight * activity_loss
                )
                
                # Backward
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                total_loss += loss.item()
                presence_loss_sum += presence_loss.item()
                position_loss_sum += position_loss.item()
                activity_loss_sum += activity_loss.item()
            
            n_batches = len(self.train_loader)
            
            return {
                'loss': total_loss / n_batches,
                'presence_loss': presence_loss_sum / n_batches,
                'position_loss': position_loss_sum / n_batches,
                'activity_loss': activity_loss_sum / n_batches,
            }
        
        @torch.no_grad()
        def validate(self) -> dict:
            """Validate model."""
            self.model.eval()
            
            total_loss = 0
            correct_presence = 0
            correct_activity = 0
            total = 0
            
            for features, presence, position, activity in self.val_loader:
                features = features.to(self.device)
                presence = presence.to(self.device)
                position = position.to(self.device)
                activity = activity.to(self.device)
                
                outputs = self.model(features)
                
                # Losses
                presence_loss = self.presence_loss_fn(
                    outputs['presence_logits'], presence
                )
                position_loss = self.position_loss_fn(
                    outputs['position_heatmap'], position
                )
                activity_loss = self.activity_loss_fn(
                    outputs['activity_logits'], activity
                )
                
                loss = (
                    self.config.presence_weight * presence_loss +
                    self.config.position_weight * position_loss +
                    self.config.activity_weight * activity_loss
                )
                
                total_loss += loss.item()
                
                # Accuracy
                pred_presence = outputs['presence_logits'].argmax(dim=1)
                pred_activity = outputs['activity_logits'].argmax(dim=1)
                
                correct_presence += (pred_presence == presence).sum().item()
                correct_activity += (pred_activity == activity).sum().item()
                total += presence.size(0)
            
            n_batches = len(self.val_loader)
            
            return {
                'loss': total_loss / n_batches,
                'presence_acc': correct_presence / total,
                'activity_acc': correct_activity / total,
            }
        
        def train(self, epochs: int):
            """Full training loop."""
            logger.info(f"Starting training for {epochs} epochs")
            
            for epoch in range(epochs):
                train_metrics = self.train_epoch()
                val_metrics = self.validate()
                
                self.scheduler.step()
                
                # Log
                lr = self.optimizer.param_groups[0]['lr']
                logger.info(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Presence Acc: {val_metrics['presence_acc']:.2%} | "
                    f"Activity Acc: {val_metrics['activity_acc']:.2%} | "
                    f"LR: {lr:.6f}"
                )
                
                self.train_losses.append(train_metrics['loss'])
                self.val_losses.append(val_metrics['loss'])
                
                # Save best model
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint('best_model.pt', epoch, val_metrics)
                
                # Save periodic checkpoint
                if (epoch + 1) % 10 == 0:
                    self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt', epoch, val_metrics)
            
            # Save final model
            self.save_checkpoint('final_model.pt', epochs-1, val_metrics)
            
            logger.info("Training complete!")
        
        def save_checkpoint(self, filename: str, epoch: int, metrics: dict):
            """Save model checkpoint."""
            path = self.output_dir / filename
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'metrics': metrics,
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
            }, path)
            
            logger.info(f"Saved checkpoint: {path}")
        
        def load_checkpoint(self, path: str):
            """Load model checkpoint."""
            checkpoint = torch.load(path, map_location=self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
            
            return checkpoint['epoch']


def main():
    if not TORCH_AVAILABLE:
        logger.error("PyTorch is required for training. Install with: pip install torch")
        return 1
    
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    
    # Device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    elif args.device == 'mps' and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    logger.info(f"Using device: {device}")
    
    # Create dataset
    dataset = WallSignalDataset(
        data_dir=args.data_dir,
        window_size=config.wifi.window_size,
        stride=config.wifi.stride,
    )
    
    if len(dataset) == 0:
        logger.error("No training data found. Run collect_data.py first.")
        return 1
    
    # Split data
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    model = WiFiSensingNetwork(
        in_channels=3,
        cnn_channels=config.model.cnn_channels,
        lstm_hidden=config.model.lstm_hidden_size,
        lstm_layers=config.model.lstm_num_layers,
        bidirectional=config.model.lstm_bidirectional,
        num_presence_classes=config.model.presence_classes,
        num_activity_classes=config.model.activity_classes,
        position_grid=config.model.position_grid_size,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.training,
        device=device,
        output_dir=args.output_dir,
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(epochs=args.epochs)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
