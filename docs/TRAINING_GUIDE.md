# WallSignal Training Guide

This guide explains how to collect data and train the WiFi sensing model.

## Training Pipeline Overview

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ Data         │───▶│ Data         │───▶│ Model        │───▶│ Evaluation   │
│ Collection   │    │ Preprocessing│    │ Training     │    │ & Deployment │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

## 1. Data Collection

### Preparation

1. Set up ESP32 (see [Hardware Setup](HARDWARE_SETUP.md))
2. Position camera with clear view
3. Ensure good WiFi signal

### Collection Scenarios

| Scenario | Description | Use Case |
|----------|-------------|----------|
| `los` | Line-of-sight, camera + WiFi | Supervised training |
| `nlos` | Non-line-of-sight, WiFi only | Through-wall testing |
| `walking` | Subject walking around | Motion detection |
| `sitting` | Subject sitting | Activity recognition |
| `empty` | No human present | Negative samples |

### Running Collection

```bash
# Line-of-sight data (supervised)
python scripts/collect_data.py --scenario los --duration 120

# Walking activity
python scripts/collect_data.py --scenario walking --duration 60

# Through-wall (WiFi only)
python scripts/collect_data.py --scenario nlos --duration 60 --camera-only false

# Empty room (negative samples)
python scripts/collect_data.py --scenario empty --duration 30
```

### Recommended Data Quantities

| Scenario | Minimum Duration | Recommended |
|----------|-----------------|-------------|
| los | 5 minutes | 20+ minutes |
| walking | 3 minutes | 10+ minutes |
| sitting | 2 minutes | 5+ minutes |
| empty | 2 minutes | 5+ minutes |

### Data Format

Data is saved in HDF5 format:

```python
import h5py

with h5py.File('data/collected/los_20241229_120000.h5', 'r') as f:
    # Metadata
    print(f.attrs['scenario'])
    print(f.attrs['frame_count'])
    
    # Pose data
    keypoints = f['poses/keypoints'][:]  # (N, max_persons, 17, 3)
    pose_timestamps = f['poses/timestamps'][:]
    
    # CSI data
    amplitude = f['csi/amplitude'][:]  # (M, subcarriers)
    phase = f['csi/phase'][:]
    csi_timestamps = f['csi/timestamps'][:]
```

## 2. Training

### Basic Training

```bash
python scripts/train.py --data-dir data/collected --epochs 100
```

### Training Options

```bash
python scripts/train.py \
    --data-dir data/collected \
    --epochs 200 \
    --batch-size 64 \
    --lr 0.0001 \
    --device cuda \
    --output-dir models/experiment_1
```

### Training Configuration

Edit `configs/default_config.yaml`:

```yaml
training:
  epochs: 100
  batch_size: 32
  
  optimizer:
    name: "adamw"
    lr: 0.001
    weight_decay: 0.01
  
  losses:
    presence_weight: 1.0
    position_weight: 1.0
    activity_weight: 0.5
```

### Monitoring Training

Training logs are saved to `logs/`. View with TensorBoard:

```bash
tensorboard --logdir logs
```

### Training Tips

1. **Start with camera-only**: Verify pose estimation works first
2. **Balanced data**: Include equal amounts of each scenario
3. **Augmentation**: Enable data augmentation for better generalization
4. **Early stopping**: Monitor validation loss for overfitting
5. **Learning rate**: Start high (0.001), reduce if unstable

## 3. Teacher-Student Learning

The system uses camera-based pose estimation as a "teacher" to train the WiFi model.

### How It Works

```
Camera Input ──▶ Pose Estimator ──▶ Skeleton + Activity
                       │              (Teacher Labels)
                       │
                       ▼
WiFi CSI ──▶ WiFi Model ──▶ Predictions
                              │
                              ▼ (Compare)
                         Distillation Loss
```

### Enable Cross-Modal Training

```python
from src.fusion.teacher_student import TeacherStudentLearning

# Create teacher-student trainer
ts_trainer = TeacherStudentLearning(
    wifi_model=wifi_model,
    temperature=3.0,
    alpha=0.5,  # Balance soft/hard labels
)

# Training loop
for camera_data, wifi_features in dataloader:
    # Get teacher labels from camera
    teacher_labels = ts_trainer.create_teacher_labels(camera_data)
    
    # Train WiFi model
    loss = ts_trainer.training_step(wifi_features, camera_data, optimizer)
```

## 4. Evaluation

### Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Presence Accuracy | >85% | Binary presence detection |
| Position MAE | <2 grid cells | Position error |
| Activity Accuracy | >70% | Multi-class activity |

### Evaluation Script

```bash
python scripts/evaluate.py --model-path models/best_model.pt --data-dir data/test
```

### Cross-Modal Evaluation

Test WiFi-only performance:

```python
# Disable camera, use only WiFi
python run.py --mode wifi --esp32-port COM3

# Compare predictions when camera is available vs disabled
```

## 5. Model Deployment

### Export Model

```python
import torch
from src.wifi.wifi_model import WiFiSensingNetwork

model = WiFiSensingNetwork()
model.load_state_dict(torch.load('models/best_model.pt')['model_state_dict'])

# Export to ONNX for deployment
torch.onnx.export(
    model,
    torch.randn(1, 3, 100, 52),
    'models/wifi_model.onnx',
    input_names=['csi_features'],
    output_names=['presence', 'position', 'activity'],
)
```

### Quantization (for edge deployment)

```python
# Dynamic quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8
)
```

### Integration

```python
from src.wifi.wifi_model import WiFiSensingModel

# Load trained model
wifi_model = WiFiSensingModel(
    config=model_config,
    device="cuda",
    model_path="models/best_model.pt",
)

# Use in system
predictions = wifi_model.predict(csi_features)
print(f"Presence: {predictions['presence']:.2f}")
print(f"Activity: {predictions['activity']}")
```

## Troubleshooting

### Poor Training Convergence

- Reduce learning rate
- Add more data
- Check data synchronization
- Verify CSI preprocessing

### Overfitting

- Add dropout
- Use data augmentation
- Reduce model complexity
- Early stopping

### Low Through-Wall Accuracy

- Collect more NLOS data
- Increase model capacity
- Use longer temporal windows
- Add consistency loss
