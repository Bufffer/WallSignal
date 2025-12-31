# WallSignal

**WiFi-Assisted Human Pose Estimation and Through-Wall Localization System**

WallSignal is a hybrid AI system that combines camera-based human pose estimation with WiFi Channel State Information (CSI) for real-time human detection, pose estimation, and through-wall localization. The system enables cross-modal learning where camera data supervises the WiFi sensing model, particularly for non-line-of-sight scenarios.

---

## Overview

Traditional camera-based human sensing fails when subjects are occluded or behind walls. WallSignal addresses this by fusing two complementary sensing modalities:

- **Camera Vision**: High-resolution pose estimation using YOLOv8-Pose for line-of-sight scenarios
- **WiFi CSI**: Radio frequency sensing that penetrates walls and works in darkness

The key innovation is teacher-student learning, where the camera model provides supervision for training the WiFi model, enabling through-wall human sensing without requiring ground truth labels.

---

## Features

### Sensing Capabilities
- Real-time 17-keypoint skeleton detection (COCO format)
- Multi-person tracking and pose estimation
- WiFi-based presence detection and localization
- Activity recognition (standing, sitting, walking, idle)
- Through-wall human detection

### Technical Features
- Hybrid camera + WiFi fusion architecture
- CNN-LSTM neural network for CSI processing
- Attention-based cross-modal feature fusion
- Knowledge distillation for cross-modal learning
- Real-time visualization dashboard

### Privacy
- No facial recognition or identity tracking
- Signal-based spatial abstraction only
- Privacy-preserving by design

---

## Architecture

```
                    WallSignal System
    ================================================
    
    Camera Input                    WiFi CSI Input
         |                               |
         v                               v
    +-----------+                 +-------------+
    | YOLOv8    |                 | ESP32       |
    | Pose      |                 | Receiver    |
    +-----------+                 +-------------+
         |                               |
         v                               v
    +-----------+                 +-------------+
    | Skeleton  |                 | CSI         |
    | Extraction|                 | Processing  |
    +-----------+                 +-------------+
         |                               |
         |       +---------------+       |
         +------>| Cross-Modal   |<------+
                 | Fusion        |
                 +---------------+
                        |
                        v
                 +---------------+
                 | Output:       |
                 | - Position    |
                 | - Activity    |
                 | - Skeleton    |
                 +---------------+
```

---

## Requirements

### Hardware
- Webcam or USB camera
- ESP32 development board (for WiFi CSI)
- Standard 2.4GHz WiFi router

### Software
- Python 3.10 or higher
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

---

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/wallsignal.git
cd wallsignal

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Camera-Only Mode
```bash
python run.py --mode camera --device cpu
```

### Hybrid Mode (Camera + WiFi)
```bash
python run.py --mode hybrid --esp32-port COM3
```

### Demo Mode (Simulated WiFi)
```bash
python run.py --mode demo
```

### Command Line Options

| Option | Description |
|--------|-------------|
| `--mode` | Operating mode: camera, wifi, hybrid, demo |
| `--device` | Computation device: cuda, cpu, mps |
| `--esp32-port` | Serial port for ESP32 (e.g., COM3) |
| `--camera-id` | Camera device ID (default: 0) |
| `--visualize` | Enable visualization dashboard |
| `--config` | Path to configuration file |

---

## Project Structure

```
wallsignal/
├── run.py                    # Main entry point
├── configs/
│   └── default_config.yaml   # System configuration
├── src/
│   ├── core/
│   │   ├── config.py         # Configuration management
│   │   └── system.py         # System orchestrator
│   ├── camera/
│   │   ├── capture.py        # Camera capture
│   │   ├── pose_estimator.py # YOLOv8 pose estimation
│   │   └── activity_classifier.py
│   ├── wifi/
│   │   ├── csi_receiver.py   # ESP32 serial communication
│   │   ├── csi_processor.py  # Signal processing
│   │   └── wifi_model.py     # CNN-LSTM network
│   ├── fusion/
│   │   ├── cross_modal.py    # Feature fusion
│   │   ├── teacher_student.py # Knowledge distillation
│   │   └── losses.py         # Loss functions
│   ├── visualization/
│   │   └── dashboard.py      # Real-time display
│   └── utils/
│       └── sync.py           # Data synchronization
├── scripts/
│   ├── collect_data.py       # Data collection
│   └── train.py              # Model training
└── docs/
    ├── HARDWARE_SETUP.md     # ESP32 setup guide
    └── TRAINING_GUIDE.md     # Training documentation
```

---

## Training

### Data Collection
```bash
python scripts/collect_data.py --scenario los --duration 120
```

### Model Training
```bash
python scripts/train.py --data-dir data/collected --epochs 100
```

See `docs/TRAINING_GUIDE.md` for detailed instructions.

---

## Configuration

Configuration is managed through `configs/default_config.yaml`. Key parameters:

```yaml
system:
  device: "cpu"          # cuda, cpu, mps

camera:
  resolution: [1280, 720]
  fps: 30
  pose:
    model: "yolov8n-pose"
    confidence_threshold: 0.5

wifi:
  esp32_port: "auto"
  sample_rate: 100
  subcarriers: 52

fusion:
  strategy: "attention"
  cross_modal_weight: 0.5
```

---

## Technical Details

### WiFi CSI Processing
- Butterworth bandpass filtering (0.5-20 Hz)
- Phase unwrapping and calibration
- Doppler velocity estimation
- Temporal feature extraction

### Neural Network
- CNN encoder for spatial features
- Bidirectional LSTM for temporal modeling
- Multi-task heads for presence, position, and activity
- Knowledge distillation from camera teacher

### Cross-Modal Fusion
- Attention-based feature alignment
- Gated fusion for adaptive modality weighting
- Consistency loss for cross-modal agreement

---

## Performance

Tested on Intel Core i5 with Intel Iris Graphics:

| Mode | FPS | Latency |
|------|-----|---------|
| Camera Only | 15-20 | ~60ms |
| WiFi Only | 50+ | ~20ms |
| Hybrid | 12-15 | ~80ms |

---

## References

- WiFi-based human sensing: [WiFi CSI Literature]
- Pose estimation: [YOLOv8-Pose, COCO Keypoints]
- Cross-modal learning: [Knowledge Distillation]

---

## License

MIT License

---

## Contributing

Contributions are welcome. Please open an issue to discuss proposed changes.
