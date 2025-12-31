# ESP32 CSI Hardware Setup Guide

This guide covers the hardware requirements and setup for WiFi CSI collection using ESP32.

## Hardware Requirements

### Recommended ESP32 Boards

| Board | CSI Support | Price Range | Notes |
|-------|-------------|-------------|-------|
| ESP32-DevKitC-32D | ✅ Full | $5-10 | Best for development |
| ESP32-WROOM-32 | ✅ Full | $3-7 | Most common |
| ESP32-S3-DevKitC | ✅ Full | $8-15 | Better performance |
| ESP32-C3 | ⚠️ Limited | $4-8 | Basic CSI only |

### Additional Hardware

- **WiFi Router**: Standard 2.4GHz router (transmitter)
- **USB Cable**: Micro-USB or USB-C (depending on board)
- **Antenna**: External antenna for better range (optional)
- **Power Supply**: 5V USB power

## Software Requirements

### ESP-IDF Setup (Windows)

1. **Install ESP-IDF**:
   - Download [ESP-IDF Installer](https://dl.espressif.com/dl/esp-idf/)
   - Install ESP-IDF v5.0 or later
   - Add to PATH

2. **Verify Installation**:
   ```bash
   idf.py --version
   ```

### Clone ESP32 CSI Tool

```bash
git clone https://github.com/espressif/esp-csi.git
cd esp-csi
```

Or use the community tool:

```bash
git clone https://github.com/StevenMHernandez/ESP32-CSI-Tool.git
cd ESP32-CSI-Tool
```

## Firmware Flashing

### Option 1: ESP-CSI (Espressif Official)

1. **Navigate to example**:
   ```bash
   cd esp-csi/examples/get-started/csi_recv
   ```

2. **Configure**:
   ```bash
   idf.py menuconfig
   ```
   
   Set the following:
   - WiFi SSID: Your router's SSID
   - WiFi Password: Your router's password
   - CSI: Enable all subcarriers

3. **Build and Flash**:
   ```bash
   idf.py build
   idf.py -p COM3 flash monitor
   ```

### Option 2: ESP32-CSI-Tool (Community)

1. **Open in Arduino IDE or PlatformIO**

2. **Modify `main.cpp`**:
   ```cpp
   #define WIFI_SSID "YourSSID"
   #define WIFI_PASS "YourPassword"
   #define SERIAL_BAUD 921600
   ```

3. **Upload to ESP32**

### Option 3: Pre-built Binary

Download pre-built firmware from releases and flash:

```bash
esptool.py --port COM3 --baud 460800 write_flash 0x1000 csi_recv.bin
```

## CSI Data Format

### ESP-CSI Format

```
CSI_DATA,mac_address,rssi,rate,sig_mode,mcs,bandwidth,smoothing,not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,ampdu_cnt,channel,secondary_channel,local_timestamp,ant,sig_len,rx_state,real_time_set,real_timestamp,len,[csi_data...]
```

### Example Output

```
CSI_DATA,aa:bb:cc:dd:ee:ff,-50,11,0,0,0,0,0,0,0,0,0,-95,0,6,0,123456,0,128,0,0,0,128,[10,20,-15,25,...]
```

### Parsing in Python

```python
from src.wifi.csi_receiver import CSIReceiver

receiver = CSIReceiver(port="COM3", baud_rate=921600)
receiver.connect()
receiver.start()

while True:
    frame = receiver.read()
    if frame:
        print(f"RSSI: {frame.rssi}")
        print(f"Amplitude: {frame.amplitude}")
        print(f"Phase: {frame.phase}")
```

## Deployment Topology

### Recommended Setup

```
┌─────────────────────────────────────────────────────────┐
│                         Room                             │
│                                                          │
│   ┌──────────┐         Human         ┌──────────┐       │
│   │  Router  │ ~~~~~~( )~~~~~~> │  ESP32   │       │
│   │(TX)      │       /\              │(RX)     │       │
│   └──────────┘      /  \             └────┬─────┘       │
│        │                                   │            │
│        │                              USB Cable         │
│        │                                   │            │
│   ┌────v────────────────────────────────────v───────┐   │
│   │                    Laptop                        │   │
│   │  (Running WallSignal + Camera)                  │   │
│   └─────────────────────────────────────────────────┘   │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Through-Wall Setup

```
┌─────────────────┐   Wall   ┌─────────────────────────┐
│    Room A       │    ║     │        Room B           │
│                 │    ║     │                         │
│  ┌──────────┐   │    ║     │        ┌──────────┐    │
│  │  Router  │   │    ║     │        │  ESP32   │    │
│  │(TX)      │ ~~~~~~ ║ ~~~~~~> │(RX)     │    │
│  └──────────┘   │    ║     │        └────┬─────┘    │
│                 │    ║     │             │          │
│      Human      │    ║     │             │          │
│       /\        │    ║     │             │          │
│      /  \       │    ║     │        ┌────v─────┐    │
│                 │    ║     │        │ Laptop   │    │
└─────────────────┘    ║     │        │(WallSign)│    │
                       ║     │        └──────────┘    │
                       ║     └─────────────────────────┘
```

## Troubleshooting

### No Serial Output

1. Check USB cable (data cable, not charge-only)
2. Verify COM port in Device Manager
3. Check baud rate matches firmware (921600)
4. Try different USB port

### No CSI Data

1. Ensure ESP32 is connected to WiFi
2. Verify router is transmitting on 2.4GHz
3. Check antenna connection
4. Reduce distance between router and ESP32

### Noisy Data

1. Move ESP32 away from interference sources
2. Use external antenna
3. Increase filter order in preprocessing
4. Ensure stable power supply

### Connection Drops

1. Check WiFi signal strength
2. Reduce packet rate if overloading
3. Increase UART buffer size in firmware
4. Use hardware flow control

## Performance Optimization

### Maximize CSI Rate

```cpp
// In firmware configuration
#define CSI_RATE 100  // Hz
#define ENABLE_AGGREGATION false
```

### Reduce Latency

1. Use USB 3.0 port
2. Increase baud rate to 2000000 if supported
3. Process CSI in separate thread
4. Use non-blocking serial reads

### Improve Accuracy

1. Use multiple ESP32 receivers
2. Calibrate null subcarrier removal
3. Apply environmental-specific filtering
4. Collect diverse training data

## Safety Notes

- ESP32 operates at 3.3V logic - do not exceed
- Ensure adequate ventilation during extended use
- WiFi transmission is FCC compliant at default power
- No health risks from passive CSI collection
