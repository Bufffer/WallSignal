"""
ESP32 CSI (Channel State Information) Receiver Module.

Handles serial communication with ESP32 devices running CSI firmware
to collect WiFi channel state information for human sensing.
"""

import time
import struct
import threading
import queue
from typing import Optional, Tuple, List, Dict, Any, Callable
from dataclasses import dataclass, field
import numpy as np
from loguru import logger

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    logger.warning("pyserial not available. Install with: pip install pyserial")


@dataclass
class CSIFrame:
    """Container for a single CSI measurement frame."""
    timestamp: float
    mac_address: str
    rssi: int
    channel: int
    bandwidth: int
    subcarrier_count: int
    amplitude: np.ndarray
    phase: np.ndarray
    raw_data: bytes = field(default=b'', repr=False)
    
    @property
    def complex_csi(self) -> np.ndarray:
        """Get CSI as complex numbers."""
        return self.amplitude * np.exp(1j * self.phase)


class CSIReceiver:
    """
    Receives CSI data from ESP32 via serial connection.
    
    Supports the ESP32-CSI-Tool format and Espressif esp-csi format.
    
    Features:
    - Auto-detection of ESP32 devices
    - Multiple parsing formats
    - Thread-safe async reception
    - Buffer management
    """
    
    def __init__(
        self,
        port: Optional[str] = None,
        baud_rate: int = 921600,
        timeout: float = 1.0,
        subcarriers: int = 52,
        auto_detect: bool = True,
    ):
        """
        Initialize CSI receiver.
        
        Args:
            port: Serial port (e.g., 'COM3' or '/dev/ttyUSB0')
            baud_rate: Serial baud rate
            timeout: Read timeout in seconds
            subcarriers: Expected number of subcarriers
            auto_detect: Auto-detect ESP32 port if not specified
        """
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.subcarriers = subcarriers
        self.auto_detect = auto_detect
        
        self._serial: Optional[serial.Serial] = None
        self._buffer: queue.Queue = queue.Queue(maxsize=1000)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        
        # Statistics
        self._frame_count = 0
        self._error_count = 0
        self._last_frame_time = 0.0
        self._start_time: Optional[float] = None
        
        # Callbacks
        self._callbacks: List[Callable[[CSIFrame], None]] = []
    
    def connect(self) -> bool:
        """
        Establish connection to ESP32.
        
        Returns:
            True if connection successful
        """
        if not SERIAL_AVAILABLE:
            logger.error("pyserial not available")
            return False
        
        try:
            # Auto-detect port if needed
            if self.port is None and self.auto_detect:
                self.port = self._detect_esp32_port()
                if self.port is None:
                    logger.error("No ESP32 device detected")
                    return False
            
            logger.info(f"Connecting to ESP32 on {self.port} at {self.baud_rate} baud...")
            
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            
            # Flush buffers
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
            
            # Wait for device to be ready
            time.sleep(0.5)
            
            self._start_time = time.time()
            logger.info(f"Connected to ESP32 on {self.port}")
            return True
            
        except serial.SerialException as e:
            logger.error(f"Serial connection failed: {e}")
            return False
    
    def _detect_esp32_port(self) -> Optional[str]:
        """Auto-detect ESP32 serial port."""
        ports = list(serial.tools.list_ports.comports())
        
        # Known ESP32 USB-Serial chip identifiers
        esp32_identifiers = [
            'CP210',  # Silicon Labs CP210x
            'CH340',  # CH340
            'CH341',  # CH341
            'FTDI',   # FTDI chips
            'USB Serial', # Generic
        ]
        
        for port in ports:
            description = f"{port.description} {port.manufacturer or ''}"
            
            for identifier in esp32_identifiers:
                if identifier.lower() in description.lower():
                    logger.info(f"Detected ESP32 on {port.device}: {port.description}")
                    return port.device
        
        logger.warning("No ESP32 device auto-detected")
        return None
    
    def start(self):
        """Start asynchronous CSI reception."""
        if self._running:
            logger.warning("Receiver already running")
            return
        
        if self._serial is None or not self._serial.is_open:
            if not self.connect():
                return
        
        self._running = True
        self._thread = threading.Thread(
            target=self._receive_loop,
            name="CSIReceiverThread",
            daemon=True,
        )
        self._thread.start()
        logger.info("CSI receiver started")
    
    def stop(self):
        """Stop CSI reception."""
        self._running = False
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        
        logger.info("CSI receiver stopped")
    
    def _receive_loop(self):
        """Main reception loop (runs in thread)."""
        line_buffer = ""
        
        while self._running:
            try:
                if self._serial is None or not self._serial.is_open:
                    time.sleep(0.1)
                    continue
                
                # Read line
                if self._serial.in_waiting > 0:
                    raw_line = self._serial.readline()
                    
                    try:
                        line = raw_line.decode('utf-8', errors='ignore').strip()
                    except:
                        continue
                    
                    if not line:
                        continue
                    
                    # Parse CSI frame
                    frame = self._parse_csi_line(line, raw_line)
                    
                    if frame is not None:
                        self._frame_count += 1
                        self._last_frame_time = time.time()
                        
                        # Queue frame
                        try:
                            self._buffer.put_nowait(frame)
                        except queue.Full:
                            self._buffer.get_nowait()
                            self._buffer.put_nowait(frame)
                        
                        # Notify callbacks
                        for callback in self._callbacks:
                            try:
                                callback(frame)
                            except Exception as e:
                                logger.error(f"Callback error: {e}")
                else:
                    time.sleep(0.001)  # Small delay when no data
                    
            except Exception as e:
                self._error_count += 1
                if self._error_count % 100 == 0:
                    logger.warning(f"Receive errors: {self._error_count}")
    
    def _parse_csi_line(self, line: str, raw: bytes) -> Optional[CSIFrame]:
        """
        Parse a CSI data line.
        
        Supports multiple formats:
        1. ESP32-CSI-Tool format: "CSI_DATA,mac,rssi,channel,... [csi_values]"
        2. esp-csi format: JSON or comma-separated
        """
        try:
            # ESP32-CSI-Tool format
            if line.startswith('CSI_DATA'):
                return self._parse_esp32_csi_tool_format(line)
            
            # Check for JSON format
            if line.startswith('{'):
                return self._parse_json_format(line)
            
            # Comma-separated format
            if ',' in line and line[0].isdigit():
                return self._parse_csv_format(line)
            
            return None
            
        except Exception as e:
            logger.debug(f"Parse error: {e}")
            return None
    
    def _parse_esp32_csi_tool_format(self, line: str) -> Optional[CSIFrame]:
        """Parse ESP32-CSI-Tool format."""
        parts = line.split(',')
        
        if len(parts) < 10:
            return None
        
        try:
            mac = parts[1]
            rssi = int(parts[2])
            channel = int(parts[3])
            
            # Find CSI data (usually in brackets)
            csi_start = line.find('[')
            csi_end = line.find(']')
            
            if csi_start != -1 and csi_end != -1:
                csi_str = line[csi_start+1:csi_end]
                csi_values = [int(x) for x in csi_str.split(',') if x.strip()]
            else:
                # CSI as remaining comma-separated values
                csi_values = [int(x) for x in parts[8:] if x.strip().lstrip('-').isdigit()]
            
            # Parse amplitude and phase from interleaved I/Q values
            amplitude, phase = self._parse_iq_to_amp_phase(csi_values)
            
            return CSIFrame(
                timestamp=time.time(),
                mac_address=mac,
                rssi=rssi,
                channel=channel,
                bandwidth=20,  # Default
                subcarrier_count=len(amplitude),
                amplitude=amplitude,
                phase=phase,
            )
            
        except Exception as e:
            logger.debug(f"ESP32-CSI-Tool parse error: {e}")
            return None
    
    def _parse_json_format(self, line: str) -> Optional[CSIFrame]:
        """Parse JSON format."""
        import json
        
        try:
            data = json.loads(line)
            
            csi_data = data.get('csi_data', data.get('data', []))
            amplitude, phase = self._parse_iq_to_amp_phase(csi_data)
            
            return CSIFrame(
                timestamp=time.time(),
                mac_address=data.get('mac', ''),
                rssi=data.get('rssi', 0),
                channel=data.get('channel', 0),
                bandwidth=data.get('bw', 20),
                subcarrier_count=len(amplitude),
                amplitude=amplitude,
                phase=phase,
            )
        except:
            return None
    
    def _parse_csv_format(self, line: str) -> Optional[CSIFrame]:
        """Parse generic CSV format."""
        parts = line.split(',')
        
        try:
            values = [int(x) for x in parts if x.strip().lstrip('-').isdigit()]
            
            if len(values) < 10:
                return None
            
            amplitude, phase = self._parse_iq_to_amp_phase(values)
            
            return CSIFrame(
                timestamp=time.time(),
                mac_address='',
                rssi=0,
                channel=0,
                bandwidth=20,
                subcarrier_count=len(amplitude),
                amplitude=amplitude,
                phase=phase,
            )
        except:
            return None
    
    def _parse_iq_to_amp_phase(
        self,
        iq_values: List[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert interleaved I/Q values to amplitude and phase."""
        if len(iq_values) < 2:
            return np.array([]), np.array([])
        
        # Interleaved I, Q, I, Q, ...
        i_values = np.array(iq_values[0::2], dtype=np.float32)
        q_values = np.array(iq_values[1::2], dtype=np.float32)
        
        # Calculate amplitude and phase
        amplitude = np.sqrt(i_values**2 + q_values**2)
        phase = np.arctan2(q_values, i_values)
        
        return amplitude, phase
    
    def read(self) -> Optional[CSIFrame]:
        """
        Read a CSI frame (blocking with timeout).
        
        Returns:
            CSIFrame or None if timeout
        """
        try:
            return self._buffer.get(timeout=self.timeout)
        except queue.Empty:
            return None
    
    def read_nowait(self) -> Optional[CSIFrame]:
        """
        Read a CSI frame (non-blocking).
        
        Returns:
            CSIFrame or None if no data available
        """
        try:
            return self._buffer.get_nowait()
        except queue.Empty:
            return None
    
    def read_all(self) -> List[CSIFrame]:
        """Read all available frames."""
        frames = []
        while not self._buffer.empty():
            try:
                frames.append(self._buffer.get_nowait())
            except queue.Empty:
                break
        return frames
    
    def close(self):
        """Close the serial connection."""
        self.stop()
        
        if self._serial is not None:
            try:
                self._serial.close()
            except:
                pass
            self._serial = None
        
        logger.info("CSI receiver closed")
    
    def add_callback(self, callback: Callable[[CSIFrame], None]):
        """Add frame callback."""
        self._callbacks.append(callback)
    
    def remove_callback(self, callback: Callable):
        """Remove frame callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)
    
    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._serial is not None and self._serial.is_open
    
    @property
    def frame_rate(self) -> float:
        """Get frames per second."""
        if self._start_time is None or self._frame_count == 0:
            return 0.0
        elapsed = time.time() - self._start_time
        return self._frame_count / elapsed if elapsed > 0 else 0.0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get receiver statistics."""
        return {
            'connected': self.is_connected,
            'port': self.port,
            'frames': self._frame_count,
            'errors': self._error_count,
            'frame_rate': self.frame_rate,
            'last_frame': self._last_frame_time,
            'buffer_size': self._buffer.qsize(),
        }
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


class CSISimulator:
    """
    Simulates CSI data for testing without hardware.
    
    Generates realistic CSI patterns based on configurable
    human presence and movement scenarios.
    """
    
    def __init__(
        self,
        subcarriers: int = 52,
        sample_rate: int = 100,
    ):
        """
        Initialize CSI simulator.
        
        Args:
            subcarriers: Number of subcarriers to simulate
            sample_rate: Samples per second
        """
        self.subcarriers = subcarriers
        self.sample_rate = sample_rate
        
        self._running = False
        self._buffer: queue.Queue = queue.Queue(maxsize=1000)
        self._thread: Optional[threading.Thread] = None
        
        # Simulation state
        self._human_present = False
        self._human_position = (0.5, 0.5)  # Normalized position
        self._human_moving = False
        
        # Noise parameters
        self._noise_level = 0.1
        self._base_amplitude = 50.0
    
    def start(self, scenario: str = "presence"):
        """Start simulation."""
        self._running = True
        self._thread = threading.Thread(
            target=self._simulate_loop,
            args=(scenario,),
            daemon=True,
        )
        self._thread.start()
        logger.info(f"CSI simulator started with scenario: {scenario}")
    
    def stop(self):
        """Stop simulation."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
    
    def _simulate_loop(self, scenario: str):
        """Main simulation loop."""
        interval = 1.0 / self.sample_rate
        t = 0.0
        
        while self._running:
            frame = self._generate_frame(t, scenario)
            
            try:
                self._buffer.put_nowait(frame)
            except queue.Full:
                self._buffer.get_nowait()
                self._buffer.put_nowait(frame)
            
            t += interval
            time.sleep(interval)
    
    def _generate_frame(self, t: float, scenario: str) -> CSIFrame:
        """Generate a simulated CSI frame."""
        # Base amplitude with frequency-dependent pattern
        freqs = np.linspace(0.1, 2.0, self.subcarriers)
        base = self._base_amplitude * (1 + 0.2 * np.sin(freqs * np.pi))
        
        if scenario == "empty":
            # Empty room - just noise
            amplitude = base + np.random.randn(self.subcarriers) * self._noise_level * 5
            
        elif scenario == "presence":
            # Static human presence - consistent pattern
            presence_pattern = 10 * np.sin(np.linspace(0, 4*np.pi, self.subcarriers))
            amplitude = base + presence_pattern + np.random.randn(self.subcarriers) * self._noise_level * 5
            
        elif scenario == "walking":
            # Walking human - temporal variation
            movement = 15 * np.sin(2 * np.pi * 0.5 * t + np.linspace(0, 2*np.pi, self.subcarriers))
            amplitude = base + movement + np.random.randn(self.subcarriers) * self._noise_level * 5
            
        elif scenario == "through_wall":
            # Through wall - attenuated signal
            attenuation = 0.5
            presence_pattern = 5 * np.sin(np.linspace(0, 4*np.pi, self.subcarriers))
            amplitude = attenuation * base + presence_pattern + np.random.randn(self.subcarriers) * self._noise_level * 10
            
        else:
            amplitude = base + np.random.randn(self.subcarriers) * self._noise_level * 5
        
        # Phase with temporal variation
        phase = np.linspace(0, 2*np.pi, self.subcarriers) + 0.1 * np.sin(2*np.pi*t)
        phase += np.random.randn(self.subcarriers) * 0.1
        
        return CSIFrame(
            timestamp=time.time(),
            mac_address="00:00:00:00:00:00",
            rssi=-50 + int(np.random.randn() * 5),
            channel=6,
            bandwidth=20,
            subcarrier_count=self.subcarriers,
            amplitude=np.clip(amplitude, 0, None).astype(np.float32),
            phase=phase.astype(np.float32),
        )
    
    def read(self) -> Optional[CSIFrame]:
        """Read a simulated frame."""
        try:
            return self._buffer.get(timeout=0.1)
        except queue.Empty:
            return None
    
    def set_human_presence(self, present: bool, position: Tuple[float, float] = (0.5, 0.5)):
        """Set simulated human presence state."""
        self._human_present = present
        self._human_position = position
    
    def close(self):
        """Stop simulator."""
        self.stop()
