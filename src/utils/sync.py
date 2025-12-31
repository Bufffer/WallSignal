"""
Data Synchronization Utilities.

Handles temporal alignment between camera and WiFi data streams.
"""

import time
from typing import Optional, Tuple, List, Dict, Any
from collections import deque
from dataclasses import dataclass
import numpy as np
from loguru import logger


@dataclass
class TimestampedData:
    """Container for timestamped sensor data."""
    timestamp: float
    data: Any
    source: str  # 'camera' or 'wifi'


class DataSynchronizer:
    """
    Synchronizes data from multiple sensor streams.
    
    Uses timestamp matching with configurable tolerance to
    align camera and WiFi data for fusion.
    """
    
    def __init__(
        self,
        max_offset_ms: float = 100.0,
        buffer_size: int = 100,
        interpolate: bool = False,
    ):
        """
        Initialize synchronizer.
        
        Args:
            max_offset_ms: Maximum timestamp offset for matching (ms)
            buffer_size: Size of data buffers
            interpolate: Whether to interpolate WiFi data
        """
        self.max_offset_ms = max_offset_ms
        self.max_offset_sec = max_offset_ms / 1000.0
        self.buffer_size = buffer_size
        self.interpolate = interpolate
        
        # Buffers for each modality
        self._camera_buffer: deque = deque(maxlen=buffer_size)
        self._wifi_buffer: deque = deque(maxlen=buffer_size)
        
        # Time offset estimation
        self._time_offsets: deque = deque(maxlen=100)
        self._estimated_offset: float = 0.0
        
        # Statistics
        self._sync_count = 0
        self._miss_count = 0
    
    def add_camera_data(self, data, timestamp: Optional[float] = None):
        """Add camera data to buffer."""
        if timestamp is None:
            timestamp = time.time()
        
        self._camera_buffer.append(TimestampedData(
            timestamp=timestamp,
            data=data,
            source='camera',
        ))
    
    def add_wifi_data(self, data, timestamp: Optional[float] = None):
        """Add WiFi data to buffer."""
        if timestamp is None:
            timestamp = time.time()
        
        self._wifi_buffer.append(TimestampedData(
            timestamp=timestamp,
            data=data,
            source='wifi',
        ))
    
    def synchronize(self, camera_data=None, wifi_data=None):
        """
        Synchronize camera and WiFi data.
        
        Uses the newer of the two data sources as reference
        and finds the best match from the other.
        
        Args:
            camera_data: SensorData with camera info
            wifi_data: SensorData with WiFi info
            
        Returns:
            Merged/synchronized sensor data
        """
        if camera_data is None and wifi_data is None:
            return None
        
        if camera_data is None:
            return wifi_data
        
        if wifi_data is None:
            return camera_data
        
        # Calculate time difference
        time_diff = abs(camera_data.timestamp - wifi_data.timestamp)
        
        # Check if within tolerance
        if time_diff <= self.max_offset_sec:
            self._sync_count += 1
            
            # Update time offset estimate
            offset = camera_data.timestamp - wifi_data.timestamp
            self._time_offsets.append(offset)
            self._estimated_offset = np.mean(list(self._time_offsets))
            
            # Merge data - prefer camera for most fields
            return self._merge_data(camera_data, wifi_data)
        else:
            self._miss_count += 1
            
            # Return the more recent one
            if camera_data.timestamp > wifi_data.timestamp:
                return camera_data
            else:
                return wifi_data
    
    def _merge_data(self, camera_data, wifi_data):
        """Merge camera and WiFi sensor data."""
        # Create merged data using camera as base
        merged = camera_data
        
        # Add WiFi-specific fields
        merged.csi_amplitude = wifi_data.csi_amplitude
        merged.csi_phase = wifi_data.csi_phase
        merged.csi_features = wifi_data.csi_features
        merged.wifi_presence = wifi_data.wifi_presence
        merged.wifi_position = wifi_data.wifi_position
        merged.wifi_activity = wifi_data.wifi_activity
        
        return merged
    
    def find_matching_wifi(
        self,
        camera_timestamp: float,
    ) -> Optional[TimestampedData]:
        """
        Find WiFi data matching a camera timestamp.
        
        Args:
            camera_timestamp: Camera frame timestamp
            
        Returns:
            Matching WiFi data or None
        """
        if not self._wifi_buffer:
            return None
        
        # Adjust for estimated offset
        target_time = camera_timestamp - self._estimated_offset
        
        best_match = None
        best_diff = float('inf')
        
        for wifi_data in self._wifi_buffer:
            diff = abs(wifi_data.timestamp - target_time)
            
            if diff < best_diff and diff <= self.max_offset_sec:
                best_diff = diff
                best_match = wifi_data
        
        return best_match
    
    def find_matching_camera(
        self,
        wifi_timestamp: float,
    ) -> Optional[TimestampedData]:
        """
        Find camera data matching a WiFi timestamp.
        
        Args:
            wifi_timestamp: WiFi sample timestamp
            
        Returns:
            Matching camera data or None
        """
        if not self._camera_buffer:
            return None
        
        # Adjust for estimated offset
        target_time = wifi_timestamp + self._estimated_offset
        
        best_match = None
        best_diff = float('inf')
        
        for camera_data in self._camera_buffer:
            diff = abs(camera_data.timestamp - target_time)
            
            if diff < best_diff and diff <= self.max_offset_sec:
                best_diff = diff
                best_match = camera_data
        
        return best_match
    
    def get_synchronized_pairs(
        self,
        clear_after: bool = True,
    ) -> List[Tuple[TimestampedData, TimestampedData]]:
        """
        Get all synchronized camera-WiFi pairs from buffers.
        
        Args:
            clear_after: Clear matched data from buffers
            
        Returns:
            List of (camera_data, wifi_data) tuples
        """
        pairs = []
        matched_camera_indices = set()
        matched_wifi_indices = set()
        
        camera_list = list(self._camera_buffer)
        wifi_list = list(self._wifi_buffer)
        
        for i, cam_data in enumerate(camera_list):
            target_time = cam_data.timestamp - self._estimated_offset
            
            best_j = None
            best_diff = float('inf')
            
            for j, wifi_data in enumerate(wifi_list):
                if j in matched_wifi_indices:
                    continue
                
                diff = abs(wifi_data.timestamp - target_time)
                
                if diff < best_diff and diff <= self.max_offset_sec:
                    best_diff = diff
                    best_j = j
            
            if best_j is not None:
                pairs.append((cam_data, wifi_list[best_j]))
                matched_camera_indices.add(i)
                matched_wifi_indices.add(best_j)
        
        if clear_after:
            # Remove matched items from buffers
            self._camera_buffer = deque(
                [d for i, d in enumerate(camera_list) if i not in matched_camera_indices],
                maxlen=self.buffer_size
            )
            self._wifi_buffer = deque(
                [d for i, d in enumerate(wifi_list) if i not in matched_wifi_indices],
                maxlen=self.buffer_size
            )
        
        return pairs
    
    def get_stats(self) -> Dict[str, Any]:
        """Get synchronization statistics."""
        total = self._sync_count + self._miss_count
        sync_rate = self._sync_count / total if total > 0 else 0.0
        
        return {
            'synced': self._sync_count,
            'missed': self._miss_count,
            'sync_rate': sync_rate,
            'estimated_offset_ms': self._estimated_offset * 1000,
            'camera_buffer_size': len(self._camera_buffer),
            'wifi_buffer_size': len(self._wifi_buffer),
        }
    
    def reset(self):
        """Reset synchronizer state."""
        self._camera_buffer.clear()
        self._wifi_buffer.clear()
        self._time_offsets.clear()
        self._estimated_offset = 0.0
        self._sync_count = 0
        self._miss_count = 0


class NTPSync:
    """
    Network Time Protocol synchronization helper.
    
    For precise cross-device time alignment.
    """
    
    def __init__(self, ntp_server: str = "pool.ntp.org"):
        self.ntp_server = ntp_server
        self._offset: float = 0.0
        self._last_sync: float = 0.0
    
    def sync(self) -> bool:
        """
        Synchronize with NTP server.
        
        Returns:
            True if sync successful
        """
        try:
            import ntplib
            
            client = ntplib.NTPClient()
            response = client.request(self.ntp_server, version=3)
            
            self._offset = response.offset
            self._last_sync = time.time()
            
            logger.info(f"NTP sync successful. Offset: {self._offset*1000:.2f}ms")
            return True
            
        except ImportError:
            logger.warning("ntplib not installed. NTP sync unavailable.")
            return False
        except Exception as e:
            logger.error(f"NTP sync failed: {e}")
            return False
    
    def get_synced_time(self) -> float:
        """Get NTP-synchronized timestamp."""
        return time.time() + self._offset
    
    @property
    def offset(self) -> float:
        """Get current offset in seconds."""
        return self._offset


class CrossCorrelationSync:
    """
    Cross-correlation based synchronization.
    
    Aligns signals by finding the lag that maximizes correlation.
    """
    
    @staticmethod
    def find_lag(
        signal1: np.ndarray,
        signal2: np.ndarray,
        max_lag: int = 100,
    ) -> int:
        """
        Find optimal lag between two signals using cross-correlation.
        
        Args:
            signal1: First signal
            signal2: Second signal
            max_lag: Maximum lag to consider
            
        Returns:
            Optimal lag (positive = signal2 leads)
        """
        # Ensure signals are 1D
        if signal1.ndim > 1:
            signal1 = signal1.flatten()
        if signal2.ndim > 1:
            signal2 = signal2.flatten()
        
        # Normalize
        signal1 = (signal1 - np.mean(signal1)) / (np.std(signal1) + 1e-6)
        signal2 = (signal2 - np.mean(signal2)) / (np.std(signal2) + 1e-6)
        
        # Cross-correlation
        correlation = np.correlate(signal1, signal2, mode='full')
        
        # Find peak within allowed lag range
        center = len(correlation) // 2
        search_start = max(0, center - max_lag)
        search_end = min(len(correlation), center + max_lag)
        
        peak_idx = search_start + np.argmax(correlation[search_start:search_end])
        lag = peak_idx - center
        
        return lag
    
    @staticmethod
    def align_signals(
        signal1: np.ndarray,
        signal2: np.ndarray,
        lag: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align two signals using the specified lag.
        
        Returns:
            Tuple of aligned signals (same length)
        """
        if lag > 0:
            # signal2 leads, shift signal1
            signal1 = signal1[lag:]
            signal2 = signal2[:-lag] if lag < len(signal2) else signal2[:1]
        elif lag < 0:
            # signal1 leads, shift signal2
            lag = abs(lag)
            signal2 = signal2[lag:]
            signal1 = signal1[:-lag] if lag < len(signal1) else signal1[:1]
        
        # Truncate to same length
        min_len = min(len(signal1), len(signal2))
        return signal1[:min_len], signal2[:min_len]
