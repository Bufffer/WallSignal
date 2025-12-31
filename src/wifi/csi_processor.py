"""
CSI Signal Processing Module.

Handles preprocessing, filtering, and feature extraction from
WiFi Channel State Information data.
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from collections import deque
from scipy import signal, fft
from scipy.ndimage import gaussian_filter1d
from loguru import logger


class CSIProcessor:
    """
    Processes raw CSI data for human sensing.
    
    Features:
    - Subcarrier filtering
    - Butterworth bandpass filtering
    - Phase unwrapping and sanitization
    - Doppler extraction
    - Feature preparation for ML models
    """
    
    def __init__(
        self,
        subcarriers: int = 52,
        sample_rate: int = 100,
        window_size: int = 100,
        stride: int = 10,
        use_amplitude: bool = True,
        use_phase: bool = True,
        use_doppler: bool = True,
        apply_filter: bool = True,
        filter_params: Optional[Dict] = None,
    ):
        """
        Initialize CSI processor.
        
        Args:
            subcarriers: Number of OFDM subcarriers
            sample_rate: CSI samples per second
            window_size: Samples per processing window
            stride: Window stride for sliding window
            use_amplitude: Include amplitude features
            use_phase: Include phase features
            use_doppler: Include Doppler features
            apply_filter: Apply bandpass filtering
            filter_params: Filter parameters dict
        """
        self.subcarriers = subcarriers
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.stride = stride
        self.use_amplitude = use_amplitude
        self.use_phase = use_phase
        self.use_doppler = use_doppler
        self.apply_filter = apply_filter
        
        # Filter parameters
        self.filter_params = filter_params or {
            'order': 4,
            'low': 0.5,
            'high': 20.0,
        }
        
        # Buffers for sliding window
        self._amplitude_buffer: deque = deque(maxlen=window_size)
        self._phase_buffer: deque = deque(maxlen=window_size)
        self._timestamp_buffer: deque = deque(maxlen=window_size)
        
        # Filter coefficients (will be initialized on first use)
        self._filter_b: Optional[np.ndarray] = None
        self._filter_a: Optional[np.ndarray] = None
        
        # Null subcarrier indices (DC and guard bands)
        self._null_indices = self._get_null_subcarrier_indices()
        
        # Statistics for normalization
        self._stats = {
            'amp_mean': None,
            'amp_std': None,
            'phase_mean': None,
            'phase_std': None,
        }
        
        self._init_filter()
    
    def _init_filter(self):
        """Initialize Butterworth bandpass filter."""
        if not self.apply_filter:
            return
        
        try:
            order = self.filter_params['order']
            low_freq = self.filter_params['low']
            high_freq = self.filter_params['high']
            nyquist = self.sample_rate / 2
            
            # Normalize frequencies
            low_norm = low_freq / nyquist
            high_norm = min(high_freq / nyquist, 0.99)
            
            # Design filter
            self._filter_b, self._filter_a = signal.butter(
                order, [low_norm, high_norm], btype='band'
            )
            
            logger.debug(f"Butterworth filter initialized: {low_freq}-{high_freq} Hz")
            
        except Exception as e:
            logger.warning(f"Filter initialization failed: {e}")
            self.apply_filter = False
    
    def _get_null_subcarrier_indices(self) -> np.ndarray:
        """Get indices of null subcarriers (DC, guard bands)."""
        # For 52 subcarriers (20 MHz bandwidth)
        # DC subcarrier at center, guard bands at edges
        if self.subcarriers == 52:
            # Remove DC (center) and pilot subcarriers
            null_indices = [0, 26, 27]  # Simplified
        elif self.subcarriers == 114:
            # For 40 MHz
            null_indices = list(range(0, 6)) + [58, 59, 60, 61] + list(range(113, 118))
        else:
            null_indices = [0, self.subcarriers // 2]
        
        return np.array(null_indices, dtype=int)
    
    def process_sample(
        self,
        csi_frame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a single CSI frame.
        
        Args:
            csi_frame: CSIFrame object with amplitude and phase
            
        Returns:
            Tuple of (processed_amplitude, processed_phase)
        """
        # Extract data
        amplitude = csi_frame.amplitude.copy()
        phase = csi_frame.phase.copy()
        timestamp = csi_frame.timestamp
        
        # Remove null subcarriers
        valid_mask = np.ones(len(amplitude), dtype=bool)
        for idx in self._null_indices:
            if idx < len(valid_mask):
                valid_mask[idx] = False
        
        if np.sum(valid_mask) > 10:  # Need enough valid subcarriers
            amplitude = amplitude[valid_mask]
            phase = phase[valid_mask]
        
        # Phase unwrapping
        phase = self._unwrap_phase(phase)
        
        # Remove outliers
        amplitude = self._remove_outliers(amplitude)
        
        # Add to buffer
        self._amplitude_buffer.append(amplitude)
        self._phase_buffer.append(phase)
        self._timestamp_buffer.append(timestamp)
        
        return amplitude, phase
    
    def _unwrap_phase(self, phase: np.ndarray) -> np.ndarray:
        """Unwrap phase to remove 2π discontinuities."""
        return np.unwrap(phase)
    
    def _remove_outliers(
        self,
        data: np.ndarray,
        threshold: float = 3.0,
    ) -> np.ndarray:
        """Remove outliers using z-score method."""
        mean = np.mean(data)
        std = np.std(data) + 1e-6
        
        z_scores = np.abs((data - mean) / std)
        outliers = z_scores > threshold
        
        if np.any(outliers):
            # Replace outliers with interpolated values
            data[outliers] = mean
        
        return data
    
    def has_window(self) -> bool:
        """Check if we have enough samples for a window."""
        return len(self._amplitude_buffer) >= self.window_size
    
    def get_window(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current window of CSI data.
        
        Returns:
            Tuple of (amplitude_window, phase_window)
            Shape: (window_size, n_subcarriers)
        """
        if not self.has_window():
            return None, None
        
        amplitude_window = np.array(list(self._amplitude_buffer))
        phase_window = np.array(list(self._phase_buffer))
        
        # Apply filtering if enabled
        if self.apply_filter and self._filter_b is not None:
            amplitude_window = self._apply_filter(amplitude_window)
            phase_window = self._apply_filter(phase_window)
        
        return amplitude_window, phase_window
    
    def _apply_filter(self, data: np.ndarray) -> np.ndarray:
        """Apply Butterworth filter to 2D data."""
        filtered = np.zeros_like(data)
        
        # Filter each subcarrier independently
        for i in range(data.shape[1]):
            try:
                filtered[:, i] = signal.filtfilt(
                    self._filter_b, self._filter_a, data[:, i]
                )
            except:
                filtered[:, i] = data[:, i]
        
        return filtered
    
    def get_features(
        self,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract feature tensor from current window.
        
        Returns:
            Feature array for ML model input
            Shape: (channels, window_size, n_subcarriers) or similar
        """
        amp_window, phase_window = self.get_window()
        
        if amp_window is None:
            return None
        
        features = []
        
        # Amplitude features
        if self.use_amplitude:
            amp_features = amp_window.copy()
            
            if normalize:
                amp_features = self._normalize(amp_features, 'amplitude')
            
            features.append(amp_features)
        
        # Phase features
        if self.use_phase:
            phase_features = phase_window.copy()
            
            # Use phase difference for better signal
            phase_diff = np.diff(phase_features, axis=0)
            # Pad to maintain shape
            phase_diff = np.vstack([phase_diff, phase_diff[-1:]])
            
            if normalize:
                phase_diff = self._normalize(phase_diff, 'phase')
            
            features.append(phase_diff)
        
        # Doppler features
        if self.use_doppler:
            doppler = self._compute_doppler(amp_window)
            
            if normalize:
                doppler = self._normalize(doppler, 'doppler')
            
            features.append(doppler)
        
        # Stack into tensor (channels, time, freq)
        feature_tensor = np.stack(features, axis=0)
        
        return feature_tensor.astype(np.float32)
    
    def _normalize(
        self,
        data: np.ndarray,
        feature_type: str,
    ) -> np.ndarray:
        """Normalize features to zero mean, unit variance."""
        mean = np.mean(data)
        std = np.std(data) + 1e-6
        
        # Update running statistics
        key_mean = f'{feature_type}_mean'
        key_std = f'{feature_type}_std'
        
        if self._stats[key_mean] is None:
            self._stats[key_mean] = mean
            self._stats[key_std] = std
        else:
            # Exponential moving average
            alpha = 0.1
            self._stats[key_mean] = alpha * mean + (1 - alpha) * self._stats[key_mean]
            self._stats[key_std] = alpha * std + (1 - alpha) * self._stats[key_std]
        
        return (data - self._stats[key_mean]) / self._stats[key_std]
    
    def _compute_doppler(self, amplitude: np.ndarray) -> np.ndarray:
        """
        Compute Doppler shift using FFT along time axis.
        
        Returns:
            Doppler spectrogram (time, freq, doppler_bins)
        """
        n_time, n_freq = amplitude.shape
        
        # Compute FFT along time axis for each subcarrier
        doppler = np.abs(fft.fft(amplitude, axis=0))
        
        # Take only positive frequencies
        doppler = doppler[:n_time // 2, :]
        
        # Resize to match original time dimension
        doppler = np.repeat(doppler, 2, axis=0)[:n_time, :]
        
        return doppler
    
    def compute_statistics(
        self,
        amplitude: Optional[np.ndarray] = None,
        phase: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Compute statistical features from CSI window.
        
        Returns:
            Dictionary of statistical features
        """
        if amplitude is None:
            amplitude, phase = self.get_window()
        
        if amplitude is None:
            return {}
        
        stats = {}
        
        # Amplitude statistics
        stats['amp_mean'] = float(np.mean(amplitude))
        stats['amp_std'] = float(np.std(amplitude))
        stats['amp_max'] = float(np.max(amplitude))
        stats['amp_min'] = float(np.min(amplitude))
        stats['amp_range'] = stats['amp_max'] - stats['amp_min']
        
        # Temporal variance (motion indicator)
        temporal_var = np.var(amplitude, axis=0)
        stats['temporal_var_mean'] = float(np.mean(temporal_var))
        stats['temporal_var_max'] = float(np.max(temporal_var))
        
        # Frequency variance (spatial indicator)
        freq_var = np.var(amplitude, axis=1)
        stats['freq_var_mean'] = float(np.mean(freq_var))
        
        # Phase statistics
        if phase is not None:
            phase_diff = np.diff(phase, axis=0)
            stats['phase_diff_mean'] = float(np.mean(np.abs(phase_diff)))
            stats['phase_diff_std'] = float(np.std(phase_diff))
        
        return stats
    
    def detect_presence_simple(
        self,
        threshold: float = 5.0,
    ) -> Tuple[bool, float]:
        """
        Simple presence detection using variance.
        
        Args:
            threshold: Variance threshold for presence
            
        Returns:
            Tuple of (is_present, confidence)
        """
        stats = self.compute_statistics()
        
        if not stats:
            return False, 0.0
        
        temporal_var = stats.get('temporal_var_mean', 0)
        
        is_present = temporal_var > threshold
        confidence = min(temporal_var / (threshold * 2), 1.0)
        
        return is_present, confidence
    
    def estimate_position_simple(
        self,
        grid_size: Tuple[int, int] = (8, 8),
    ) -> np.ndarray:
        """
        Simple position estimation using subcarrier amplitude pattern.
        
        Returns:
            Position heatmap of shape (grid_h, grid_w)
        """
        amplitude, _ = self.get_window()
        
        if amplitude is None:
            return np.zeros(grid_size)
        
        # Use temporal variance across subcarriers as position indicator
        variance = np.var(amplitude, axis=0)
        
        # Reshape to 2D grid (simplified mapping)
        n_subcarriers = len(variance)
        target_size = grid_size[0] * grid_size[1]
        
        # Interpolate to grid size
        from scipy.ndimage import zoom
        
        # Make 1D variance into pseudo-2D
        side = int(np.sqrt(n_subcarriers)) + 1
        padded = np.zeros(side * side)
        padded[:n_subcarriers] = variance
        var_2d = padded.reshape(side, side)
        
        # Resize to target grid
        zoom_factors = (grid_size[0] / side, grid_size[1] / side)
        heatmap = zoom(var_2d, zoom_factors, order=1)
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-6)
        
        # Apply Gaussian smoothing
        heatmap = gaussian_filter1d(gaussian_filter1d(heatmap, 1, axis=0), 1, axis=1)
        
        return heatmap.astype(np.float32)
    
    def reset(self):
        """Reset processor state."""
        self._amplitude_buffer.clear()
        self._phase_buffer.clear()
        self._timestamp_buffer.clear()
        
        self._stats = {
            'amp_mean': None,
            'amp_std': None,
            'phase_mean': None,
            'phase_std': None,
        }
    
    def get_buffer_status(self) -> Dict[str, Any]:
        """Get buffer status."""
        return {
            'samples': len(self._amplitude_buffer),
            'window_size': self.window_size,
            'ready': self.has_window(),
            'fill_ratio': len(self._amplitude_buffer) / self.window_size,
        }
