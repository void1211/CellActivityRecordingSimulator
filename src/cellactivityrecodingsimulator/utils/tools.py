"""Utility functions for signal processing and file operations."""

from pathlib import Path
import logging
import numpy as np
from scipy.signal import butter, filtfilt
from typing import List, Union


def make_save_dir(path: Path) -> Path:
    """Create save directory if it doesn't exist.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def add_spike_to_signal(
    signal: Union[np.ndarray, List[float]],
    spike_times: List[int],
    spike_template: List[float],
    spike_amp_list: List[float],
) -> np.ndarray:
    """Add spikes to a signal.
    
    Args:
        signal: Base signal array or list
        spike_times: List of spike times (in samples)
        spike_template: Spike template waveform
        spike_amp_list: List of spike amplitudes
        
    Returns:
        Signal array with spikes added
    """
    # Convert to numpy array
    if isinstance(signal, list):
        signal = np.array(signal, dtype=np.float64)
    else:
        if signal.dtype != np.float64:
            signal = signal.astype(np.float64)
    
    # Skip if template is empty
    if len(spike_template) == 0:
        return signal
    
    # Calculate peak position
    if np.min(spike_template) < 0 and abs(np.min(spike_template)) > abs(np.max(spike_template)):
        peak = np.argmin(spike_template)
    else:
        peak = np.argmax(spike_template)
    
    # Add spikes
    for spike_time, spike_amp in zip(spike_times, spike_amp_list):
        start = int(spike_time - peak)
        end = int(start + len(spike_template))
        if 0 <= start and end <= len(signal):
            signal[start:end] += spike_amp * spike_template
    
    return signal


def filter_signal(
    signal: np.ndarray,
    fs: float,
    low_cutoff_freq: float,
    high_cutoff_freq: float,
) -> np.ndarray:
    """Apply bandpass filter to signal.
    
    Args:
        signal: Input signal array
        fs: Sampling frequency
        low_cutoff_freq: Low cutoff frequency
        high_cutoff_freq: High cutoff frequency
        
    Returns:
        Filtered signal array
    """
    min_length = 50  # Minimum signal length for filtering
    
    if len(signal) < min_length:
        logging.warning(
            f"Signal too short ({len(signal)} samples). Skipping filtering."
        )
        return signal
    
    try:
        b, a = butter(
            2,
            [low_cutoff_freq / (fs / 2), high_cutoff_freq / (fs / 2)],
            btype='bandpass',
        )
        filtered_signal = filtfilt(b, a, signal)
        return filtered_signal
    except ValueError as e:
        logging.warning(f"Filtering error: {e}. Returning original signal.")
        return signal
