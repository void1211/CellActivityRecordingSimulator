"""Contact model representing a recording site/electrode."""

from typing import Optional, Union
import numpy as np

from .base import BaseObject
from .unit import Unit
from ..utils.tools import filter_signal


class Contact(BaseObject):
    """Represents a recording contact (electrode site).
    
    Attributes:
        id: Contact identifier
        signal_spike: Spike signal component
        signal_drift: Drift signal component
        signal_power: Power line noise signal component
        signal_background: Background noise signal component
    """
    
    def __init__(
        self,
        contact_id: int = 0,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
    ) -> None:
        """Initialize a Contact.
        
        Args:
            contact_id: Contact identifier
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
        """
        super().__init__(x, y, z)
        self.id = contact_id
        self.signal_spike: np.ndarray = np.array([])
        self.signal_drift: np.ndarray = np.array([])
        self.signal_power: np.ndarray = np.array([])
        self.signal_background: np.ndarray = np.array([])

    def __str__(self) -> str:
        return f"Contact{self.id}, [{self.x},{self.y},{self.z}]"

    def __repr__(self) -> str:
        return self.__str__()

    @classmethod
    def create(
        cls,
        contact_id: int,
        x: float,
        y: float,
        z: float,
        duration_samples: int = 0,
    ) -> "Contact":
        """Create a new Contact instance.
        
        Args:
            contact_id: Contact identifier
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
            duration_samples: Initial signal length (optional)
            
        Returns:
            New Contact instance
        """
        contact = cls(contact_id=contact_id, x=x, y=y, z=z)
        if duration_samples > 0:
            contact.signal_spike = np.zeros(duration_samples, dtype=np.float64)
            contact.signal_drift = np.zeros(duration_samples, dtype=np.float64)
            contact.signal_power = np.zeros(duration_samples, dtype=np.float64)
            contact.signal_background = np.zeros(duration_samples, dtype=np.float64)
        return contact

    def set_signal(
        self,
        signal_type: str,
        signal: Union[np.ndarray, list],
        dtype: type = np.float64,
    ) -> None:
        """Set a signal component.
        
        Args:
            signal_type: Type of signal ('spike', 'drift', 'power', 'background', 'raw', 'noise', 'filtered')
            signal: Signal array or list
            dtype: Data type for conversion
        """
        valid_types = ["spike", "drift", "power", "background", "raw", "noise", "filtered"]
        if signal_type not in valid_types:
            raise ValueError(f"Invalid signal type: {signal_type}. Must be one of {valid_types}")

        if isinstance(signal, list):
            signal = np.array(signal, dtype=dtype)
        else:
            signal = signal.astype(dtype)

        if signal_type == "spike":
            self.signal_spike = signal
        elif signal_type == "drift":
            self.signal_drift = signal
        elif signal_type == "power":
            self.signal_power = signal
        elif signal_type == "background":
            self.signal_background = signal
        elif signal_type == "raw":
            self.signal_raw = signal
        elif signal_type == "noise":
            self.signal_noise = signal
        elif signal_type == "filtered":
            self.signal_filtered = signal

    def get_signal(
        self,
        signal_type: str,
        fs: Optional[float] = None,
    ) -> np.ndarray:
        """Get a signal component.
        
        Args:
            signal_type: Type of signal ('spike', 'drift', 'power', 'background', 'raw', 'filtered', 'noise')
            fs: Sampling frequency (required for 'filtered')
            
        Returns:
            Signal array
        """
        valid_types = ["spike", "drift", "power", "background", "raw", "filtered", "noise"]
        if signal_type not in valid_types:
            raise ValueError(f"Invalid signal type: {signal_type}. Must be one of {valid_types}")

        if signal_type == "spike":
            return np.array(self.signal_spike)
        elif signal_type == "drift":
            return np.array(self.signal_drift)
        elif signal_type == "power":
            return np.array(self.signal_power)
        elif signal_type == "background":
            return np.array(self.signal_background)
        elif signal_type == "raw":
            return np.array(self._combine_signals([
                self.get_signal("spike"),
                self.get_signal("drift"),
                self.get_signal("power"),
                self.get_signal("background"),
            ]))
        elif signal_type == "filtered":
            if fs is None:
                raise ValueError("fs is required for filtered signal")
            signal = self.get_signal("raw")
            return filter_signal(signal, fs, 300, 3000)
        elif signal_type == "noise":
            return np.array(self._combine_signals([
                self.get_signal("drift"),
                self.get_signal("power"),
                self.get_signal("background"),
            ]))

    def _combine_signals(self, signals: list[np.ndarray]) -> np.ndarray:
        """Combine multiple signals.
        
        Args:
            signals: List of signal arrays
            
        Returns:
            Combined signal array
        """
        # Filter out empty signals
        valid_signals = [s for s in signals if len(s) > 0]
        
        if not valid_signals:
            return np.array([])
        
        # Ensure all signals have the same length
        max_length = max(len(s) for s in valid_signals)
        
        # Pad shorter signals with zeros
        padded_signals = []
        for s in valid_signals:
            if len(s) < max_length:
                padded = np.zeros(max_length)
                padded[:len(s)] = s
                padded_signals.append(padded)
            else:
                padded_signals.append(s)
        
        return sum(padded_signals)

    def add_spikes(
        self,
        unit: Unit,
        settings: Union[dict, "Settings"],
    ) -> None:
        """Add spikes from a unit to the contact signal.
        
        Args:
            unit: Unit object
            settings: Settings object or dict
        """
        if hasattr(settings, "to_dict"):
            settings = settings.to_dict()
        
        # Initialize signal if empty
        if len(self.signal_spike) == 0:
            duration_samples = int(settings["baseSettings"]["duration"] * settings["baseSettings"]["fs"])
            signal = np.zeros(duration_samples, dtype=np.float64)
        else:
            signal = self.get_signal("spike").astype(np.float64)

        spike_temp = unit.template_object.get_template()
        spike_times = unit.spike_time_list
        from ..utils.calculation import (
            calculate_scaled_spike_amplitude,
            calculate_distance_two_objects,
        )
        spike_amp_list = calculate_scaled_spike_amplitude(
            unit.spike_amp_list,
            calculate_distance_two_objects(unit, self),
            settings["spikeSettings"]["attenTime"],
        )
        
        # Calculate peak position
        if np.min(spike_temp) < 0 and abs(np.min(spike_temp)) > abs(np.max(spike_temp)):
            peak = np.argmin(spike_temp)
        else:
            peak = np.argmax(spike_temp)
        
        # Add spikes to signal
        for spike_time, spike_amp in zip(spike_times, spike_amp_list):
            start = int(spike_time - peak)
            end = int(start + len(spike_temp))
            if 0 <= start and end <= len(signal):
                signal[start:end] += spike_amp * spike_temp
        
        self.set_signal("spike", signal)

    def to_dict(self) -> dict:
        """Convert contact to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "spike": self.get_signal("spike").tolist(),
            "drift": self.get_signal("drift").tolist(),
            "power": self.get_signal("power").tolist(),
            "background": self.get_signal("background").tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Contact":
        """Create contact from dictionary.
        
        Args:
            data: Dictionary representation
            
        Returns:
            Contact instance
        """
        contact = cls.create(
            contact_id=data.get("id", 0),
            x=data.get("x", 0),
            y=data.get("y", 0),
            z=data.get("z", 0),
        )
        contact.set_signal("spike", data.get("spike", np.array([])))
        contact.set_signal("drift", data.get("drift", np.array([])))
        contact.set_signal("power", data.get("power", np.array([])))
        contact.set_signal("background", data.get("background", np.array([])))
        return contact
