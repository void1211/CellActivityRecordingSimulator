"""Unit model representing a single cell/neuron."""

from typing import List, Optional, Union
import numpy as np

from .base import BaseObject
from ..generators.template import BaseTemplate


class Unit(BaseObject):
    """Represents a single neural unit (cell) with spike activity.
    
    Attributes:
        id: Unit identifier
        group: Group identifier for the unit
        spike_time_list: List of spike times (in samples)
        spike_amp_list: List of spike amplitudes
        template_object: Template object for spike waveform
        signal: Generated signal array for this unit
    """
    
    def __init__(
        self,
        unit_id: int = 0,
        group: int = 0,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
    ) -> None:
        """Initialize a Unit.
        
        Args:
            unit_id: Unit identifier
            group: Group identifier
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
        """
        super().__init__(x, y, z)
        self.id = unit_id
        self.group = group
        self.spike_time_list: List[int] = []
        self.spike_amp_list: List[float] = []
        self.template_object: BaseTemplate = BaseTemplate()
        self.signal: np.ndarray = np.array([])

    def __str__(self) -> str:
        return f"Unit{self.id}({self.group}), [{self.x},{self.y},{self.z}]"

    def __repr__(self) -> str:
        return self.__str__()

    @classmethod
    def create(
        cls,
        unit_id: int,
        group: int,
        x: float,
        y: float,
        z: float,
    ) -> "Unit":
        """Create a new Unit instance.
        
        Args:
            unit_id: Unit identifier
            group: Group identifier
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
            
        Returns:
            New Unit instance
        """
        return cls(unit_id=unit_id, group=group, x=x, y=y, z=z)

    def set_spike_times(
        self,
        spike_times: Optional[List[int]] = None,
        settings: Optional[Union[dict, "Settings"]] = None,
    ) -> None:
        """Set spike times for the unit.
        
        Args:
            spike_times: Pre-computed spike times (in samples)
            settings: Settings object or dict for generating spike times
        """
        if spike_times is not None:
            self.spike_time_list = spike_times
        elif settings is not None:
            self.spike_time_list = self._generate_spike_times(settings)
        else:
            raise ValueError("Either spike_times or settings must be provided")

    @staticmethod
    def _generate_spike_times(settings: Union[dict, "Settings"]) -> List[int]:
        """Generate spike times based on settings.
        
        Args:
            settings: Settings object or dict
            
        Returns:
            List of spike times in samples
        """
        if hasattr(settings, "to_dict"):
            settings = settings.to_dict()
        
        duration = settings["baseSettings"]["duration"]
        fs = settings["baseSettings"]["fs"]
        rp = settings["spikeSettings"]["refractoryPeriod"]
        rate = settings["spikeSettings"]["rate"]
        duration_samples = int(duration * fs)

        if rp > 0:
            # With refractory period
            spike_times: List[int] = []
            current_time = 0.0
            
            while current_time < duration_samples:
                current_time += rp * fs / 1000 + np.random.exponential(1 / rate) * fs
                if current_time < duration_samples:
                    spike_times.append(int(current_time))
            
            return spike_times
        else:
            # Without refractory period
            isi = np.ceil(np.random.exponential(1 / rate, size=10000) * fs)
            spike_times = np.cumsum(isi)
            return spike_times[spike_times < duration_samples].tolist()

    def set_amplitudes(
        self,
        amplitudes: Optional[List[float]] = None,
        settings: Optional[Union[dict, "Settings"]] = None,
    ) -> None:
        """Set spike amplitudes for the unit.
        
        Args:
            amplitudes: Pre-computed spike amplitudes
            settings: Settings object or dict for generating amplitudes
        """
        if amplitudes is not None:
            self.spike_amp_list = amplitudes
        elif settings is not None:
            self.spike_amp_list = self._generate_spike_amplitudes(settings)
        else:
            raise ValueError("Either amplitudes or settings must be provided")

    def _generate_spike_amplitudes(
        self, settings: Union[dict, "Settings"]
    ) -> List[float]:
        """Generate spike amplitudes based on settings.
        
        Args:
            settings: Settings object or dict
            
        Returns:
            List of spike amplitudes
        """
        if hasattr(settings, "to_dict"):
            settings = settings.to_dict()
        
        amp_min = settings["spikeSettings"]["amplitudeMin"]
        amp_max = settings["spikeSettings"]["amplitudeMax"]
        num_spikes = len(self.spike_time_list)
        amp_list = np.random.uniform(amp_min, amp_max, size=num_spikes).tolist()
        return amp_list

    def get_template_object(self) -> BaseTemplate:
        """Get the template object.
        
        Returns:
            Template object
        """
        return self.template_object

    def set_template_object(
        self,
        template: Optional[BaseTemplate] = None,
        settings: Optional[Union[dict, "Settings"]] = None,
    ) -> None:
        """Set the template object.
        
        Args:
            template: Pre-computed template object
            settings: Settings object or dict for generating template
        """
        if template is not None:
            self.template_object = template
        elif settings is not None:
            self.template_object = BaseTemplate.generate(settings)
        else:
            raise ValueError("Either template or settings must be provided")

    def get_spike_times(self) -> List[int]:
        """Get spike times.
        
        Returns:
            List of spike times in samples
        """
        return self.spike_time_list

    def get_spike_amplitudes(self) -> List[float]:
        """Get spike amplitudes.
        
        Returns:
            List of spike amplitudes
        """
        return self.spike_amp_list

    def get_template(self) -> np.ndarray:
        """Get the template waveform.
        
        Returns:
            Template waveform array
        """
        return self.template_object.get_template()

    def set_signal(self, signal: Union[np.ndarray, List[float]]) -> None:
        """Set the generated signal.
        
        Args:
            signal: Signal array or list
        """
        if isinstance(signal, list):
            signal = np.array(signal)
        self.signal = signal

    def get_signal(self) -> np.ndarray:
        """Get the generated signal.
        
        Returns:
            Signal array
        """
        return np.array(self.signal)

    def generate_signal(self, settings: Union[dict, "Settings"]) -> np.ndarray:
        """Generate the signal for this unit.
        
        Args:
            settings: Settings object or dict
            
        Returns:
            Generated signal array
        """
        if hasattr(settings, "to_dict"):
            settings = settings.to_dict()
        
        duration_samples = int(settings["baseSettings"]["duration"] * settings["baseSettings"]["fs"])
        signal = np.zeros(duration_samples, dtype=np.float64)
        
        spike_temp = self.template_object.get_template()
        peak = self.template_object.get_peak()[1]  # Get peak sample index
        
        if len(spike_temp) == 0:
            self.set_signal(signal)
            return signal

        spike_times = self.get_spike_times()
        spike_amp_list = self.get_spike_amplitudes()
        
        # Add each spike to the signal
        for spike_time, spike_amp in zip(spike_times, spike_amp_list):
            start = int(spike_time - peak)
            end = int(start + len(spike_temp))
            if 0 <= start and end <= len(signal):
                signal[start:end] += spike_amp * spike_temp
        
        self.set_signal(signal)
        return signal

    def to_dict(self) -> dict:
        """Convert unit to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "id": self.id,
            "group": self.group,
            "position": [self.x, self.y, self.z],
            "spikeTime": self.spike_time_list,
            "amplitude": self.spike_amp_list,
            "template": self.template_object.get_template().tolist(),
            "signal": self.signal.tolist() if len(self.signal) > 0 else [],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Unit":
        """Create unit from dictionary.
        
        Args:
            data: Dictionary representation
            
        Returns:
            Unit instance
        """
        # Get coordinates
        if "position" in data:
            pos = data["position"]
            x, y, z = pos[0], pos[1], pos[2]
        else:
            x = data.get("x", 0)
            y = data.get("y", 0)
            z = data.get("z", 0)
        
        unit = cls.create(
            unit_id=data.get("id", 0),
            group=data.get("group", 0),
            x=x,
            y=y,
            z=z,
        )

        # Set spike information
        unit.spike_time_list = data.get("spikeTime", [])
        unit.spike_amp_list = data.get("amplitude", [])
        
        # Set template
        if "template" in data and len(data["template"]) > 0:
            from ..generators.template import BaseTemplate
            unit.template_object = BaseTemplate()
            unit.template_object.set_template(np.array(data["template"]))
        else:
            from ..generators.template import BaseTemplate
            unit.template_object = BaseTemplate()
            unit.template_object.set_template(np.array([0.0]))
        
        # Set signal
        unit.signal = np.array(data.get("signal", []))
        
        return unit
