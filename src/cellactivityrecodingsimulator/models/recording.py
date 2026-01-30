"""Recording model representing a complete simulated recording."""

from typing import List, Optional, Union
from pathlib import Path
import numpy as np

from spikeinterface.core import NumpyRecording

from .unit import Unit
from .contact import Contact
from ..settings.config import Settings


class Recording:
    """Represents a complete simulated recording with units, contacts, and settings.
    
    Attributes:
        settings: Settings object or dict
        units: List of ground truth units
        contacts: List of recording contacts
        noise_units: Optional list of background noise units
    """
    
    def __init__(
        self,
        settings: Optional[Union[Settings, dict]] = None,
        units: Optional[List[Unit]] = None,
        contacts: Optional[List[Contact]] = None,
        noise_units: Optional[List[Unit]] = None,
    ) -> None:
        """Initialize a Recording.
        
        Args:
            settings: Settings object or dict
            units: List of ground truth units
            contacts: List of recording contacts
            noise_units: Optional list of background noise units
        """
        self.settings = settings
        self.units = units or []
        self.contacts = contacts or []
        self.noise_units = noise_units

    def __str__(self) -> str:
        noise_info = "no noise units" if self.noise_units is None else f"{len(self.noise_units)} noise units"
        return f"{len(self.units)} units - {len(self.contacts)} ch - {noise_info}"

    def __repr__(self) -> str:
        return self.__str__()

    def to_dict(self) -> dict:
        """Convert recording to dictionary.
        
        Returns:
            Dictionary representation
        """
        settings_dict = self.settings.to_dict() if hasattr(self.settings, 'to_dict') else self.settings
        
        return {
            "settings": settings_dict,
            "units": [unit.to_dict() for unit in self.units],
            "contacts": [contact.to_dict() for contact in self.contacts],
            "noise_units": [unit.to_dict() for unit in self.noise_units] if self.noise_units else [],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Recording":
        """Create recording from dictionary.
        
        Args:
            data: Dictionary representation
            
        Returns:
            Recording instance
        """
        from ..settings.config import Settings
        
        settings = Settings.from_dict(data["settings"]) if isinstance(data["settings"], dict) else data["settings"]
        units = [Unit.from_dict(unit) for unit in data["units"]]
        contacts = [Contact.from_dict(contact) for contact in data["contacts"]]
        noise_units = [Unit.from_dict(unit) for unit in data["noise_units"]] if data.get("noise_units") else None
        
        return cls(
            settings=settings,
            units=units,
            contacts=contacts,
            noise_units=noise_units,
        )

    def save_npz(self, path: Path, name: str = "recording.npz") -> None:
        """Save recording to NPZ file.
        
        Args:
            path: Directory path
            name: Filename
        """
        data_dict = self.to_dict()
        np.savez(path / name, **data_dict)

    @classmethod
    def load_npz(cls, file_path: Path) -> "Recording":
        """Load recording from NPZ file.
        
        Args:
            file_path: Path to NPZ file
            
        Returns:
            Recording instance
        """
        with np.load(file_path, allow_pickle=True) as data:
            data_dict = {
                "settings": data["settings"].item(),
                "units": data["units"],
                "contacts": data["contacts"],
                "noise_units": data.get("noise_units", []),
            }
            return cls.from_dict(data_dict)

    def get_numpy_recording(
        self,
        t_starts: List[float] = [0.0],
    ) -> NumpyRecording:
        """Convert to SpikeInterface NumpyRecording.
        
        Args:
            t_starts: List of start times for each segment
            
        Returns:
            NumpyRecording object
        """
        traces = []
        channel_ids = []
        
        for contact in self.contacts:
            traces.append(contact.get_signal("raw"))
            channel_ids.append(contact.id)
        
        traces = np.array(traces).T
        channel_ids = np.array(channel_ids)
        
        if hasattr(self.settings, "to_dict"):
            fs = self.settings.to_dict()["baseSettings"]["fs"]
        else:
            fs = self.settings["baseSettings"]["fs"]
        
        recording = NumpyRecording(
            traces,
            fs,
            t_starts=t_starts,
            channel_ids=channel_ids,
        )
        return recording

    def get_units_position(self, as_array: bool = False) -> Union[List[List[float]], np.ndarray]:
        """Get positions of all units.
        
        Args:
            as_array: If True, return as numpy array
            
        Returns:
            List of [x, y, z] positions or numpy array
        """
        units_position = [[unit.x, unit.y, unit.z] for unit in self.units]
        if as_array:
            return np.array(units_position)
        return units_position

    def get_units(self) -> List[Unit]:
        """Get all units.
        
        Returns:
            List of Unit objects
        """
        return self.units

    def get_contacts(self) -> List[Contact]:
        """Get all contacts.
        
        Returns:
            List of Contact objects
        """
        return self.contacts

    def get_noise_units(self) -> Optional[List[Unit]]:
        """Get noise units if available.
        
        Returns:
            List of noise Unit objects or None
        """
        return self.noise_units
