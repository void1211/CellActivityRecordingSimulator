"""Probe model representing a recording probe with multiple contacts."""

from typing import List, Optional, Union
from pathlib import Path
import json
import numpy as np

from probeinterface import Probe
from probeinterface import generate_multi_columns_probe

from .contact import Contact


class ProbeObject(Probe):
    """Represents a recording probe with multiple contacts.
    
    Attributes:
        contacts: List of Contact objects
    """
    
    def __init__(self, contacts: List[Contact]) -> None:
        """Initialize a ProbeObject.
        
        Args:
            contacts: List of Contact objects
        """
        super().__init__()
        self.contacts = contacts

    def get_contacts_num(self) -> int:
        """Get the number of contacts.
        
        Returns:
            Number of contacts
        """
        return len(self.contacts)

    def get_contacts(self) -> List[Contact]:
        """Get all contacts.
        
        Returns:
            List of Contact objects
        """
        return self.contacts

    @classmethod
    def load(
        cls,
        source: Optional[Union[Path, Probe, dict, None]] = None,
    ) -> "ProbeObject":
        """Load probe from various sources.
        
        Args:
            source: Path to JSON file, Probe object, dict, or None for default
            
        Returns:
            ProbeObject instance
        """
        if source is None:
            return cls.create_default()
        elif isinstance(source, Path):
            return cls.from_json(source)
        elif isinstance(source, Probe):
            return cls.from_probe(source)
        elif isinstance(source, dict):
            return cls.from_dict(source)
        else:
            raise ValueError(f"Invalid source type: {type(source)}")

    @classmethod
    def create_default(cls) -> "ProbeObject":
        """Create a default probe.
        
        Returns:
            Default ProbeObject with 16 contacts in a single column
        """
        probe = generate_multi_columns_probe(
            num_columns=1,
            num_contact_per_column=16,
            xpitch=0,
            ypitch=50,
            contact_shapes="circle",
            contact_shape_params={"radius": 10},
        )
        probe.set_device_channel_indices(list(range(probe.get_contact_count())))
        return cls.from_probe(probe)

    @classmethod
    def from_json(cls, path: Path) -> "ProbeObject":
        """Load probe from JSON file.
        
        Args:
            path: Path to JSON file
            
        Returns:
            ProbeObject instance
        """
        if not path.exists():
            raise FileNotFoundError(f"Probe file not found: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        contacts = [
            Contact.create(
                contact_id=data["id"][i],
                x=data["x"][i],
                y=data["y"][i],
                z=data["z"][i],
            )
            for i in range(len(data["id"]))
        ]
        return cls(contacts)

    @classmethod
    def from_dict(cls, data: dict) -> "ProbeObject":
        """Create probe from dictionary.
        
        Args:
            data: Dictionary with 'id', 'x', 'y', 'z' lists
            
        Returns:
            ProbeObject instance
        """
        contacts = [
            Contact.create(
                contact_id=data["id"][i],
                x=data["x"][i],
                y=data["y"][i],
                z=data["z"][i],
            )
            for i in range(len(data["id"]))
        ]
        return cls(contacts)

    @classmethod
    def from_probe(cls, probe: Probe) -> "ProbeObject":
        """Create ProbeObject from ProbeInterface Probe.
        
        Args:
            probe: ProbeInterface Probe object
            
        Returns:
            ProbeObject instance
        """
        contacts = []
        probe_dict = probe.to_dict()
        contact_positions = np.array(probe_dict["contact_positions"])
        contact_ids = np.array(probe_dict["contact_ids"])
        is_3d = contact_positions.shape[1] == 3
        
        for i in range(len(contact_positions)):
            if is_3d:
                contact = Contact.create(
                    contact_id=int(contact_ids[i]),
                    x=float(contact_positions[i][0]),
                    y=float(contact_positions[i][1]),
                    z=float(contact_positions[i][2]),
                )
            else:
                contact = Contact.create(
                    contact_id=int(contact_ids[i]),
                    x=float(contact_positions[i][0]),
                    y=float(contact_positions[i][1]),
                    z=0.0,
                )
            contacts.append(contact)
        
        return cls(contacts)
