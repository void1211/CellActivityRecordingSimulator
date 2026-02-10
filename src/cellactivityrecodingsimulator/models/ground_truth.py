"""Ground truth units collection."""

from typing import List, Optional, Union, TYPE_CHECKING
from pathlib import Path
import json
import numpy as np

from .unit import Unit
from ..settings.config import Settings

if TYPE_CHECKING:
    from spikeinterface.core import BaseSorting


class GroundTruthUnits:
    """Collection of ground truth units."""
    
    def __init__(self, units: Optional[List[Unit]] = None) -> None:
        """Initialize ground truth units.
        
        Args:
            units: List of Unit objects
        """
        self.units = units or []

    def __str__(self) -> str:
        return f"GroundTruthUnits - {len(self.units)} units"

    def __repr__(self) -> str:
        return self.__str__()

    def get_units(self) -> List[Unit]:
        """Get all units.
        
        Returns:
            List of Unit objects
        """
        return self.units

    def get_units_num(self) -> int:
        """Get number of units.
        
        Returns:
            Number of units
        """
        return len(self.units)

    @classmethod
    def load(
        cls,
        source: Optional[Union[Path, dict, List[dict], None]],
        settings: Optional[Union[Settings, dict]] = None,
    ) -> "GroundTruthUnits":
        """Load ground truth units from various sources.
        
        Args:
            source: Path to JSON file, dict, list of dicts, or None for default
            settings: Settings object or dict for generating default units
            
        Returns:
            GroundTruthUnits instance
        """
        if source is None:
            return cls.create_default(settings)
        elif isinstance(source, Path):
            return cls.from_json(source, settings)
        elif isinstance(source, dict):
            return cls.from_dict(source, settings)
        elif isinstance(source, list):
            units = [Unit.from_dict(unit_data) for unit_data in source]
            # Generate spike times and amplitudes if settings provided
            if settings is not None:
                for unit in units:
                    if not unit.spike_time_list:
                        unit.set_spike_times(settings=settings)
                    if not unit.spike_amp_list:
                        unit.set_amplitudes(settings=settings)
            return cls(units)
        else:
            raise ValueError(f"Invalid source type: {type(source)}")

    @classmethod
    def from_json(
        cls,
        path: Path,
        settings: Optional[Union[Settings, dict]] = None,
    ) -> "GroundTruthUnits":
        """Load units from JSON file.
        
        Args:
            path: Path to JSON file
            settings: Settings object or dict for generating spike times and amplitudes
            
        Returns:
            GroundTruthUnits instance
        """
        if not path.exists():
            raise FileNotFoundError(f"Units file not found: {path}")
        
        if path.stat().st_size == 0:
            raise ValueError(f"Units file is empty: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        units = []
        for i in range(len(data["id"])):
            unit_data = {
                "id": data["id"][i],
                "x": data["x"][i],
                "y": data["y"][i],
                "z": data["z"][i],
            }
            unit = Unit.from_dict(unit_data)
            # Generate spike times and amplitudes if settings provided
            # and not already set in the unit data
            if settings is not None:
                if not unit.spike_time_list:
                    unit.set_spike_times(settings=settings)
                if not unit.spike_amp_list:
                    unit.set_amplitudes(settings=settings)
            units.append(unit)
        
        return cls(units)

    @classmethod
    def from_dict(
        cls,
        data: dict,
        settings: Optional[Union[Settings, dict]] = None,
    ) -> "GroundTruthUnits":
        """Create from dictionary.
        
        Args:
            data: Dictionary with units data
            settings: Settings object or dict for generating spike times and amplitudes
            
        Returns:
            GroundTruthUnits instance
        """
        units = []
        for unit_data in data.get("units", []):
            unit = Unit.from_dict(unit_data)
            # Generate spike times and amplitudes if settings provided
            # and not already set in the unit data
            if settings is not None:
                if not unit.spike_time_list:
                    unit.set_spike_times(settings=settings)
                if not unit.spike_amp_list:
                    unit.set_amplitudes(settings=settings)
            units.append(unit)
        return cls(units)

    def to_dict(self) -> dict:
        """Convert to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "units": [unit.to_dict() for unit in self.units]
        }

    def to_sorting(self, sampling_frequency: float) -> "BaseSorting":
        """Convert to SpikeInterface Sorting object (ground truth).
        
        Unit IDs and spike times (in samples) are exported for use with
        SpikeInterface (e.g. compare_sorter_to_ground_truth).
        
        Args:
            sampling_frequency: Sampling frequency in Hz (e.g. baseSettings.fs).
            
        Returns:
            SpikeInterface BaseSorting (NumpySorting) with one segment.
        """
        from spikeinterface.core import NumpySorting
        # Single segment: unit_id -> spike times in samples
        units_dict = {
            str(unit.id): np.array(unit.spike_time_list, dtype=np.int64)
            for unit in self.units
        }
        return NumpySorting.from_unit_dict(
            units_dict_list=units_dict,
            sampling_frequency=float(sampling_frequency),
        )

    @classmethod
    def create_default(
        cls,
        settings: Optional[Union[Settings, dict]] = None,
    ) -> "GroundTruthUnits":
        """Create default units.
        
        Args:
            settings: Settings object or dict
            
        Returns:
            GroundTruthUnits instance
        """
        return cls.generate(
            settings=settings,
            num_column=1,
            num_unit_per_column=16,
            xpitch=0,
            ypitch=50,
            y_shift_per_column=[0],
            x_shift=0,
            id_major_order="column",
        )

    @classmethod
    def generate(
        cls,
        settings: Optional[Union[Settings, dict]],
        num_column: int = 1,
        num_unit_per_column: int = 16,
        xpitch: float = 0,
        ypitch: float = 25.0,
        y_shift_per_column: List[float] = [0],
        x_shift: float = 0,
        id_major_order: str = "column",
    ) -> "GroundTruthUnits":
        """Generate units in a grid pattern.
        
        Args:
            settings: Settings object or dict
            num_column: Number of columns
            num_unit_per_column: Number of units per column
            xpitch: X spacing
            ypitch: Y spacing
            y_shift_per_column: Y shift per column
            x_shift: X shift
            id_major_order: Ordering mode ("column" or "row")
            
        Returns:
            GroundTruthUnits instance
        """
        if hasattr(settings, 'to_dict'):
            settings = settings.to_dict()
        
        units_list = []
        current_id = 0
        
        if id_major_order == "column":
            for column in range(num_column):
                for index in range(num_unit_per_column):
                    unit = Unit.create(
                        unit_id=current_id,
                        group=0,
                        x=xpitch * column + x_shift,
                        y=ypitch * index + y_shift_per_column[column],
                        z=0,
                    )
                    unit.set_template_object(settings=settings)
                    unit.set_spike_times(settings=settings)
                    unit.set_amplitudes(settings=settings)
                    units_list.append(unit)
                    current_id += 1
        elif id_major_order == "row":
            max_units = num_unit_per_column if num_unit_per_column else 0
            for row in range(max_units):
                for column in range(num_column):
                    if row < num_unit_per_column:
                        unit = Unit.create(
                            unit_id=current_id,
                            group=0,
                            x=xpitch * column + x_shift,
                            y=ypitch * row + y_shift_per_column[column],
                            z=0,
                        )
                        unit.set_template_object(settings=settings)
                        unit.set_spike_times(settings=settings)
                        unit.set_amplitudes(settings=settings)
                        units_list.append(unit)
                        current_id += 1
        else:
            raise ValueError(f"Invalid id_major_order: {id_major_order}")
        
        return cls(units_list)
