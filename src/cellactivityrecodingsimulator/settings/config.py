"""Settings and configuration management."""

from pathlib import Path
from typing import Union, Optional
import json
import random
import numpy as np
import logging

from .base import BaseSettings


def safe_get(data: Optional[dict], key: str, default: any = None) -> any:
    """Safely get value from dictionary.
    
    Args:
        data: Dictionary
        key: Key to get
        default: Default value if key not found
        
    Returns:
        Value or default
    """
    if data is None:
        return default
    
    value = data.get(key, default)
    if value is None:
        return default
    
    return value


class Settings(BaseSettings):
    """Main settings class for simulation configuration."""
    
    def __init__(self, data: Optional[dict] = None) -> None:
        """Initialize settings.
        
        Args:
            data: Settings dictionary
        """
        super().__init__(data)
        
        # Import here to avoid circular imports
        from . import sections
        
        self.root_settings = sections.RootSettings(safe_get(data, "baseSettings"))
        self.cell_settings = sections.CellSettings(safe_get(data, "cellSettings"))
        self.spike_settings = sections.SpikeSettings(safe_get(data, "spikeSettings"))
        self.noise_settings = sections.NoiseSettings(safe_get(data, "noiseSettings"))
        self.drift_settings = sections.DriftSettings(safe_get(data, "driftSettings"))
        self.power_noise_settings = sections.PowerNoiseSettings(safe_get(data, "powerNoiseSettings"))
        self.template_similarity_control_settings = sections.TemplateSimilarityControlSettings(
            safe_get(data, "templateSimilarityControlSettings")
        )

        # Validate and set random seed
        self.get_validation_summary()
        random.seed(self.root_settings.random_seed)
        np.random.seed(self.root_settings.random_seed)

    def validate(self) -> list[str]:
        """Validate settings and return list of errors.
        
        Returns:
            List of error messages (empty if valid)
        """
        errors = []
        errors.extend(self.root_settings.validate())
        errors.extend(self.cell_settings.validate())
        errors.extend(self.spike_settings.validate())
        errors.extend(self.noise_settings.validate())
        errors.extend(self.drift_settings.validate())
        errors.extend(self.power_noise_settings.validate())
        errors.extend(self.template_similarity_control_settings.validate())
        return errors

    def is_valid(self) -> bool:
        """Check if settings are valid.
        
        Returns:
            True if valid, False otherwise
        """
        return len(self.validate()) == 0

    def get_validation_summary(self) -> str:
        """Get validation summary.
        
        Returns:
            Validation summary string
        """
        errors = self.validate()
        if not errors:
            return "✓ 設定は有効です"
        else:
            return f"✗ 設定に{len(errors)}個のエラーがあります:\n" + "\n".join(f"  - {error}" for error in errors)

    @classmethod
    def load(cls, source: Optional[Union[Path, "Settings", dict, None]]) -> "Settings":
        """Load settings from various sources.
        
        Args:
            source: Path to JSON file, Settings object, dict, or None for default
            
        Returns:
            Settings instance
        """
        if source is None:
            return cls(default_settings())
        elif isinstance(source, Path):
            return cls.load_from_json(source)
        elif isinstance(source, Settings):
            return source
        elif isinstance(source, dict):
            return cls.from_dict(source)
        else:
            raise ValueError(f"Invalid source type: {type(source)}")

    @classmethod
    def load_from_json(cls, path: Path) -> "Settings":
        """Load settings from JSON file.
        
        Args:
            path: Path to JSON file
            
        Returns:
            Settings instance
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if "baseSettings" not in data:
            try:
                data = convert_legacy_settings(data)
            except Exception:
                logging.warning("Failed to convert legacy settings. Using default settings.")
                data = default_settings()
        
        # Merge with default settings to fill in missing parameters
        default = default_settings()
        merged_data = cls._merge_settings(default, data)
        
        return cls(merged_data)
    
    @staticmethod
    def _merge_settings(default: dict, loaded: dict) -> dict:
        """Recursively merge loaded settings with default settings.
        
        Args:
            default: Default settings dictionary
            loaded: Loaded settings dictionary
            
        Returns:
            Merged settings dictionary
        """
        result = default.copy()
        
        for key, value in loaded.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # Recursively merge nested dictionaries
                result[key] = Settings._merge_settings(result[key], value)
            else:
                # Override with loaded value
                result[key] = value
        
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        """Create settings from dictionary.
        
        Args:
            data: Settings dictionary
            
        Returns:
            Settings instance
        """
        # Merge with default settings to fill in missing parameters
        default = default_settings()
        merged_data = cls._merge_settings(default, data)
        return cls(merged_data)

    def to_dict(self) -> dict:
        """Convert settings to dictionary.
        
        Returns:
            Settings dictionary
        """
        return {
            "baseSettings": self.root_settings.to_dict(),
            "cellSettings": self.cell_settings.to_dict(),
            "spikeSettings": self.spike_settings.to_dict(),
            "noiseSettings": self.noise_settings.to_dict(),
            "driftSettings": self.drift_settings.to_dict(),
            "powerNoiseSettings": self.power_noise_settings.to_dict(),
            "templateSimilarityControlSettings": self.template_similarity_control_settings.to_dict(),
        }


def load_settings(source: Optional[Union[Path, Settings, dict, None]]) -> Settings:
    """Convenience function to load settings.
    
    Args:
        source: Path to JSON file, Settings object, dict, or None for default
        
    Returns:
        Settings instance
    """
    return Settings.load(source)


def default_settings() -> dict:
    """Get default settings dictionary.
    
    Returns:
        Default settings dictionary
    """
    return {
        "baseSettings": {
            "name": "default",
            "pathSaveDir": None,
            "fs": 30000,
            "duration": 10,
            "random_seed": 0,
            "noise_compute_device": "auto",
        },
        "cellSettings": {
            "cell_body_radius_um": 7.5,
        },
        "spikeSettings": {
            "rate": 10,
            "isRefractory": True,
            "refractoryPeriod": 3,
            "absolute_refractory_ratio": 1.0,
            "amplitudeMax": 100,
            "amplitudeMin": 90,
            "attenTime": 25,
            "spikeType": "exponential",
            "gabor": {
                "randType": "list",
                "sigma": [0.4, 0.5, 0.6],
                "f0": [300, 400, 500],
                "theta": [0, 45, 90, 135, 180, 225, 270, 315],
                "width": 4,
            },
            "exponential": {
                "randType": "list",
                "ms_before": [4.0],
                "ms_after": [4.0],
                "negative_amplitude": [-1.0, -0.9],
                "positive_amplitude": [0.1, 0.3],
                "depolarization_ms": [0.1, 0.3],
                "repolarization_ms": [0.4, 1.0],
                "recovery_ms": [0.8, 2.5],
                "smooth_ms": [0.05],
            },
            "template": {
                "pathSpikeList": "test_example_condition1.spike",
            },
            "truth": {
                "pathSpikeList": "test_example_condition1.spike",
            },
        },
        "noiseSettings": {
            "noiseType": "model",
            "model": {
                "density": 30000,
                "margin": 200,
                "inviolableArea": 0,
                "use_manual_range": False,
                "range_x_min": None,
                "range_x_max": None,
                "range_y_min": None,
                "range_y_max": None,
                "range_z_min": None,
                "range_z_max": None,
            },
            "normal": {
                "amplitude": 10,
            },
            "gaussian": {
                "amplitude": 10,
                "location": 0,
                "scale": 1,
            },
            "truth": {
                "pathNoise": "test_example_condition1.noise",
                "pathContacts": "test_example_condition1.contacts",
            },
        },
        "driftSettings": {
            "enable": True,
            "driftType": "random_walk",
            "random_walk": {
                "amplitude": 50.0,
                "frequency": 0.1,
            },
            "step": {
                "amplitude": 50.0,
                "frequency": 0.1,
            },
            "oscillatory": {
                "amplitude": 50.0,
                "frequency": 0.1,
            },
            "exponential": {
                "amplitude": 50.0,
                "frequency": 0.1,
            },
        },
        "powerNoiseSettings": {
            "enable": False,
            "frequency": 50.0,
            "amplitude": 20.0,
        },
        "templateSimilarityControlSettings": {
            "enable": False,
            "min_cosine_similarity": 0.7,
            "max_cosine_similarity": 0.95,
            "similarity_control_attempts": 100,
        },
    }


def convert_legacy_settings(legacy_settings: dict) -> dict:
    """Convert legacy settings format to new format.
    
    Args:
        legacy_settings: Legacy settings dictionary
        
    Returns:
        New format settings dictionary
    """
    return {
        "baseSettings": {
            "name": safe_get(legacy_settings, "name"),
            "pathSaveDir": safe_get(legacy_settings, "pathSaveDir"),
            "fs": safe_get(legacy_settings, "fs"),
            "duration": safe_get(legacy_settings, "duration"),
            "random_seed": safe_get(legacy_settings, "random_seed"),
            "noise_compute_device": safe_get(legacy_settings, "noise_compute_device", "auto"),
        },
        "cellSettings": {
            "cell_body_radius_um": safe_get(legacy_settings, "cell_body_radius_um", 7.5),
        },
        "spikeSettings": {
            "rate": safe_get(legacy_settings, "avgSpikeRate"),
            "isRefractory": safe_get(legacy_settings, "isRefractory"),
            "refractoryPeriod": safe_get(legacy_settings, "refractoryPeriod"),
            "absolute_refractory_ratio": safe_get(legacy_settings, "absolute_refractory_ratio", 1.0),
            "amplitudeMax": safe_get(legacy_settings, "spikeAmpMax"),
            "amplitudeMin": safe_get(legacy_settings, "spikeAmpMin"),
            "attenTime": safe_get(legacy_settings, "attenTime"),
            "spikeType": safe_get(legacy_settings, "spikeType"),
            "gabor": {
                "randType": safe_get(legacy_settings, "randType"),
                "sigma": safe_get(legacy_settings, "sigma"),
                "f0": safe_get(legacy_settings, "f0"),
                "theta": safe_get(legacy_settings, "theta"),
                "width": safe_get(legacy_settings, "spikeWidth"),
            },
            "exponential": {
                "randType": safe_get(legacy_settings, "randType"),
                "ms_before": safe_get(legacy_settings, "ms_before"),
                "ms_after": safe_get(legacy_settings, "ms_after"),
                "negative_amplitude": safe_get(legacy_settings, "negative_amplitude"),
                "positive_amplitude": safe_get(legacy_settings, "positive_amplitude"),
                "depolarization_ms": safe_get(legacy_settings, "depolarization_ms"),
                "repolarization_ms": safe_get(legacy_settings, "repolarization_ms"),
                "recovery_ms": safe_get(legacy_settings, "recovery_ms"),
                "smooth_ms": safe_get(legacy_settings, "smooth_ms"),
            },
            "template": {
                "pathSpikeList": safe_get(legacy_settings, "pathSpikeList"),
            },
            "truth": {
                "pathSpikeList": safe_get(legacy_settings, "pathSpikeList"),
            },
        },
        "noiseSettings": {
            "noiseType": safe_get(legacy_settings, "noiseType"),
            "model": {
                "density": safe_get(legacy_settings, "density"),
                "margin": safe_get(legacy_settings, "margin"),
                "inviolableArea": safe_get(legacy_settings, "inviolableArea"),
                "use_manual_range": safe_get(legacy_settings, "use_manual_range", False),
                "range_x_min": safe_get(legacy_settings, "range_x_min"),
                "range_x_max": safe_get(legacy_settings, "range_x_max"),
                "range_y_min": safe_get(legacy_settings, "range_y_min"),
                "range_y_max": safe_get(legacy_settings, "range_y_max"),
                "range_z_min": safe_get(legacy_settings, "range_z_min"),
                "range_z_max": safe_get(legacy_settings, "range_z_max"),
            },
            "normal": {
                "amplitude": safe_get(legacy_settings, "amplitude"),
            },
            "gaussian": {
                "amplitude": safe_get(legacy_settings, "amplitude"),
                "location": safe_get(legacy_settings, "loc"),
                "scale": safe_get(legacy_settings, "scale"),
            },
            "truth": {
                "pathNoise": safe_get(legacy_settings, "pathNoise"),
                "pathContacts": safe_get(legacy_settings, "pathContacts"),
            },
        },
        "driftSettings": {
            "enable": safe_get(legacy_settings, "enable_drift"),
            "driftType": safe_get(legacy_settings, "drift_type"),
            "random_walk": {
                "amplitude": safe_get(legacy_settings, "drift_amplitude"),
                "frequency": safe_get(legacy_settings, "drift_frequency"),
            },
            "step": {
                "amplitude": safe_get(legacy_settings, "drift_amplitude"),
                "frequency": safe_get(legacy_settings, "drift_frequency"),
            },
            "oscillatory": {
                "amplitude": safe_get(legacy_settings, "drift_amplitude"),
                "frequency": safe_get(legacy_settings, "drift_frequency"),
            },
            "exponential": {
                "amplitude": safe_get(legacy_settings, "drift_amplitude"),
                "frequency": safe_get(legacy_settings, "drift_frequency"),
            },
        },
        "powerNoiseSettings": {
            "enable": safe_get(legacy_settings, "enable_power_noise"),
            "frequency": safe_get(legacy_settings, "power_line_frequency"),
            "amplitude": safe_get(legacy_settings, "power_noise_amplitude"),
        },
        "templateSimilarityControlSettings": {
            "enable": safe_get(legacy_settings, "enable_template_similarity_control"),
            "min_cosine_similarity": safe_get(legacy_settings, "min_cosine_similarity"),
            "max_cosine_similarity": safe_get(legacy_settings, "max_cosine_similarity"),
            "similarity_control_attempts": safe_get(legacy_settings, "similarity_control_attempts"),
        },
    }
