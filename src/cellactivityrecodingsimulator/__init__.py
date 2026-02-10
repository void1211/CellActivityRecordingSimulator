"""Cell Activity Recording Simulator - Version 2."""

import importlib.metadata

# Core components
from .core import Simulator, main, parse_args

# Models
from .models import (
    Unit,
    Contact,
    ProbeObject,
    Recording,
    GroundTruthUnits,
    BaseObject,
)

# Settings
from .settings import Settings, load_settings

# Generators
from .generators import (
    BaseTemplate,
    GaborTemplate,
    ExponentialTemplate,
    RandomNoise,
    DriftNoise,
    PowerLineNoise,
)
# BackgroundUnitsGenerator は循環インポートを避けるため、直接インポート
from .generators.background import BackgroundUnitsGenerator

# Utilities
from .utils import (
    calculate_scaled_spike_amplitude,
    calculate_distance_two_objects,
    calculate_cosine_similarity,
    make_save_dir,
    filter_signal,
    add_spike_to_signal,
)
# I/O functions は循環インポートを避けるため、直接インポート
from .utils.io import save_recording_data, load_recording_data

# Visualization は matplotlib を読むため、GUI 起動時の循環インポートを避け遅延インポート
def __getattr__(name):
    if name in ("plot_ground_truth_units", "plot_signals", "plot_contacts", "plot_spikes"):
        from .visualization import (
            plot_ground_truth_units,
            plot_signals,
            plot_contacts,
            plot_spikes,
        )
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = importlib.metadata.version("cellactivityrecodingsimulator")

__all__ = [
    # Core
    'Simulator',
    'main',
    'parse_args',
    # Models
    'Unit',
    'Contact',
    'ProbeObject',
    'Recording',
    'GroundTruthUnits',
    'BaseObject',
    # Settings
    'Settings',
    'load_settings',
    # Generators
    'BaseTemplate',
    'GaborTemplate',
    'ExponentialTemplate',
    'RandomNoise',
    'DriftNoise',
    'PowerLineNoise',
    'BackgroundUnitsGenerator',
    # Utilities
    'calculate_scaled_spike_amplitude',
    'calculate_distance_two_objects',
    'calculate_cosine_similarity',
    'save_recording_data',
    'load_recording_data',
    'make_save_dir',
    'filter_signal',
    'add_spike_to_signal',
    # Visualization
    'plot_ground_truth_units',
    'plot_signals',
    'plot_contacts',
    'plot_spikes',
]
