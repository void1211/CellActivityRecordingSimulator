"""Signal plot widget for displaying electrode signals."""

from typing import Optional, Dict, Any
import numpy as np
from pathlib import Path

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel,
        QSlider, QDoubleSpinBox, QComboBox, QPushButton
    )
    from PyQt5.QtCore import Qt
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
    from matplotlib.figure import Figure
    PYQT_AVAILABLE = True
    PYQT_VERSION = 5
except ImportError:
    try:
        from PyQt6.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel,
            QSlider, QDoubleSpinBox, QComboBox, QPushButton
        )
        from PyQt6.QtCore import Qt
        from matplotlib.backends.backend_qt6agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.backends.backend_qt6agg import NavigationToolbar2QT as NavigationToolbar
        from matplotlib.figure import Figure
        PYQT_AVAILABLE = True
        PYQT_VERSION = 6
    except ImportError:
        PYQT_AVAILABLE = False
        PYQT_VERSION = None
        # Set QLabel to None if PyQt is not available
        QLabel = None

if PYQT_AVAILABLE:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm


class SignalPlotWidget(QWidget):
    """Widget for displaying electrode signals with waveform and colormap views."""
    
    def __init__(self, parent: Optional[QWidget] = None):
        """Initialize the signal plot widget.
        
        Args:
            parent: Parent widget
        """
        super().__init__(parent)
        
        if not PYQT_AVAILABLE:
            # Create a simple error message widget
            try:
                from PyQt5.QtWidgets import QLabel as ErrorLabel, QVBoxLayout as ErrorLayout
            except ImportError:
                try:
                    from PyQt6.QtWidgets import QLabel as ErrorLabel, QVBoxLayout as ErrorLayout
                except ImportError:
                    return
            
            error_label = ErrorLabel("matplotlib または PyQt が利用できません")
            try:
                from PyQt5.QtCore import Qt as ErrorQt
            except ImportError:
                try:
                    from PyQt6.QtCore import Qt as ErrorQt
                except ImportError:
                    ErrorQt = None
            
            if ErrorQt is not None:
                error_label.setAlignment(ErrorQt.AlignCenter)
            layout = ErrorLayout(self)
            layout.addWidget(error_label)
            return
        
        # Data
        self.signal_data: Optional[np.ndarray] = None  # Shape: (num_channels, num_samples)
        self.fs: float = 30000.0  # Sampling frequency
        self.signal_type: str = "raw"
        self.cars_dir: Optional[Path] = None  # Directory containing signal files
        self.probe_data: Optional[Dict[str, Any]] = None  # Probe configuration data
        
        # Time window settings
        self.time_window_duration: float = 1.0  # seconds
        self.time_start: float = 0.0  # seconds
        
        # Signal type to filename mapping
        self.signal_type_map = {
            "raw": "signalRaw.npy",
            "filtered": "signalFiltered.npy",
            "noise": "signalNoise.npy",
            "spike": "signalSpike.npy",
            "drift": "signalDrift.npy",
            "power": "signalPowerNoise.npy",
            "background": "signalBGNoise.npy",
        }
        
        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Signal type selection
        control_layout.addWidget(QLabel("Signal Type:"))
        self.signal_type_combo = QComboBox()
        self.signal_type_combo.addItems(["raw", "filtered", "noise", "spike", "drift", "power", "background"])
        self.signal_type_combo.currentTextChanged.connect(self._on_signal_type_changed)
        control_layout.addWidget(self.signal_type_combo)
        
        control_layout.addStretch()
        
        # Time window controls
        control_layout.addWidget(QLabel("Window (s):"))
        self.window_duration_spin = QDoubleSpinBox()
        self.window_duration_spin.setRange(0.01, 10.0)
        self.window_duration_spin.setSingleStep(0.1)
        self.window_duration_spin.setValue(self.time_window_duration)
        self.window_duration_spin.valueChanged.connect(self._on_window_duration_changed)
        control_layout.addWidget(self.window_duration_spin)
        
        control_layout.addWidget(QLabel("Start (s):"))
        self.time_start_spin = QDoubleSpinBox()
        self.time_start_spin.setRange(0.0, 1000.0)
        self.time_start_spin.setSingleStep(0.1)
        self.time_start_spin.setValue(self.time_start)
        self.time_start_spin.valueChanged.connect(self._on_time_start_changed)
        control_layout.addWidget(self.time_start_spin)
        
        main_layout.addLayout(control_layout)
        
        # Time slider
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(1000)
        self.time_slider.setValue(0)
        self.time_slider.valueChanged.connect(self._on_slider_changed)
        main_layout.addWidget(self.time_slider)
        
        # Tab widget for different views
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        # Create tabs
        self.waveform_tab = QWidget()
        self.colormap_tab = QWidget()
        self.spatial_colormap_tab = QWidget()
        
        self.tab_widget.addTab(self.waveform_tab, "Waveform")
        self.tab_widget.addTab(self.colormap_tab, "Colormap")
        self.tab_widget.addTab(self.spatial_colormap_tab, "Spatial Colormap")
        
        # Create canvas for each tab
        self.waveform_canvas = FigureCanvas(Figure(figsize=(10, 6)))
        self.colormap_canvas = FigureCanvas(Figure(figsize=(10, 6)))
        self.spatial_colormap_canvas = FigureCanvas(Figure(figsize=(10, 6)))
        
        # Navigation toolbars
        self.waveform_toolbar = NavigationToolbar(self.waveform_canvas, self)
        self.colormap_toolbar = NavigationToolbar(self.colormap_canvas, self)
        self.spatial_colormap_toolbar = NavigationToolbar(self.spatial_colormap_canvas, self)
        
        # Layout for waveform tab
        waveform_layout = QVBoxLayout(self.waveform_tab)
        waveform_layout.setContentsMargins(0, 0, 0, 0)
        waveform_layout.addWidget(self.waveform_toolbar)
        waveform_layout.addWidget(self.waveform_canvas)
        
        # Layout for colormap tab
        colormap_layout = QVBoxLayout(self.colormap_tab)
        colormap_layout.setContentsMargins(0, 0, 0, 0)
        colormap_layout.addWidget(self.colormap_toolbar)
        colormap_layout.addWidget(self.colormap_canvas)
        
        # Layout for spatial colormap tab
        spatial_colormap_layout = QVBoxLayout(self.spatial_colormap_tab)
        spatial_colormap_layout.setContentsMargins(0, 0, 0, 0)
        spatial_colormap_layout.addWidget(self.spatial_colormap_toolbar)
        spatial_colormap_layout.addWidget(self.spatial_colormap_canvas)
    
    def load_signal(self, signal_path: Path, signal_type: str = "raw", fs: float = 30000.0):
        """Load signal data from file.
        
        Args:
            signal_path: Path to signal .npy file
            signal_type: Type of signal (raw, filtered, etc.)
            fs: Sampling frequency
        """
        try:
            self.signal_data = np.load(signal_path)
            self.signal_type = signal_type
            self.fs = fs
            # Store the directory containing signal files
            self.cars_dir = signal_path.parent
            
            # Update slider range based on signal duration
            if self.signal_data is not None and self.signal_data.shape[1] > 0:
                total_duration = self.signal_data.shape[1] / self.fs
                max_start = max(0, total_duration - self.time_window_duration)
                self.time_slider.setMaximum(int(max_start * 100))  # 0.01s resolution
                self.time_start_spin.setMaximum(max_start)
                self.time_start_spin.setRange(0.0, max_start)
            
            self._update_plots()
        except Exception as e:
            print(f"Error loading signal: {e}")
            self.signal_data = None
    
    def set_cars_dir(self, cars_dir: Path):
        """Set the directory containing signal files.
        
        Args:
            cars_dir: Path to cars directory
        """
        self.cars_dir = cars_dir
        # Load initial signal (raw) if available
        if self.cars_dir and (self.cars_dir / "signalRaw.npy").exists():
            self.load_signal(self.cars_dir / "signalRaw.npy", signal_type="raw", fs=self.fs)
    
    def set_probe_data(self, probe_data: Optional[Dict[str, Any]]):
        """Set probe configuration data.
        
        Args:
            probe_data: Dictionary with probe configuration (id, x, y, z lists)
        """
        self.probe_data = probe_data
        self._update_plots()
    
    def _on_signal_type_changed(self, signal_type: str):
        """Handle signal type change."""
        self.signal_type = signal_type
        
        # Load the corresponding signal file
        if self.cars_dir is not None:
            filename = self.signal_type_map.get(signal_type)
            if filename:
                signal_path = self.cars_dir / filename
                if signal_path.exists():
                    try:
                        self.signal_data = np.load(signal_path)
                        # Update slider range based on signal duration
                        if self.signal_data is not None and self.signal_data.shape[1] > 0:
                            total_duration = self.signal_data.shape[1] / self.fs
                            max_start = max(0, total_duration - self.time_window_duration)
                            self.time_slider.setMaximum(int(max_start * 100))
                            self.time_start_spin.setMaximum(max_start)
                            self.time_start_spin.setRange(0.0, max_start)
                    except Exception as e:
                        print(f"Error loading signal file {signal_path}: {e}")
                        self.signal_data = None
                else:
                    print(f"Signal file not found: {signal_path}")
                    self.signal_data = None
            else:
                print(f"Unknown signal type: {signal_type}")
                self.signal_data = None
        
        self._update_plots()
    
    def _on_window_duration_changed(self, duration: float):
        """Handle window duration change."""
        self.time_window_duration = duration
        if self.signal_data is not None and self.signal_data.shape[1] > 0:
            total_duration = self.signal_data.shape[1] / self.fs
            max_start = max(0, total_duration - self.time_window_duration)
            self.time_start_spin.setMaximum(max_start)
            if self.time_start > max_start:
                self.time_start = max_start
                self.time_start_spin.setValue(self.time_start)
        self._update_plots()
    
    def _on_time_start_changed(self, start: float):
        """Handle time start change."""
        self.time_start = start
        # Update slider
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(int(start * 100))
        self.time_slider.blockSignals(False)
        self._update_plots()
    
    def _on_slider_changed(self, value: int):
        """Handle slider change."""
        self.time_start = value / 100.0
        self.time_start_spin.blockSignals(True)
        self.time_start_spin.setValue(self.time_start)
        self.time_start_spin.blockSignals(False)
        self._update_plots()
    
    def _update_plots(self):
        """Update waveform, colormap, and spatial colormap plots."""
        if self.signal_data is None:
            self._clear_plots()
            return
        
        self._plot_waveform()
        self._plot_colormap()
        self._plot_spatial_colormap()
    
    def _plot_waveform(self):
        """Plot signal waveforms."""
        fig = self.waveform_canvas.figure
        fig.clear()
        
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            self.waveform_canvas.draw()
            return
        
        ax = fig.add_subplot(111)
        
        # Calculate time range
        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        
        if start_sample >= end_sample:
            self.waveform_canvas.draw()
            return
        
        # Extract time window
        time_samples = np.arange(start_sample, end_sample) / self.fs
        signal_window = self.signal_data[:, start_sample:end_sample]
        
        # Plot each channel with offset
        num_channels = signal_window.shape[0]
        if num_channels > 0:
            # Calculate offset between channels
            max_amplitude = np.max(np.abs(signal_window))
            offset = max_amplitude * 2.5 if max_amplitude > 0 else 1.0
            
            for i in range(num_channels):
                y_offset = (num_channels - 1 - i) * offset
                ax.plot(time_samples, signal_window[i, :] + y_offset, linewidth=0.5, alpha=0.7)
                ax.text(time_samples[0] - self.time_window_duration * 0.02, y_offset, f'Ch{i+1}', 
                       verticalalignment='center', fontsize=8)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude (with offset)')
        ax.set_title(f'{self.signal_type.capitalize()} Signal Waveforms')
        ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        self.waveform_canvas.draw()
    
    def _plot_colormap(self):
        """Plot signal as colormap."""
        fig = self.colormap_canvas.figure
        fig.clear()
        
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            self.colormap_canvas.draw()
            return
        
        ax = fig.add_subplot(111)
        
        # Calculate time range
        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        
        if start_sample >= end_sample:
            self.colormap_canvas.draw()
            return
        
        # Extract time window
        time_samples = np.arange(start_sample, end_sample) / self.fs
        signal_window = self.signal_data[:, start_sample:end_sample]
        
        # Create colormap
        im = ax.imshow(signal_window, aspect='auto', origin='lower', 
                      extent=[time_samples[0], time_samples[-1], 0, signal_window.shape[0]],
                      cmap='RdBu_r', interpolation='nearest')
        
        # Use symmetric colormap normalization
        vmax = np.max(np.abs(signal_window))
        if vmax > 0:
            im.set_clim(-vmax, vmax)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Channel')
        ax.set_title(f'{self.signal_type.capitalize()} Signal Colormap')
        
        # Add colorbar
        fig.colorbar(im, ax=ax, label='Amplitude')
        
        fig.tight_layout()
        self.colormap_canvas.draw()
    
    def _plot_spatial_colormap(self):
        """Plot signal as colormap arranged by electrode spatial positions."""
        fig = self.spatial_colormap_canvas.figure
        fig.clear()
        
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            self.spatial_colormap_canvas.draw()
            return
        
        if self.probe_data is None:
            # Fallback to regular colormap if probe data not available
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'Probe configuration not available', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('Spatial Colormap (Probe data required)')
            fig.tight_layout()
            self.spatial_colormap_canvas.draw()
            return
        
        ax = fig.add_subplot(111)
        
        # Calculate time range
        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        
        if start_sample >= end_sample:
            self.spatial_colormap_canvas.draw()
            return
        
        # Extract time window
        time_samples = np.arange(start_sample, end_sample) / self.fs
        signal_window = self.signal_data[:, start_sample:end_sample]
        
        # Get probe positions
        probe_ids = self.probe_data.get("id", [])
        probe_x = np.array(self.probe_data.get("x", []))
        probe_y = np.array(self.probe_data.get("y", []))
        probe_z = np.array(self.probe_data.get("z", []))
        
        if len(probe_ids) != signal_window.shape[0]:
            # Mismatch between signal channels and probe contacts
            ax.text(0.5, 0.5, f'Channel count mismatch\nSignal: {signal_window.shape[0]}, Probe: {len(probe_ids)}', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('Spatial Colormap (Channel mismatch)')
            fig.tight_layout()
            self.spatial_colormap_canvas.draw()
            return
        
        # Determine which dimension to use for spatial arrangement
        # Typically, electrodes are arranged along Y (depth) or Z axis
        y_range = np.max(probe_y) - np.min(probe_y) if len(probe_y) > 0 else 0
        z_range = np.max(probe_z) - np.min(probe_z) if len(probe_z) > 0 else 0
        
        # Use Y if it has more variation, otherwise use Z
        if y_range > z_range and y_range > 0:
            # Arrange by Y position (depth)
            spatial_positions = probe_y
            spatial_label = 'Y Position (μm)'
        elif z_range > 0:
            # Arrange by Z position
            spatial_positions = probe_z
            spatial_label = 'Z Position (μm)'
        else:
            # Fallback: use channel index
            spatial_positions = np.arange(len(probe_ids))
            spatial_label = 'Channel Index'
        
        # Sort channels by spatial position (descending order for depth: deeper electrodes at bottom)
        # For Y position, typically deeper = larger Y value, so we want descending order
        sort_indices = np.argsort(spatial_positions)[::-1]  # Reverse for descending order
        sorted_signal = signal_window[sort_indices, :]
        sorted_positions = spatial_positions[sort_indices]
        
        # Create colormap with proper aspect ratio
        # Use 'lower' origin so that smaller Y values (shallower) are at top
        im = ax.imshow(sorted_signal, aspect='auto', origin='lower',
                      extent=[time_samples[0], time_samples[-1], 
                             sorted_positions[-1], sorted_positions[0]],  # Reversed for proper display
                      cmap='RdBu_r', interpolation='nearest')
        
        # Use symmetric colormap normalization
        vmax = np.max(np.abs(sorted_signal))
        if vmax > 0:
            im.set_clim(-vmax, vmax)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(spatial_label)
        ax.set_title(f'{self.signal_type.capitalize()} Signal - Spatial Arrangement')
        
        # Add colorbar
        cbar = fig.colorbar(im, ax=ax, label='Amplitude')
        cbar.ax.tick_params(labelsize=8)
        
        fig.tight_layout()
        self.spatial_colormap_canvas.draw()
    
    def _clear_plots(self):
        """Clear all plots."""
        self.waveform_canvas.figure.clear()
        self.waveform_canvas.draw()
        self.colormap_canvas.figure.clear()
        self.colormap_canvas.draw()
        self.spatial_colormap_canvas.figure.clear()
        self.spatial_colormap_canvas.draw()
