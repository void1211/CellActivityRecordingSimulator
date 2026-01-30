"""Settings widget for GUI application."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Optional, Dict, Any
import json
import sys


class SettingsWidget:
    """Widget for editing simulation settings."""
    
    def __init__(self, parent: tk.Widget, settings: Optional[Dict[str, Any]] = None):
        """Initialize settings widget.
        
        Args:
            parent: Parent widget
            settings: Initial settings dictionary (optional)
        """
        self.parent = parent
        
        # Get default settings first
        if settings is None:
            settings = self._get_default_settings()
        self.settings = settings
        
        # Create notebook for tabs with explicit configuration
        # Use pack for better compatibility
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Force update to ensure visibility (but not update() which can cause errors)
        parent.update_idletasks()
        self.notebook.update_idletasks()
        
        # Select first tab to ensure it's visible
        if self.notebook.tabs():
            self.notebook.select(0)
        
        # Create tabs
        try:
            self._create_base_settings_tab()
            self._create_spike_settings_tab()
            self._create_noise_settings_tab()
            self._create_drift_settings_tab()
            self._create_power_noise_settings_tab()
            self._create_template_similarity_settings_tab()
        except Exception as e:
            import traceback
            print(f"Error creating tabs: {e}")
            traceback.print_exc()
            raise
    
    def _get_default_settings(self) -> Dict[str, Any]:
        """Get default settings dictionary."""
        try:
            from ..settings.config import default_settings
            return default_settings()
        except Exception as e:
            import traceback
            print(f"Warning: Failed to load default settings: {e}")
            traceback.print_exc()
            # Return minimal default settings
            return {
                "baseSettings": {
                    "name": "default",
                    "pathSaveDir": None,
                    "fs": 30000,
                    "duration": 10,
                    "random_seed": 0,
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
                },
                "noiseSettings": {
                    "noiseType": "model",
                    "model": {
                        "density": 30000,
                        "margin": 200,
                        "inviolableArea": 0,
                    },
                },
                "driftSettings": {
                    "enable": True,
                    "driftType": "random_walk",
                    "random_walk": {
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
    
    def _create_base_settings_tab(self):
        """Create base settings tab."""
        # Use tk.Frame instead of ttk.Frame for better visibility on macOS
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="基本設定")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Configure frame to expand
        inner_frame.columnconfigure(1, weight=1)
        inner_frame.rowconfigure(0, weight=0)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        # Variables
        self.base_name = tk.StringVar(value=self.settings.get("baseSettings", {}).get("name", ""))
        self.base_fs = tk.DoubleVar(value=self.settings.get("baseSettings", {}).get("fs", 30000))
        self.base_duration = tk.DoubleVar(value=self.settings.get("baseSettings", {}).get("duration", 10))
        self.base_random_seed = tk.IntVar(value=self.settings.get("baseSettings", {}).get("random_seed", 0))
        self.base_path_save_dir = tk.StringVar()
        
        # Add a test label first to ensure visibility
        test_label = tk.Label(frame, text="基本設定タブ", font=("Arial", 12, "bold"), bg='white')
        test_label.grid(row=0, column=0, columnspan=2, pady=10, padx=5)
        
        # Name
        tk.Label(frame, text="名前:", bg='white').grid(row=1, column=0, sticky=tk.W, pady=5, padx=5)
        tk.Entry(frame, textvariable=self.base_name, width=30).grid(row=1, column=1, sticky=(tk.W, tk.E), pady=5, padx=5)
        
        # Sampling frequency
        tk.Label(frame, text="サンプリング周波数 (Hz):", bg='white').grid(row=2, column=0, sticky=tk.W, pady=5, padx=5)
        tk.Spinbox(frame, from_=1000, to=100000, increment=1000, textvariable=self.base_fs, width=30).grid(
            row=2, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        
        # Duration
        tk.Label(frame, text="記録時間 (秒):", bg='white').grid(row=3, column=0, sticky=tk.W, pady=5, padx=5)
        tk.Spinbox(frame, from_=0.1, to=3600, increment=0.1, textvariable=self.base_duration, width=30).grid(
            row=3, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        
        # Random seed
        tk.Label(frame, text="ランダムシード:", bg='white').grid(row=4, column=0, sticky=tk.W, pady=5, padx=5)
        tk.Spinbox(frame, from_=0, to=999999, textvariable=self.base_random_seed, width=30).grid(
            row=4, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        
        # Save directory
        tk.Label(frame, text="保存ディレクトリ:", bg='white').grid(row=5, column=0, sticky=tk.W, pady=5, padx=5)
        tk.Entry(frame, textvariable=self.base_path_save_dir, width=25).grid(
            row=5, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        tk.Button(frame, text="参照", command=self._browse_save_dir).grid(
            row=5, column=2, pady=5, padx=5
        )
    
    def _create_spike_settings_tab(self):
        """Create spike settings tab."""
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="スパイク設定")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        spike_settings = self.settings.get("spikeSettings", {})
        
        # Variables
        self.spike_rate = tk.DoubleVar(value=spike_settings.get("rate", 10))
        self.spike_is_refractory = tk.BooleanVar(value=spike_settings.get("isRefractory", True))
        self.spike_refractory_period = tk.DoubleVar(value=spike_settings.get("refractoryPeriod", 3))
        self.spike_absolute_refractory_ratio = tk.DoubleVar(value=spike_settings.get("absolute_refractory_ratio", 1.0))
        self.spike_amplitude_max = tk.DoubleVar(value=spike_settings.get("amplitudeMax", 100))
        self.spike_amplitude_min = tk.DoubleVar(value=spike_settings.get("amplitudeMin", 90))
        self.spike_atten_time = tk.DoubleVar(value=spike_settings.get("attenTime", 25))
        self.spike_type = tk.StringVar(value=spike_settings.get("spikeType", "exponential"))
        
        row = 0
        
        # Spike rate
        ttk.Label(frame, text="平均スパイクレート (Hz):").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0.1, to=1000, increment=0.1, textvariable=self.spike_rate, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Is refractory
        ttk.Checkbutton(frame, text="不応期を有効にする", variable=self.spike_is_refractory).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5, padx=5
        )
        row += 1
        
        # Refractory period
        ttk.Label(frame, text="不応期 (ms):").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=100, increment=0.1, textvariable=self.spike_refractory_period, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Absolute refractory ratio
        ttk.Label(frame, text="絶対不応期比率:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=1, increment=0.1, textvariable=self.spike_absolute_refractory_ratio, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Amplitude max
        ttk.Label(frame, text="最大振幅:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=10000, increment=1, textvariable=self.spike_amplitude_max, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Amplitude min
        ttk.Label(frame, text="最小振幅:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=10000, increment=1, textvariable=self.spike_amplitude_min, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Attenuation time
        ttk.Label(frame, text="減衰時間 (μm):").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=1000, increment=1, textvariable=self.spike_atten_time, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Spike type
        ttk.Label(frame, text="スパイクタイプ:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        spike_type_combo = ttk.Combobox(frame, textvariable=self.spike_type, width=27, state="readonly")
        spike_type_combo['values'] = ("gabor", "exponential", "template", "truth")
        spike_type_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5)
        spike_type_combo.bind("<<ComboboxSelected>>", lambda e: self._update_spike_type_settings())
        row += 1
        
        # Spike type specific settings frame
        self.spike_type_frame = ttk.Frame(frame)
        self.spike_type_frame.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5, padx=5)
        row += 1
        
        self._update_spike_type_settings()
        
        frame.columnconfigure(1, weight=1)
    
    def _update_spike_type_settings(self):
        """Update spike type specific settings."""
        # Clear existing widgets
        for widget in self.spike_type_frame.winfo_children():
            widget.destroy()
        
        spike_type = self.spike_type.get()
        spike_settings = self.settings.get("spikeSettings", {})
        
        if spike_type == "gabor":
            self._create_gabor_settings(self.spike_type_frame, spike_settings.get("gabor", {}))
        elif spike_type == "exponential":
            self._create_exponential_settings(self.spike_type_frame, spike_settings.get("exponential", {}))
        elif spike_type == "template":
            self._create_template_settings(self.spike_type_frame, spike_settings.get("template", {}))
        elif spike_type == "truth":
            self._create_truth_settings(self.spike_type_frame, spike_settings.get("truth", {}))
    
    def _create_gabor_settings(self, parent: ttk.Frame, gabor_settings: Dict[str, Any]):
        """Create Gabor settings widgets."""
        # Variables
        self.gabor_rand_type = tk.StringVar(value=gabor_settings.get("randType", "list"))
        self.gabor_sigma = tk.StringVar(value=str(gabor_settings.get("sigma", [0.4, 0.5, 0.6])))
        self.gabor_f0 = tk.StringVar(value=str(gabor_settings.get("f0", [300, 400, 500])))
        self.gabor_theta = tk.StringVar(value=str(gabor_settings.get("theta", [0, 45, 90, 135, 180, 225, 270, 315])))
        self.gabor_width = tk.DoubleVar(value=gabor_settings.get("width", 4))
        
        row = 0
        ttk.Label(parent, text="Gabor設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        # Random type
        ttk.Label(parent, text="ランダムタイプ:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        rand_type_combo = ttk.Combobox(parent, textvariable=self.gabor_rand_type, width=27, state="readonly")
        rand_type_combo['values'] = ("list", "range")
        rand_type_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        row += 1
        
        # Sigma
        ttk.Label(parent, text="Sigma (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.gabor_sigma, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # F0
        ttk.Label(parent, text="F0 (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.gabor_f0, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Theta
        ttk.Label(parent, text="Theta (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.gabor_theta, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Width
        ttk.Label(parent, text="Width (ms):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0.1, to=100, increment=0.1, textvariable=self.gabor_width, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_exponential_settings(self, parent: ttk.Frame, exp_settings: Dict[str, Any]):
        """Create Exponential settings widgets."""
        # Variables
        self.exp_rand_type = tk.StringVar(value=exp_settings.get("randType", "list"))
        self.exp_ms_before = tk.StringVar(value=str(exp_settings.get("ms_before", [4.0])))
        self.exp_ms_after = tk.StringVar(value=str(exp_settings.get("ms_after", [4.0])))
        self.exp_negative_amplitude = tk.StringVar(value=str(exp_settings.get("negative_amplitude", [-1.0, -0.9])))
        self.exp_positive_amplitude = tk.StringVar(value=str(exp_settings.get("positive_amplitude", [0.1, 0.3])))
        self.exp_depolarization_ms = tk.StringVar(value=str(exp_settings.get("depolarization_ms", [0.1, 0.3])))
        self.exp_repolarization_ms = tk.StringVar(value=str(exp_settings.get("repolarization_ms", [0.4, 1.0])))
        self.exp_recovery_ms = tk.StringVar(value=str(exp_settings.get("recovery_ms", [0.8, 2.5])))
        self.exp_smooth_ms = tk.StringVar(value=str(exp_settings.get("smooth_ms", [0.05])))
        
        row = 0
        ttk.Label(parent, text="Exponential設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        # Random type
        ttk.Label(parent, text="ランダムタイプ:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        rand_type_combo = ttk.Combobox(parent, textvariable=self.exp_rand_type, width=27, state="readonly")
        rand_type_combo['values'] = ("list", "range")
        rand_type_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5)
        row += 1
        
        # ms_before
        ttk.Label(parent, text="ms_before (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_ms_before, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # ms_after
        ttk.Label(parent, text="ms_after (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_ms_after, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # negative_amplitude
        ttk.Label(parent, text="負の振幅 (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_negative_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # positive_amplitude
        ttk.Label(parent, text="正の振幅 (リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_positive_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # depolarization_ms
        ttk.Label(parent, text="脱分極時間 (ms, リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_depolarization_ms, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # repolarization_ms
        ttk.Label(parent, text="再分極時間 (ms, リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_repolarization_ms, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # recovery_ms
        ttk.Label(parent, text="回復時間 (ms, リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_recovery_ms, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # smooth_ms
        ttk.Label(parent, text="スムーズ時間 (ms, リスト形式):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.exp_smooth_ms, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_template_settings(self, parent: ttk.Frame, template_settings: Dict[str, Any]):
        """Create Template settings widgets."""
        self.template_path = tk.StringVar(value=template_settings.get("pathSpikeList", ""))
        
        row = 0
        ttk.Label(parent, text="Template設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        ttk.Label(parent, text="スパイクリストパス:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.template_path, width=25).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        ttk.Button(parent, text="参照", command=self._browse_template_file).grid(
            row=row, column=2, pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_truth_settings(self, parent: ttk.Frame, truth_settings: Dict[str, Any]):
        """Create Truth settings widgets."""
        self.truth_path = tk.StringVar(value=truth_settings.get("pathSpikeList", ""))
        
        row = 0
        ttk.Label(parent, text="Truth設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        ttk.Label(parent, text="スパイクリストパス:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.truth_path, width=25).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        ttk.Button(parent, text="参照", command=self._browse_truth_file).grid(
            row=row, column=2, pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_noise_settings_tab(self):
        """Create noise settings tab."""
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="ノイズ設定")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        noise_settings = self.settings.get("noiseSettings", {})
        
        # Variables
        self.noise_type = tk.StringVar(value=noise_settings.get("noiseType", "model"))
        
        row = 0
        
        # Noise type
        ttk.Label(frame, text="ノイズタイプ:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        noise_type_combo = ttk.Combobox(frame, textvariable=self.noise_type, width=27, state="readonly")
        noise_type_combo['values'] = ("none", "normal", "gaussian", "model", "truth")
        noise_type_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5)
        noise_type_combo.bind("<<ComboboxSelected>>", lambda e: self._update_noise_type_settings())
        row += 1
        
        # Noise type specific settings frame
        self.noise_type_frame = ttk.Frame(frame)
        self.noise_type_frame.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5, padx=5)
        row += 1
        
        self._update_noise_type_settings()
        
        frame.columnconfigure(1, weight=1)
    
    def _update_noise_type_settings(self):
        """Update noise type specific settings."""
        # Clear existing widgets
        for widget in self.noise_type_frame.winfo_children():
            widget.destroy()
        
        noise_type = self.noise_type.get()
        noise_settings = self.settings.get("noiseSettings", {})
        
        if noise_type == "model":
            self._create_model_noise_settings(self.noise_type_frame, noise_settings.get("model", {}))
        elif noise_type == "normal":
            self._create_normal_noise_settings(self.noise_type_frame, noise_settings.get("normal", {}))
        elif noise_type == "gaussian":
            self._create_gaussian_noise_settings(self.noise_type_frame, noise_settings.get("gaussian", {}))
        elif noise_type == "truth":
            self._create_truth_noise_settings(self.noise_type_frame, noise_settings.get("truth", {}))
    
    def _create_model_noise_settings(self, parent: ttk.Frame, model_settings: Dict[str, Any]):
        """Create Model noise settings widgets."""
        self.model_density = tk.DoubleVar(value=model_settings.get("density", 30000))
        self.model_margin = tk.DoubleVar(value=model_settings.get("margin", 200))
        self.model_inviolable_area = tk.DoubleVar(value=model_settings.get("inviolableArea", 0))
        
        row = 0
        ttk.Label(parent, text="Model設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        # Density
        ttk.Label(parent, text="密度 (cells/mm³):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=1000000, increment=1000, textvariable=self.model_density, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Margin
        ttk.Label(parent, text="マージン (μm):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=10000, increment=10, textvariable=self.model_margin, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Inviolable area
        ttk.Label(parent, text="禁止エリア (μm):").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=10000, increment=10, textvariable=self.model_inviolable_area, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_normal_noise_settings(self, parent: ttk.Frame, normal_settings: Dict[str, Any]):
        """Create Normal noise settings widgets."""
        self.normal_amplitude = tk.DoubleVar(value=normal_settings.get("amplitude", 10))
        
        row = 0
        ttk.Label(parent, text="Normal設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        ttk.Label(parent, text="振幅:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=10000, increment=1, textvariable=self.normal_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_gaussian_noise_settings(self, parent: ttk.Frame, gaussian_settings: Dict[str, Any]):
        """Create Gaussian noise settings widgets."""
        self.gaussian_amplitude = tk.DoubleVar(value=gaussian_settings.get("amplitude", 10))
        self.gaussian_location = tk.DoubleVar(value=gaussian_settings.get("location", 0))
        self.gaussian_scale = tk.DoubleVar(value=gaussian_settings.get("scale", 1))
        
        row = 0
        ttk.Label(parent, text="Gaussian設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        # Amplitude
        ttk.Label(parent, text="振幅:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=10000, increment=1, textvariable=self.gaussian_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Location
        ttk.Label(parent, text="位置:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=-1000, to=1000, increment=0.1, textvariable=self.gaussian_location, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Scale
        ttk.Label(parent, text="スケール:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0.1, to=100, increment=0.1, textvariable=self.gaussian_scale, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_truth_noise_settings(self, parent: ttk.Frame, truth_settings: Dict[str, Any]):
        """Create Truth noise settings widgets."""
        self.truth_noise_path = tk.StringVar(value=truth_settings.get("pathNoise", ""))
        self.truth_contacts_path = tk.StringVar(value=truth_settings.get("pathContacts", ""))
        
        row = 0
        ttk.Label(parent, text="Truth設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        ttk.Label(parent, text="ノイズファイルパス:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.truth_noise_path, width=25).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        ttk.Button(parent, text="参照", command=self._browse_truth_noise_file).grid(
            row=row, column=2, pady=2, padx=5
        )
        row += 1
        
        ttk.Label(parent, text="コンタクトファイルパス:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Entry(parent, textvariable=self.truth_contacts_path, width=25).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        ttk.Button(parent, text="参照", command=self._browse_truth_contacts_file).grid(
            row=row, column=2, pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_drift_settings_tab(self):
        """Create drift settings tab."""
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="ドリフト設定")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        drift_settings = self.settings.get("driftSettings", {})
        
        # Variables
        self.drift_enable = tk.BooleanVar(value=drift_settings.get("enable", True))
        self.drift_type = tk.StringVar(value=drift_settings.get("driftType", "random_walk"))
        
        row = 0
        
        # Enable
        ttk.Checkbutton(frame, text="ドリフトを有効にする", variable=self.drift_enable).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5, padx=5
        )
        row += 1
        
        # Drift type
        ttk.Label(frame, text="ドリフトタイプ:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        drift_type_combo = ttk.Combobox(frame, textvariable=self.drift_type, width=27, state="readonly")
        drift_type_combo['values'] = ("random_walk", "step", "oscillatory", "exponential")
        drift_type_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5)
        drift_type_combo.bind("<<ComboboxSelected>>", lambda e: self._update_drift_type_settings())
        row += 1
        
        # Drift type specific settings frame
        self.drift_type_frame = ttk.Frame(frame)
        self.drift_type_frame.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5, padx=5)
        row += 1
        
        self._update_drift_type_settings()
        
        frame.columnconfigure(1, weight=1)
    
    def _update_drift_type_settings(self):
        """Update drift type specific settings."""
        # Clear existing widgets
        for widget in self.drift_type_frame.winfo_children():
            widget.destroy()
        
        drift_type = self.drift_type.get()
        drift_settings = self.settings.get("driftSettings", {})
        
        drift_type_key = drift_type
        type_settings = drift_settings.get(drift_type_key, {})
        
        self._create_drift_type_settings(self.drift_type_frame, drift_type, type_settings)
    
    def _create_drift_type_settings(self, parent: ttk.Frame, drift_type: str, type_settings: Dict[str, Any]):
        """Create drift type specific settings widgets."""
        self.drift_amplitude = tk.DoubleVar(value=type_settings.get("amplitude", 50.0))
        self.drift_frequency = tk.DoubleVar(value=type_settings.get("frequency", 0.1))
        
        row = 0
        ttk.Label(parent, text=f"{drift_type}設定", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5
        )
        row += 1
        
        # Amplitude
        ttk.Label(parent, text="振幅:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=10000, increment=0.1, textvariable=self.drift_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        row += 1
        
        # Frequency
        ttk.Label(parent, text="周波数:").grid(row=row, column=0, sticky=tk.W, pady=2, padx=5)
        ttk.Spinbox(parent, from_=0, to=1000, increment=0.01, textvariable=self.drift_frequency, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=2, padx=5
        )
        
        parent.columnconfigure(1, weight=1)
    
    def _create_power_noise_settings_tab(self):
        """Create power noise settings tab."""
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="電源ノイズ設定")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        power_settings = self.settings.get("powerNoiseSettings", {})
        
        # Variables
        self.power_enable = tk.BooleanVar(value=power_settings.get("enable", False))
        self.power_frequency = tk.DoubleVar(value=power_settings.get("frequency", 50.0))
        self.power_amplitude = tk.DoubleVar(value=power_settings.get("amplitude", 20.0))
        
        row = 0
        
        # Enable
        ttk.Checkbutton(frame, text="電源ノイズを有効にする", variable=self.power_enable).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5, padx=5
        )
        row += 1
        
        # Frequency
        ttk.Label(frame, text="周波数 (Hz):").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=1000, increment=0.1, textvariable=self.power_frequency, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Amplitude
        ttk.Label(frame, text="振幅:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=0, to=10000, increment=0.1, textvariable=self.power_amplitude, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        
        frame.columnconfigure(1, weight=1)
    
    def _create_template_similarity_settings_tab(self):
        """Create template similarity control settings tab."""
        frame = tk.Frame(self.notebook, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(frame, text="テンプレート類似度制御")
        
        # Create inner frame with padding
        inner_frame = tk.Frame(frame, bg='white', padx=10, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Use inner_frame for widgets
        frame = inner_frame
        
        sim_settings = self.settings.get("templateSimilarityControlSettings", {})
        
        # Variables
        self.sim_enable = tk.BooleanVar(value=sim_settings.get("enable", False))
        self.sim_min_cosine = tk.DoubleVar(value=sim_settings.get("min_cosine_similarity", 0.7))
        self.sim_max_cosine = tk.DoubleVar(value=sim_settings.get("max_cosine_similarity", 0.95))
        self.sim_attempts = tk.IntVar(value=sim_settings.get("similarity_control_attempts", 100))
        
        row = 0
        
        # Enable
        ttk.Checkbutton(frame, text="類似度制御を有効にする", variable=self.sim_enable).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=5, padx=5
        )
        row += 1
        
        # Min cosine similarity
        ttk.Label(frame, text="最小コサイン類似度:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=-1, to=1, increment=0.01, textvariable=self.sim_min_cosine, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Max cosine similarity
        ttk.Label(frame, text="最大コサイン類似度:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=-1, to=1, increment=0.01, textvariable=self.sim_max_cosine, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        row += 1
        
        # Attempts
        ttk.Label(frame, text="試行回数:").grid(row=row, column=0, sticky=tk.W, pady=5, padx=5)
        ttk.Spinbox(frame, from_=1, to=10000, increment=1, textvariable=self.sim_attempts, width=30).grid(
            row=row, column=1, sticky=(tk.W, tk.E), pady=5, padx=5
        )
        
        frame.columnconfigure(1, weight=1)
    
    def _browse_save_dir(self):
        """Browse for save directory."""
        directory = filedialog.askdirectory(title="保存ディレクトリを選択")
        if directory:
            self.base_path_save_dir.set(directory)
    
    def _browse_template_file(self):
        """Browse for template file."""
        filename = filedialog.askopenfilename(title="テンプレートファイルを選択")
        if filename:
            self.template_path.set(filename)
    
    def _browse_truth_file(self):
        """Browse for truth file."""
        filename = filedialog.askopenfilename(title="Truthファイルを選択")
        if filename:
            self.truth_path.set(filename)
    
    def _browse_truth_noise_file(self):
        """Browse for truth noise file."""
        filename = filedialog.askopenfilename(title="Truthノイズファイルを選択")
        if filename:
            self.truth_noise_path.set(filename)
    
    def _browse_truth_contacts_file(self):
        """Browse for truth contacts file."""
        filename = filedialog.askopenfilename(title="Truthコンタクトファイルを選択")
        if filename:
            self.truth_contacts_path.set(filename)
    
    def _parse_list_string(self, value: str) -> list:
        """Parse list string to list.
        
        Args:
            value: String representation of list (e.g., "[1, 2, 3]" or "1, 2, 3")
            
        Returns:
            List of values
        """
        try:
            # Try to evaluate as Python literal
            result = eval(value)
            if isinstance(result, list):
                return result
            else:
                return [result]
        except:
            # If evaluation fails, try to split by comma
            try:
                return [float(x.strip()) for x in value.split(",")]
            except:
                return []
    
    def get_settings(self) -> Dict[str, Any]:
        """Get current settings from widgets.
        
        Returns:
            Settings dictionary
        """
        settings = {
            "baseSettings": {
                "name": self.base_name.get(),
                "pathSaveDir": self.base_path_save_dir.get() if self.base_path_save_dir.get() else None,
                "fs": self.base_fs.get(),
                "duration": self.base_duration.get(),
                "random_seed": self.base_random_seed.get(),
            },
            "spikeSettings": {
                "rate": self.spike_rate.get(),
                "isRefractory": self.spike_is_refractory.get(),
                "refractoryPeriod": self.spike_refractory_period.get(),
                "absolute_refractory_ratio": self.spike_absolute_refractory_ratio.get(),
                "amplitudeMax": self.spike_amplitude_max.get(),
                "amplitudeMin": self.spike_amplitude_min.get(),
                "attenTime": self.spike_atten_time.get(),
                "spikeType": self.spike_type.get(),
            },
            "noiseSettings": {
                "noiseType": self.noise_type.get(),
            },
            "driftSettings": {
                "enable": self.drift_enable.get(),
                "driftType": self.drift_type.get(),
            },
            "powerNoiseSettings": {
                "enable": self.power_enable.get(),
                "frequency": self.power_frequency.get(),
                "amplitude": self.power_amplitude.get(),
            },
            "templateSimilarityControlSettings": {
                "enable": self.sim_enable.get(),
                "min_cosine_similarity": self.sim_min_cosine.get(),
                "max_cosine_similarity": self.sim_max_cosine.get(),
                "similarity_control_attempts": self.sim_attempts.get(),
            },
        }
        
        # Add spike type specific settings
        spike_type = self.spike_type.get()
        if spike_type == "gabor" and hasattr(self, 'gabor_rand_type'):
            settings["spikeSettings"]["gabor"] = {
                "randType": self.gabor_rand_type.get(),
                "sigma": self._parse_list_string(self.gabor_sigma.get()),
                "f0": self._parse_list_string(self.gabor_f0.get()),
                "theta": self._parse_list_string(self.gabor_theta.get()),
                "width": self.gabor_width.get(),
            }
        elif spike_type == "exponential" and hasattr(self, 'exp_rand_type'):
            settings["spikeSettings"]["exponential"] = {
                "randType": self.exp_rand_type.get(),
                "ms_before": self._parse_list_string(self.exp_ms_before.get()),
                "ms_after": self._parse_list_string(self.exp_ms_after.get()),
                "negative_amplitude": self._parse_list_string(self.exp_negative_amplitude.get()),
                "positive_amplitude": self._parse_list_string(self.exp_positive_amplitude.get()),
                "depolarization_ms": self._parse_list_string(self.exp_depolarization_ms.get()),
                "repolarization_ms": self._parse_list_string(self.exp_repolarization_ms.get()),
                "recovery_ms": self._parse_list_string(self.exp_recovery_ms.get()),
                "smooth_ms": self._parse_list_string(self.exp_smooth_ms.get()),
            }
        elif spike_type == "template" and hasattr(self, 'template_path'):
            settings["spikeSettings"]["template"] = {
                "pathSpikeList": self.template_path.get(),
            }
        elif spike_type == "truth" and hasattr(self, 'truth_path'):
            settings["spikeSettings"]["truth"] = {
                "pathSpikeList": self.truth_path.get(),
            }
        
        # Add noise type specific settings
        noise_type = self.noise_type.get()
        if noise_type == "model" and hasattr(self, 'model_density'):
            settings["noiseSettings"]["model"] = {
                "density": self.model_density.get(),
                "margin": self.model_margin.get(),
                "inviolableArea": self.model_inviolable_area.get(),
            }
        elif noise_type == "normal" and hasattr(self, 'normal_amplitude'):
            settings["noiseSettings"]["normal"] = {
                "amplitude": self.normal_amplitude.get(),
            }
        elif noise_type == "gaussian" and hasattr(self, 'gaussian_amplitude'):
            settings["noiseSettings"]["gaussian"] = {
                "amplitude": self.gaussian_amplitude.get(),
                "location": self.gaussian_location.get(),
                "scale": self.gaussian_scale.get(),
            }
        elif noise_type == "truth" and hasattr(self, 'truth_noise_path'):
            settings["noiseSettings"]["truth"] = {
                "pathNoise": self.truth_noise_path.get(),
                "pathContacts": self.truth_contacts_path.get(),
            }
        
        # Add drift type specific settings
        drift_type = self.drift_type.get()
        if hasattr(self, 'drift_amplitude'):
            settings["driftSettings"][drift_type] = {
                "amplitude": self.drift_amplitude.get(),
                "frequency": self.drift_frequency.get(),
            }
        
        return settings
    
    def load_settings(self, settings: Dict[str, Any]):
        """Load settings into widgets.
        
        Args:
            settings: Settings dictionary
        """
        self.settings = settings
        
        # Load base settings
        base = settings.get("baseSettings", {})
        self.base_name.set(base.get("name", ""))
        self.base_fs.set(base.get("fs", 30000))
        self.base_duration.set(base.get("duration", 10))
        self.base_random_seed.set(base.get("random_seed", 0))
        if base.get("pathSaveDir"):
            self.base_path_save_dir.set(str(base.get("pathSaveDir")))
        
        # Load spike settings
        spike = settings.get("spikeSettings", {})
        self.spike_rate.set(spike.get("rate", 10))
        self.spike_is_refractory.set(spike.get("isRefractory", True))
        self.spike_refractory_period.set(spike.get("refractoryPeriod", 3))
        self.spike_absolute_refractory_ratio.set(spike.get("absolute_refractory_ratio", 1.0))
        self.spike_amplitude_max.set(spike.get("amplitudeMax", 100))
        self.spike_amplitude_min.set(spike.get("amplitudeMin", 90))
        self.spike_atten_time.set(spike.get("attenTime", 25))
        self.spike_type.set(spike.get("spikeType", "exponential"))
        self._update_spike_type_settings()
        
        # Load noise settings
        noise = settings.get("noiseSettings", {})
        self.noise_type.set(noise.get("noiseType", "model"))
        self._update_noise_type_settings()
        
        # Load drift settings
        drift = settings.get("driftSettings", {})
        self.drift_enable.set(drift.get("enable", True))
        self.drift_type.set(drift.get("driftType", "random_walk"))
        self._update_drift_type_settings()
        
        # Load power noise settings
        power = settings.get("powerNoiseSettings", {})
        self.power_enable.set(power.get("enable", False))
        self.power_frequency.set(power.get("frequency", 50.0))
        self.power_amplitude.set(power.get("amplitude", 20.0))
        
        # Load template similarity settings
        sim = settings.get("templateSimilarityControlSettings", {})
        self.sim_enable.set(sim.get("enable", False))
        self.sim_min_cosine.set(sim.get("min_cosine_similarity", 0.7))
        self.sim_max_cosine.set(sim.get("max_cosine_similarity", 0.95))
        self.sim_attempts.set(sim.get("similarity_control_attempts", 100))
