"""Settings widget for GUI application using PyQt5."""

from typing import Optional, Dict, Any
import json
import random
import sys

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel, QLineEdit,
        QSpinBox, QDoubleSpinBox, QCheckBox, QPushButton, QComboBox,
        QFileDialog, QGroupBox, QFormLayout, QScrollArea,
        QDialog, QTextEdit, QDialogButtonBox
    )
    from PyQt5.QtCore import Qt, pyqtSignal
    from PyQt5.QtGui import QFont
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False


class SettingsWidget(QWidget):
    """Widget for editing simulation settings using PyQt."""
    
    def __init__(self, parent: Optional[QWidget] = None, settings: Optional[Dict[str, Any]] = None):
        """Initialize settings widget.
        
        Args:
            parent: Parent widget
            settings: Initial settings dictionary (optional)
        """
        super().__init__(parent)
        
        # Get default settings first
        if settings is None:
            settings = self._get_default_settings()
        self.settings = settings
        # パラメータごとのコメント（key 例: "baseSettings.fs"）
        self._param_comments: Dict[str, str] = {}
        
        # Create main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Create tab widget
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        # Create tabs
        self._create_base_settings_tab()
        self._create_cell_settings_tab()
        self._create_spike_settings_tab()
        self._create_noise_settings_tab()
        self._create_drift_settings_tab()
        self._create_power_noise_settings_tab()
        self._create_template_similarity_settings_tab()
        
        # Load settings if provided
        if settings:
            self.load_settings(settings)
    
    def _get_default_settings(self) -> Dict[str, Any]:
        """Get default settings dictionary."""
        try:
            try:
                from ..settings.config import default_settings
            except ImportError:
                # Fallback for direct execution
                import sys
                from pathlib import Path
                sys.path.insert(0, str(Path(__file__).parent.parent.parent))
                from cellactivityrecodingsimulator.settings.config import default_settings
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
                    "noise_compute_device": "auto",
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
                "cellSettings": {
                    "cell_body_radius_um": 7.5,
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
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Create scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tab)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        # Name
        self.base_name = QLineEdit()
        self.base_name.setText(self.settings.get("baseSettings", {}).get("name", ""))
        content_layout.addRow("名前:", self._make_row_with_comment("baseSettings.name", self.base_name))
        
        # Sampling frequency
        self.base_fs = QDoubleSpinBox()
        self.base_fs.setRange(1000, 100000)
        self.base_fs.setSingleStep(1000)
        self.base_fs.setValue(self.settings.get("baseSettings", {}).get("fs", 30000))
        content_layout.addRow("サンプリング周波数 (Hz):", self._make_row_with_comment("baseSettings.fs", self.base_fs))
        
        # Duration
        self.base_duration = QDoubleSpinBox()
        self.base_duration.setRange(0.1, 3600)
        self.base_duration.setSingleStep(0.1)
        self.base_duration.setValue(self.settings.get("baseSettings", {}).get("duration", 10))
        content_layout.addRow("記録時間 (秒):", self._make_row_with_comment("baseSettings.duration", self.base_duration))
        
        # Random seed
        self.base_random_seed = QSpinBox()
        self.base_random_seed.setRange(0, 999999)
        self.base_random_seed.setValue(self.settings.get("baseSettings", {}).get("random_seed", 0))
        content_layout.addRow("ランダムシード:", self._make_row_with_comment("baseSettings.random_seed", self.base_random_seed))
        
        # Noise compute device (CPU / GPU)
        self.base_noise_compute_device = QComboBox()
        self.base_noise_compute_device.addItems(["自動 (CuPy があれば GPU)", "CPU", "GPU"])
        device = self.settings.get("baseSettings", {}).get("noise_compute_device", "auto")
        idx = {"auto": 0, "cpu": 1, "gpu": 2}.get(device, 0)
        self.base_noise_compute_device.setCurrentIndex(idx)
        content_layout.addRow("ノイズ計算:", self._make_row_with_comment("baseSettings.noise_compute_device", self.base_noise_compute_device))
        
        # Save directory
        save_dir_row = QWidget()
        save_dir_layout = QHBoxLayout(save_dir_row)
        save_dir_layout.setContentsMargins(0, 0, 0, 0)
        self.base_path_save_dir = QLineEdit()
        self.base_path_save_dir.setText(str(self.settings.get("baseSettings", {}).get("pathSaveDir", "") or ""))
        browse_btn = QPushButton("参照")
        browse_btn.clicked.connect(self._browse_save_dir)
        save_dir_layout.addWidget(self.base_path_save_dir)
        save_dir_layout.addWidget(browse_btn)
        comment_btn = QPushButton("…")
        comment_btn.setToolTip("コメントを編集")
        comment_btn.setFixedWidth(28)
        comment_btn.clicked.connect(lambda: self._open_comment_popup("baseSettings.pathSaveDir"))
        save_dir_layout.addWidget(comment_btn)
        content_layout.addRow("保存ディレクトリ:", save_dir_row)
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "基本設定")

    def _create_cell_settings_tab(self):
        """Create cell settings tab (細胞体の大きさ)."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        cell_settings = self.settings.get("cellSettings", {})
        self.cell_body_radius_um = QDoubleSpinBox()
        self.cell_body_radius_um.setRange(0.1, 500)
        self.cell_body_radius_um.setSingleStep(0.5)
        self.cell_body_radius_um.setValue(cell_settings.get("cell_body_radius_um", 7.5))
        self.cell_body_radius_um.setSuffix(" μm")
        content_layout.addRow("細胞体の半径:", self._make_row_with_comment("cellSettings.cell_body_radius_um", self.cell_body_radius_um))
        content_layout.addRow(
            QLabel(""),
            QLabel("ランダム配置時、この値の2倍以上の間隔で細胞を配置します。")
        )
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "細胞設定")
    
    def _create_spike_settings_tab(self):
        """Create spike settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tab)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        spike_settings = self.settings.get("spikeSettings", {})
        
        # Spike rate
        self.spike_rate = QDoubleSpinBox()
        self.spike_rate.setRange(0.1, 1000)
        self.spike_rate.setSingleStep(0.1)
        self.spike_rate.setValue(spike_settings.get("rate", 10))
        content_layout.addRow("平均スパイクレート (Hz):", self._make_row_with_comment("spikeSettings.rate", self.spike_rate))
        
        # Is refractory
        self.spike_is_refractory = QCheckBox("不応期を有効にする")
        self.spike_is_refractory.setChecked(spike_settings.get("isRefractory", True))
        content_layout.addRow("", self.spike_is_refractory)
        
        # Refractory period
        self.spike_refractory_period = QDoubleSpinBox()
        self.spike_refractory_period.setRange(0, 100)
        self.spike_refractory_period.setSingleStep(0.1)
        self.spike_refractory_period.setValue(spike_settings.get("refractoryPeriod", 3))
        content_layout.addRow("不応期 (ms):", self._make_row_with_comment("spikeSettings.refractoryPeriod", self.spike_refractory_period))
        
        # Absolute refractory ratio
        self.spike_absolute_refractory_ratio = QDoubleSpinBox()
        self.spike_absolute_refractory_ratio.setRange(0, 1)
        self.spike_absolute_refractory_ratio.setSingleStep(0.1)
        self.spike_absolute_refractory_ratio.setValue(spike_settings.get("absolute_refractory_ratio", 1.0))
        content_layout.addRow("絶対不応期比率:", self._make_row_with_comment("spikeSettings.absolute_refractory_ratio", self.spike_absolute_refractory_ratio))
        
        # Amplitude max
        self.spike_amplitude_max = QDoubleSpinBox()
        self.spike_amplitude_max.setRange(0, 10000)
        self.spike_amplitude_max.setSingleStep(1)
        self.spike_amplitude_max.setValue(spike_settings.get("amplitudeMax", 100))
        content_layout.addRow("最大振幅:", self._make_row_with_comment("spikeSettings.amplitudeMax", self.spike_amplitude_max))
        
        # Amplitude min
        self.spike_amplitude_min = QDoubleSpinBox()
        self.spike_amplitude_min.setRange(0, 10000)
        self.spike_amplitude_min.setSingleStep(1)
        self.spike_amplitude_min.setValue(spike_settings.get("amplitudeMin", 90))
        content_layout.addRow("最小振幅:", self._make_row_with_comment("spikeSettings.amplitudeMin", self.spike_amplitude_min))
        
        # Attenuation time
        self.spike_atten_time = QDoubleSpinBox()
        self.spike_atten_time.setRange(0, 1000)
        self.spike_atten_time.setSingleStep(1)
        self.spike_atten_time.setValue(spike_settings.get("attenTime", 25))
        content_layout.addRow("減衰時間 (μm):", self._make_row_with_comment("spikeSettings.attenTime", self.spike_atten_time))
        
        # Spike type
        self.spike_type = QComboBox()
        self.spike_type.addItems(["gabor", "exponential", "template", "truth"])
        self.spike_type.setCurrentText(spike_settings.get("spikeType", "exponential"))
        self.spike_type.currentTextChanged.connect(self._update_spike_type_settings)
        content_layout.addRow("スパイクタイプ:", self._make_row_with_comment("spikeSettings.spikeType", self.spike_type))
        
        # Spike type specific settings (placeholder for now)
        self.spike_type_widget = QWidget()
        self.spike_type_layout = QVBoxLayout(self.spike_type_widget)
        content_layout.addRow("", self.spike_type_widget)
        
        self._update_spike_type_settings()
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "スパイク設定")
    
    def _create_noise_settings_tab(self):
        """Create noise settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        noise_settings = self.settings.get("noiseSettings", {})
        
        # Noise type
        self.noise_type = QComboBox()
        self.noise_type.addItems(["none", "normal", "gaussian", "model", "truth"])
        self.noise_type.setCurrentText(noise_settings.get("noiseType", "model"))
        self.noise_type.currentTextChanged.connect(self._update_noise_type_settings)
        content_layout.addRow("ノイズタイプ:", self._make_row_with_comment("noiseSettings.noiseType", self.noise_type))
        
        # Noise type specific settings
        self.noise_type_widget = QWidget()
        self.noise_type_layout = QVBoxLayout(self.noise_type_widget)
        content_layout.addRow("", self.noise_type_widget)
        
        self._update_noise_type_settings()
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "ノイズ設定")
    
    def _create_drift_settings_tab(self):
        """Create drift settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        drift_settings = self.settings.get("driftSettings", {})
        
        # Enable
        self.drift_enable = QCheckBox("ドリフトを有効にする")
        self.drift_enable.setChecked(drift_settings.get("enable", True))
        content_layout.addRow("", self.drift_enable)
        
        # Drift type
        self.drift_type = QComboBox()
        self.drift_type.addItems(["random_walk", "step", "oscillatory", "exponential"])
        self.drift_type.setCurrentText(drift_settings.get("driftType", "random_walk"))
        self.drift_type.currentTextChanged.connect(self._update_drift_type_settings)
        content_layout.addRow("ドリフトタイプ:", self._make_row_with_comment("driftSettings.driftType", self.drift_type))
        
        # Drift type specific settings
        self.drift_type_widget = QWidget()
        self.drift_type_layout = QVBoxLayout(self.drift_type_widget)
        content_layout.addRow("", self.drift_type_widget)
        
        self._update_drift_type_settings()
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "ドリフト設定")
    
    def _create_power_noise_settings_tab(self):
        """Create power noise settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        power_settings = self.settings.get("powerNoiseSettings", {})
        
        # Enable
        self.power_enable = QCheckBox("電源ノイズを有効にする")
        self.power_enable.setChecked(power_settings.get("enable", False))
        content_layout.addRow("", self.power_enable)
        
        # Frequency
        self.power_frequency = QDoubleSpinBox()
        self.power_frequency.setRange(0, 1000)
        self.power_frequency.setSingleStep(0.1)
        self.power_frequency.setValue(power_settings.get("frequency", 50.0))
        content_layout.addRow("周波数 (Hz):", self._make_row_with_comment("powerNoiseSettings.frequency", self.power_frequency))
        
        # Amplitude
        self.power_amplitude = QDoubleSpinBox()
        self.power_amplitude.setRange(0, 10000)
        self.power_amplitude.setSingleStep(0.1)
        self.power_amplitude.setValue(power_settings.get("amplitude", 20.0))
        content_layout.addRow("振幅:", self._make_row_with_comment("powerNoiseSettings.amplitude", self.power_amplitude))
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "電源ノイズ設定")
    
    def _create_template_similarity_settings_tab(self):
        """Create template similarity control settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        
        content = QWidget()
        content_layout = QFormLayout(content)
        content_layout.setSpacing(10)
        
        sim_settings = self.settings.get("templateSimilarityControlSettings", {})
        
        # Enable
        self.sim_enable = QCheckBox("類似度制御を有効にする")
        self.sim_enable.setChecked(sim_settings.get("enable", False))
        content_layout.addRow("", self.sim_enable)
        
        # Min cosine similarity
        self.sim_min_cosine = QDoubleSpinBox()
        self.sim_min_cosine.setRange(-1, 1)
        self.sim_min_cosine.setSingleStep(0.01)
        self.sim_min_cosine.setValue(sim_settings.get("min_cosine_similarity", 0.7))
        content_layout.addRow("最小コサイン類似度:", self._make_row_with_comment("templateSimilarityControlSettings.min_cosine_similarity", self.sim_min_cosine))
        
        # Max cosine similarity
        self.sim_max_cosine = QDoubleSpinBox()
        self.sim_max_cosine.setRange(-1, 1)
        self.sim_max_cosine.setSingleStep(0.01)
        self.sim_max_cosine.setValue(sim_settings.get("max_cosine_similarity", 0.95))
        content_layout.addRow("最大コサイン類似度:", self._make_row_with_comment("templateSimilarityControlSettings.max_cosine_similarity", self.sim_max_cosine))
        
        # Attempts
        self.sim_attempts = QSpinBox()
        self.sim_attempts.setRange(1, 10000)
        self.sim_attempts.setValue(sim_settings.get("similarity_control_attempts", 100))
        content_layout.addRow("試行回数:", self._make_row_with_comment("templateSimilarityControlSettings.similarity_control_attempts", self.sim_attempts))
        
        layout.addWidget(content)
        self.tab_widget.addTab(tab, "テンプレート類似度制御")
    
    def _update_spike_type_settings(self):
        """Update spike type specific settings."""
        # Clear existing widgets
        while self.spike_type_layout.count():
            child = self.spike_type_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        spike_type = self.spike_type.currentText()
        spike_settings = self.settings.get("spikeSettings", {})
        
        if spike_type == "gabor":
            self._create_gabor_settings_widget(spike_settings.get("gabor", {}))
        elif spike_type == "exponential":
            self._create_exponential_settings_widget(spike_settings.get("exponential", {}))
        elif spike_type == "template":
            self._create_template_settings_widget(spike_settings.get("template", {}))
        elif spike_type == "truth":
            self._create_truth_settings_widget(spike_settings.get("truth", {}))
    
    def _update_noise_type_settings(self):
        """Update noise type specific settings."""
        # Clear existing widgets
        while self.noise_type_layout.count():
            child = self.noise_type_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        noise_type = self.noise_type.currentText()
        noise_settings = self.settings.get("noiseSettings", {})
        
        if noise_type == "model":
            self._create_model_noise_settings_widget(noise_settings.get("model", {}))
        # Add other noise types as needed
    
    def _update_drift_type_settings(self):
        """Update drift type specific settings."""
        # Clear existing widgets
        while self.drift_type_layout.count():
            child = self.drift_type_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        drift_type = self.drift_type.currentText()
        drift_settings = self.settings.get("driftSettings", {})
        
        type_settings = drift_settings.get(drift_type, {})
        self._create_drift_type_settings_widget(drift_type, type_settings)
    
    def _create_gabor_settings_widget(self, gabor_settings: Dict[str, Any]):
        """Create Gabor settings widgets."""
        group = QGroupBox("Gabor設定")
        layout = QFormLayout()
        
        # Rand type
        self.gabor_rand_type = QComboBox()
        self.gabor_rand_type.addItems(["list", "range"])
        self.gabor_rand_type.setCurrentText(gabor_settings.get("randType", "list"))
        layout.addRow("ランダムタイプ:", self.gabor_rand_type)
        
        # Sigma
        self.gabor_sigma = QLineEdit()
        self.gabor_sigma.setText(self._list_to_string(gabor_settings.get("sigma", [0.4, 0.5, 0.6])))
        layout.addRow("Sigma (リスト形式):", self.gabor_sigma)
        
        # f0
        self.gabor_f0 = QLineEdit()
        self.gabor_f0.setText(self._list_to_string(gabor_settings.get("f0", [300, 400, 500])))
        layout.addRow("f0 (リスト形式):", self.gabor_f0)
        
        # theta
        self.gabor_theta = QLineEdit()
        self.gabor_theta.setText(self._list_to_string(gabor_settings.get("theta", [0, 45, 90, 135, 180, 225, 270, 315])))
        layout.addRow("Theta (リスト形式):", self.gabor_theta)
        
        # Width
        self.gabor_width = QDoubleSpinBox()
        self.gabor_width.setRange(0, 100)
        self.gabor_width.setSingleStep(0.1)
        self.gabor_width.setValue(gabor_settings.get("width", 4))
        layout.addRow("Width:", self.gabor_width)
        
        group.setLayout(layout)
        self.spike_type_layout.addWidget(group)
    
    def _create_exponential_settings_widget(self, exp_settings: Dict[str, Any]):
        """Create Exponential settings widgets."""
        group = QGroupBox("Exponential設定")
        layout = QFormLayout()
        
        # Rand type
        self.exp_rand_type = QComboBox()
        self.exp_rand_type.addItems(["list", "range", "random"])
        self.exp_rand_type.setCurrentText(exp_settings.get("randType", "list"))
        layout.addRow("ランダムタイプ:", self.exp_rand_type)
        
        # ms_before
        self.exp_ms_before = QLineEdit()
        self.exp_ms_before.setText(self._list_to_string(exp_settings.get("ms_before", [4.0])))
        layout.addRow("ms_before (リスト形式):", self.exp_ms_before)
        
        # ms_after
        self.exp_ms_after = QLineEdit()
        self.exp_ms_after.setText(self._list_to_string(exp_settings.get("ms_after", [4.0])))
        layout.addRow("ms_after (リスト形式):", self.exp_ms_after)
        
        # negative_amplitude
        self.exp_negative_amplitude = QLineEdit()
        self.exp_negative_amplitude.setText(self._list_to_string(exp_settings.get("negative_amplitude", [-1.0, -0.9])))
        layout.addRow("negative_amplitude (リスト形式):", self.exp_negative_amplitude)
        
        # positive_amplitude
        self.exp_positive_amplitude = QLineEdit()
        self.exp_positive_amplitude.setText(self._list_to_string(exp_settings.get("positive_amplitude", [0.1, 0.3])))
        layout.addRow("positive_amplitude (リスト形式):", self.exp_positive_amplitude)
        
        # depolarization_ms
        self.exp_depolarization_ms = QLineEdit()
        self.exp_depolarization_ms.setText(self._list_to_string(exp_settings.get("depolarization_ms", [0.1, 0.3])))
        layout.addRow("depolarization_ms (リスト形式):", self.exp_depolarization_ms)
        
        # repolarization_ms
        self.exp_repolarization_ms = QLineEdit()
        self.exp_repolarization_ms.setText(self._list_to_string(exp_settings.get("repolarization_ms", [0.4, 1.0])))
        layout.addRow("repolarization_ms (リスト形式):", self.exp_repolarization_ms)
        
        # recovery_ms
        self.exp_recovery_ms = QLineEdit()
        self.exp_recovery_ms.setText(self._list_to_string(exp_settings.get("recovery_ms", [0.8, 2.5])))
        layout.addRow("recovery_ms (リスト形式):", self.exp_recovery_ms)
        
        # smooth_ms
        self.exp_smooth_ms = QLineEdit()
        self.exp_smooth_ms.setText(self._list_to_string(exp_settings.get("smooth_ms", [0.05])))
        layout.addRow("smooth_ms (リスト形式):", self.exp_smooth_ms)
        
        # 生理学的に妥当な範囲でランダムに決定
        exp_random_btn = QPushButton("ランダムに決定（生理学的に妥当な範囲）")
        exp_random_btn.setToolTip(
            "細胞外スパイク波形として妥当な範囲内で各パラメータを1つランダムに決定します。\n"
            " depolarization < repolarization、positive < |negative| 等の制約を満たします。"
        )
        exp_random_btn.clicked.connect(self._randomize_exponential_physiological)
        layout.addRow("", exp_random_btn)
        
        group.setLayout(layout)
        self.spike_type_layout.addWidget(group)
    
    def _randomize_exponential_physiological(self):
        """指数スパイクのパラメータを生理学的に妥当な範囲でランダムに1セット決定する。"""
        if not hasattr(self, "exp_depolarization_ms"):
            return
        # 時間的制約: 脱分極(上昇) < 再分極(下降); 窓が各フェーズを包含
        depolarization_ms = round(random.uniform(0.05, 0.22), 3)
        repolarization_ms = round(random.uniform(max(0.25, depolarization_ms + 0.05), 0.9), 3)
        recovery_ms = round(random.uniform(0.6, 2.2), 3)
        smooth_ms = round(random.uniform(0.02, 0.07), 3)
        ms_before = round(random.uniform(1.5, 4.0), 2)
        ms_after = round(random.uniform(max(2.5, repolarization_ms + recovery_ms + 0.3), 6.0), 2)
        # 振幅: 主ピーク(negative)が優位、positive は after-hyperpolarization で小さい
        negative_amplitude = round(random.uniform(-1.0, -0.5), 3)
        pos_max = min(0.35, abs(negative_amplitude) * 0.45)
        positive_amplitude = round(random.uniform(0.05, pos_max), 3)
        
        self.exp_depolarization_ms.setText(self._list_to_string([depolarization_ms]))
        self.exp_repolarization_ms.setText(self._list_to_string([repolarization_ms]))
        self.exp_recovery_ms.setText(self._list_to_string([recovery_ms]))
        self.exp_smooth_ms.setText(self._list_to_string([smooth_ms]))
        self.exp_ms_before.setText(self._list_to_string([ms_before]))
        self.exp_ms_after.setText(self._list_to_string([ms_after]))
        self.exp_negative_amplitude.setText(self._list_to_string([negative_amplitude]))
        self.exp_positive_amplitude.setText(self._list_to_string([positive_amplitude]))
    
    def _create_template_settings_widget(self, template_settings: Dict[str, Any]):
        """Create Template settings widgets."""
        group = QGroupBox("Template設定")
        layout = QFormLayout()
        
        # Path spike list
        path_layout = QHBoxLayout()
        self.template_path_spike_list = QLineEdit()
        self.template_path_spike_list.setText(template_settings.get("pathSpikeList", ""))
        browse_btn = QPushButton("参照")
        browse_btn.clicked.connect(lambda: self._browse_file(self.template_path_spike_list, "スパイクリストファイルを選択"))
        path_layout.addWidget(self.template_path_spike_list)
        path_layout.addWidget(browse_btn)
        layout.addRow("スパイクリストパス:", path_layout)
        
        group.setLayout(layout)
        self.spike_type_layout.addWidget(group)
    
    def _create_truth_settings_widget(self, truth_settings: Dict[str, Any]):
        """Create Truth settings widgets."""
        group = QGroupBox("Truth設定")
        layout = QFormLayout()
        
        # Path spike list
        path_layout = QHBoxLayout()
        self.truth_path_spike_list = QLineEdit()
        self.truth_path_spike_list.setText(truth_settings.get("pathSpikeList", ""))
        browse_btn = QPushButton("参照")
        browse_btn.clicked.connect(lambda: self._browse_file(self.truth_path_spike_list, "スパイクリストファイルを選択"))
        path_layout.addWidget(self.truth_path_spike_list)
        path_layout.addWidget(browse_btn)
        layout.addRow("スパイクリストパス:", path_layout)
        
        group.setLayout(layout)
        self.spike_type_layout.addWidget(group)
    
    def _list_to_string(self, value: Any) -> str:
        """Convert list to string representation."""
        if isinstance(value, list):
            return ", ".join(str(v) for v in value)
        return str(value)
    
    def _string_to_list(self, value: str) -> list:
        """Convert string to list."""
        if not value.strip():
            return []
        try:
            # Try to parse as Python list literal
            import ast
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        # Fallback: split by comma
        return [float(x.strip()) if x.strip().replace('.', '').replace('-', '').isdigit() else x.strip() 
                for x in value.split(',') if x.strip()]
    
    def _browse_file(self, line_edit: QLineEdit, title: str):
        """Browse for file."""
        file_path, _ = QFileDialog.getOpenFileName(self, title)
        if file_path:
            line_edit.setText(file_path)
    
    def _create_model_noise_settings_widget(self, model_settings: Dict[str, Any]):
        """Create Model noise settings widgets."""
        group = QGroupBox("Model設定")
        layout = QFormLayout()
        
        self.model_density = QDoubleSpinBox()
        self.model_density.setRange(0, 1000000)
        self.model_density.setSingleStep(1000)
        self.model_density.setValue(model_settings.get("density", 30000))
        layout.addRow("密度 (cells/mm³):", self.model_density)
        
        self.model_margin = QDoubleSpinBox()
        self.model_margin.setRange(0, 10000)
        self.model_margin.setSingleStep(10)
        self.model_margin.setValue(model_settings.get("margin", 200))
        layout.addRow("マージン (μm):", self.model_margin)
        
        self.model_inviolable_area = QDoubleSpinBox()
        self.model_inviolable_area.setRange(0, 10000)
        self.model_inviolable_area.setSingleStep(10)
        self.model_inviolable_area.setValue(model_settings.get("inviolableArea", 0))
        layout.addRow("禁止エリア (μm):", self.model_inviolable_area)
        
        self.model_use_manual_range = QCheckBox("生成範囲を手動で指定 (X/Y/Z)")
        self.model_use_manual_range.setChecked(model_settings.get("use_manual_range", False))
        layout.addRow("", self.model_use_manual_range)
        
        def _v(key: str, default: float) -> float:
            v = model_settings.get(key)
            return float(v) if v is not None else default
        self.model_range_x_min = QDoubleSpinBox()
        self.model_range_x_min.setRange(-100000, 100000)
        self.model_range_x_min.setValue(_v("range_x_min", -500))
        layout.addRow("X 最小 (μm):", self.model_range_x_min)
        self.model_range_x_max = QDoubleSpinBox()
        self.model_range_x_max.setRange(-100000, 100000)
        self.model_range_x_max.setValue(_v("range_x_max", 500))
        layout.addRow("X 最大 (μm):", self.model_range_x_max)
        self.model_range_y_min = QDoubleSpinBox()
        self.model_range_y_min.setRange(-100000, 100000)
        self.model_range_y_min.setValue(_v("range_y_min", -500))
        layout.addRow("Y 最小 (μm):", self.model_range_y_min)
        self.model_range_y_max = QDoubleSpinBox()
        self.model_range_y_max.setRange(-100000, 100000)
        self.model_range_y_max.setValue(_v("range_y_max", 500))
        layout.addRow("Y 最大 (μm):", self.model_range_y_max)
        self.model_range_z_min = QDoubleSpinBox()
        self.model_range_z_min.setRange(-100000, 100000)
        self.model_range_z_min.setValue(_v("range_z_min", -500))
        layout.addRow("Z 最小 (μm):", self.model_range_z_min)
        self.model_range_z_max = QDoubleSpinBox()
        self.model_range_z_max.setRange(-100000, 100000)
        self.model_range_z_max.setValue(_v("range_z_max", 500))
        layout.addRow("Z 最大 (μm):", self.model_range_z_max)
        self._update_model_range_editable()
        self.model_use_manual_range.stateChanged.connect(self._update_model_range_editable)
        
        group.setLayout(layout)
        self.noise_type_layout.addWidget(group)
    
    def _update_model_range_editable(self):
        """Enable/disable manual range spinboxes based on checkbox."""
        if not hasattr(self, "model_use_manual_range"):
            return
        enabled = self.model_use_manual_range.isChecked()
        for name in ("model_range_x_min", "model_range_x_max", "model_range_y_min", "model_range_y_max",
                     "model_range_z_min", "model_range_z_max"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(enabled)
    
    def _create_drift_type_settings_widget(self, drift_type: str, type_settings: Dict[str, Any]):
        """Create drift type specific settings widgets."""
        group = QGroupBox(f"{drift_type}設定")
        layout = QFormLayout()
        
        self.drift_amplitude = QDoubleSpinBox()
        self.drift_amplitude.setRange(0, 10000)
        self.drift_amplitude.setSingleStep(0.1)
        self.drift_amplitude.setValue(type_settings.get("amplitude", 50.0))
        layout.addRow("振幅:", self.drift_amplitude)
        
        self.drift_frequency = QDoubleSpinBox()
        self.drift_frequency.setRange(0, 1000)
        self.drift_frequency.setSingleStep(0.01)
        self.drift_frequency.setValue(type_settings.get("frequency", 0.1))
        layout.addRow("周波数:", self.drift_frequency)
        
        group.setLayout(layout)
        self.drift_type_layout.addWidget(group)
    
    def _browse_save_dir(self):
        """Browse for save directory."""
        directory = QFileDialog.getExistingDirectory(self, "保存ディレクトリを選択")
        if directory:
            self.base_path_save_dir.setText(directory)
    
    def _make_row_with_comment(self, key: str, main_widget: QWidget) -> QWidget:
        """Wrap a parameter widget with a comment button on the right."""
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(main_widget)
        comment_btn = QPushButton("…")
        comment_btn.setToolTip("コメントを編集")
        comment_btn.setFixedWidth(28)
        comment_btn.clicked.connect(lambda: self._open_comment_popup(key))
        row_layout.addWidget(comment_btn)
        return row
    
    def _open_comment_popup(self, key: str):
        """Open popup to edit comment for the given parameter key."""
        dlg = QDialog(self)
        dlg.setWindowTitle(f"コメント: {key}")
        layout = QVBoxLayout(dlg)
        te = QTextEdit()
        te.setPlainText(self._param_comments.get(key, ""))
        te.setPlaceholderText("このパラメータ用のコメントを入力…")
        te.setMinimumSize(400, 120)
        layout.addWidget(te)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        layout.addWidget(bb)
        if dlg.exec_() == QDialog.Accepted:
            self._param_comments[key] = te.toPlainText().strip()
    
    def get_settings(self) -> Dict[str, Any]:
        """Get current settings from widgets.
        
        Returns:
            Settings dictionary
        """
        settings = {
            "baseSettings": {
                "name": self.base_name.text(),
                "pathSaveDir": self.base_path_save_dir.text() if self.base_path_save_dir.text() else None,
                "fs": self.base_fs.value(),
                "duration": self.base_duration.value(),
                "random_seed": self.base_random_seed.value(),
                "noise_compute_device": ["auto", "cpu", "gpu"][self.base_noise_compute_device.currentIndex()],
            },
            "cellSettings": {
                "cell_body_radius_um": self.cell_body_radius_um.value() if hasattr(self, "cell_body_radius_um") else 7.5,
            },
            "spikeSettings": {
                "rate": self.spike_rate.value(),
                "isRefractory": self.spike_is_refractory.isChecked(),
                "refractoryPeriod": self.spike_refractory_period.value(),
                "absolute_refractory_ratio": self.spike_absolute_refractory_ratio.value(),
                "amplitudeMax": self.spike_amplitude_max.value(),
                "amplitudeMin": self.spike_amplitude_min.value(),
                "attenTime": self.spike_atten_time.value(),
                "spikeType": self.spike_type.currentText(),
            },
            "noiseSettings": {
                "noiseType": self.noise_type.currentText(),
            },
            "driftSettings": {
                "enable": self.drift_enable.isChecked(),
                "driftType": self.drift_type.currentText(),
            },
            "powerNoiseSettings": {
                "enable": self.power_enable.isChecked(),
                "frequency": self.power_frequency.value(),
                "amplitude": self.power_amplitude.value(),
            },
            "templateSimilarityControlSettings": {
                "enable": self.sim_enable.isChecked(),
                "min_cosine_similarity": self.sim_min_cosine.value(),
                "max_cosine_similarity": self.sim_max_cosine.value(),
                "similarity_control_attempts": self.sim_attempts.value(),
            },
        }
        
        # Add spike type specific settings
        spike_type = self.spike_type.currentText()
        if spike_type == "gabor" and hasattr(self, 'gabor_rand_type'):
            settings["spikeSettings"]["gabor"] = {
                "randType": self.gabor_rand_type.currentText(),
                "sigma": self._string_to_list(self.gabor_sigma.text()),
                "f0": self._string_to_list(self.gabor_f0.text()),
                "theta": self._string_to_list(self.gabor_theta.text()),
                "width": self.gabor_width.value(),
            }
        elif spike_type == "exponential" and hasattr(self, 'exp_rand_type'):
            settings["spikeSettings"]["exponential"] = {
                "randType": self.exp_rand_type.currentText(),
                "ms_before": self._string_to_list(self.exp_ms_before.text()),
                "ms_after": self._string_to_list(self.exp_ms_after.text()),
                "negative_amplitude": self._string_to_list(self.exp_negative_amplitude.text()),
                "positive_amplitude": self._string_to_list(self.exp_positive_amplitude.text()),
                "depolarization_ms": self._string_to_list(self.exp_depolarization_ms.text()),
                "repolarization_ms": self._string_to_list(self.exp_repolarization_ms.text()),
                "recovery_ms": self._string_to_list(self.exp_recovery_ms.text()),
                "smooth_ms": self._string_to_list(self.exp_smooth_ms.text()),
            }
        elif spike_type == "template" and hasattr(self, 'template_path_spike_list'):
            settings["spikeSettings"]["template"] = {
                "pathSpikeList": self.template_path_spike_list.text(),
            }
        elif spike_type == "truth" and hasattr(self, 'truth_path_spike_list'):
            settings["spikeSettings"]["truth"] = {
                "pathSpikeList": self.truth_path_spike_list.text(),
            }
        
        # Add noise type specific settings
        if self.noise_type.currentText() == "model" and hasattr(self, 'model_density'):
            use_manual = getattr(self, "model_use_manual_range", None) and self.model_use_manual_range.isChecked()
            model_dict = {
                "density": self.model_density.value(),
                "margin": self.model_margin.value(),
                "inviolableArea": self.model_inviolable_area.value(),
                "use_manual_range": use_manual,
            }
            if hasattr(self, "model_range_x_min"):
                model_dict["range_x_min"] = self.model_range_x_min.value()
                model_dict["range_x_max"] = self.model_range_x_max.value()
                model_dict["range_y_min"] = self.model_range_y_min.value()
                model_dict["range_y_max"] = self.model_range_y_max.value()
                model_dict["range_z_min"] = self.model_range_z_min.value()
                model_dict["range_z_max"] = self.model_range_z_max.value()
            settings["noiseSettings"]["model"] = model_dict
        
        # Add drift type specific settings
        if hasattr(self, 'drift_amplitude'):
            drift_type = self.drift_type.currentText()
            settings["driftSettings"][drift_type] = {
                "amplitude": self.drift_amplitude.value(),
                "frequency": self.drift_frequency.value(),
            }
        
        # パラメータコメントを設定ファイルに含める（対応する値の横にコメントとして保存）
        if getattr(self, "_param_comments", None):
            settings["_comments"] = dict(self._param_comments)
        return settings
    
    def load_settings(self, settings: Dict[str, Any]):
        """Load settings into widgets.
        
        Args:
            settings: Settings dictionary
        """
        self.settings = settings
        if getattr(self, "_param_comments", None) is not None:
            self._param_comments.clear()
            self._param_comments.update(settings.get("_comments", {}))
        
        # Load base settings
        base = settings.get("baseSettings", {})
        self.base_name.setText(base.get("name", ""))
        self.base_fs.setValue(base.get("fs", 30000))
        self.base_duration.setValue(base.get("duration", 10))
        self.base_random_seed.setValue(base.get("random_seed", 0))
        device = base.get("noise_compute_device", "auto")
        self.base_noise_compute_device.setCurrentIndex({"auto": 0, "cpu": 1, "gpu": 2}.get(device, 0))
        if base.get("pathSaveDir"):
            self.base_path_save_dir.setText(str(base.get("pathSaveDir")))
        # Load cell settings
        cell = settings.get("cellSettings", {})
        if hasattr(self, "cell_body_radius_um"):
            self.cell_body_radius_um.setValue(cell.get("cell_body_radius_um", 7.5))
        
        # Load other settings similarly
        # (Implementation can be expanded as needed)
