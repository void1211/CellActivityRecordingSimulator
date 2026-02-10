"""Signal plot widget for displaying electrode signals."""

from typing import Optional, Dict, Any
import numpy as np
from pathlib import Path

try:
    from PyQt5.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel,
        QSlider, QDoubleSpinBox, QComboBox, QPushButton, QShortcut
    )
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QKeySequence
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
    from matplotlib.figure import Figure
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    QLabel = None

if PYQT_AVAILABLE:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.cm import ScalarMappable


class SignalPlotWidget(QWidget):
    """Widget for displaying electrode signals with waveform and colormap views."""
    
    def __init__(self, parent: Optional[QWidget] = None):
        """Initialize the signal plot widget.
        
        Args:
            parent: Parent widget
        """
        super().__init__(parent)
        
        if not PYQT_AVAILABLE:
            from PyQt5.QtWidgets import QLabel as ErrorLabel, QVBoxLayout as ErrorLayout
            from PyQt5.QtCore import Qt as ErrorQt
            error_label = ErrorLabel("matplotlib または PyQt5 が利用できません")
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

        # プロット更新の軽量化: 表示中タブのみ描画・スライダーはスロットリング
        self._spatial_cache: Optional[Dict[str, Any]] = None  # Spatial colormap のレイアウトキャッシュ
        self._update_throttle_timer = QTimer(self)
        self._update_throttle_timer.setSingleShot(True)
        self._update_throttle_timer.timeout.connect(self._update_plots)
        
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
        self.window_duration_spin.setRange(0.001, 10.0)  # min 1 ms
        self.window_duration_spin.setDecimals(3)  # 0.001 s (1 ms) を表示するため
        self.window_duration_spin.setSingleStep(0.001)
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
        
        # キー送り: →/←で時間を進退。ステップは窓幅に対する倍率（1.0=1窓分）
        control_layout.addWidget(QLabel("Step (win):"))
        self.key_step_spin = QDoubleSpinBox()
        self.key_step_spin.setRange(0.01, 10.0)
        self.key_step_spin.setDecimals(2)
        self.key_step_spin.setValue(1.0)
        self.key_step_spin.setToolTip("→/←キーで送る量（窓幅の倍率。1.0=1窓分）")
        control_layout.addWidget(self.key_step_spin)
        self._key_right_shortcut = QShortcut(QKeySequence(Qt.Key_Right), self, context=Qt.WidgetWithChildrenShortcut)
        self._key_right_shortcut.activated.connect(self._on_key_step_forward)
        self._key_left_shortcut = QShortcut(QKeySequence(Qt.Key_Left), self, context=Qt.WidgetWithChildrenShortcut)
        self._key_left_shortcut.activated.connect(self._on_key_step_back)
        
        # Spatial カラーマップのデータ処理（底を0にする方法を選択）
        control_layout.addWidget(QLabel("Spatial scale:"))
        self.spatial_scale_combo = QComboBox()
        self.spatial_scale_combo.addItem("生データ(対称)", "raw")
        self.spatial_scale_combo.addItem("絶対値", "abs")
        self.spatial_scale_combo.addItem("ベースライン(data−min)", "baseline_min")
        self.spatial_scale_combo.addItem("ベースライン(min−10)", "baseline_fixed")
        self.spatial_scale_combo.setToolTip("Spatial Colormap の表示: 生データ/絶対値/底0のベースライン")
        self.spatial_scale_combo.currentIndexChanged.connect(self._on_spatial_scale_changed)
        control_layout.addWidget(self.spatial_scale_combo)
        # カラーバー範囲（Spatial Colormap）
        control_layout.addWidget(QLabel("Cbar min:"))
        self.spatial_cbar_min_spin = QDoubleSpinBox()
        self.spatial_cbar_min_spin.setRange(-1e6, 1e6)
        self.spatial_cbar_min_spin.setDecimals(2)
        self.spatial_cbar_min_spin.setValue(0.0)
        self.spatial_cbar_min_spin.valueChanged.connect(self._on_spatial_cbar_range_changed)
        control_layout.addWidget(self.spatial_cbar_min_spin)
        control_layout.addWidget(QLabel("Cbar max:"))
        self.spatial_cbar_max_spin = QDoubleSpinBox()
        self.spatial_cbar_max_spin.setRange(-1e6, 1e6)
        self.spatial_cbar_max_spin.setDecimals(2)
        self.spatial_cbar_max_spin.setValue(100.0)
        self.spatial_cbar_max_spin.valueChanged.connect(self._on_spatial_cbar_range_changed)
        control_layout.addWidget(self.spatial_cbar_max_spin)
        
        main_layout.addLayout(control_layout)
        
        # Time slider
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(1000)
        self.time_slider.setValue(0)
        self.time_slider.valueChanged.connect(self._on_slider_changed)
        main_layout.addWidget(self.time_slider)
        
        # Tab widget for different views（表示中タブのみ描画するため切り替え時に再描画）
        self.tab_widget = QTabWidget()
        self.tab_widget.currentChanged.connect(self._update_plots)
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
        QApplication.setOverrideCursor(Qt.WaitCursor)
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
        finally:
            QApplication.restoreOverrideCursor()
    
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
        self._spatial_cache = None  # レイアウト変更のためキャッシュ無効化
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
        """Handle slider change（スロットリングで連続ドラッグ時の負荷を軽減）."""
        self.time_start = value / 100.0
        self.time_start_spin.blockSignals(True)
        self.time_start_spin.setValue(self.time_start)
        self.time_start_spin.blockSignals(False)
        self._update_throttle_timer.start(50)  # 50ms まとめてから 1 回だけ更新
    
    def _on_key_step_forward(self):
        """→キー: 時間を Step (窓幅倍率) だけ進める."""
        if self.signal_data is None or self.signal_data.shape[1] == 0:
            return
        total_duration = self.signal_data.shape[1] / self.fs
        max_start = max(0, total_duration - self.time_window_duration)
        step = self.key_step_spin.value() * self.time_window_duration  # 窓幅に対する倍率
        self.time_start = min(self.time_start + step, max_start)
        self.time_start_spin.blockSignals(True)
        self.time_start_spin.setValue(self.time_start)
        self.time_start_spin.blockSignals(False)
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(int(self.time_start * 100))
        self.time_slider.blockSignals(False)
        self._update_plots()
    
    def _on_key_step_back(self):
        """←キー: 時間を Step (窓幅倍率) だけ戻す."""
        step = self.key_step_spin.value() * self.time_window_duration  # 窓幅に対する倍率
        self.time_start = max(0.0, self.time_start - step)
        self.time_start_spin.blockSignals(True)
        self.time_start_spin.setValue(self.time_start)
        self.time_start_spin.blockSignals(False)
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(int(self.time_start * 100))
        self.time_slider.blockSignals(False)
        self._update_plots()
    
    def _on_spatial_scale_changed(self, _index: int):
        """Spatial カラーマップのスケールモード変更 → キャッシュ無効化して再描画."""
        self._spatial_cache = None
        self._update_plots()

    def _on_spatial_cbar_range_changed(self):
        """Spatial カラーバー範囲の変更 → キャッシュ無効化して再描画."""
        self._spatial_cache = None
        self._update_plots()
    
    def _update_plots(self):
        """表示中のタブのみ更新して負荷を軽減する."""
        if not getattr(self, "waveform_canvas", None):
            return
        if self.signal_data is None:
            self._clear_plots()
            return
        idx = self.tab_widget.currentIndex()
        if idx == 0:
            self._plot_waveform()
        elif idx == 1:
            self._plot_colormap()
        else:
            self._plot_spatial_colormap()
    
    def _plot_waveform(self):
        """Plot signal waveforms."""
        fig = self.waveform_canvas.figure
        fig.clear()
        
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            self.waveform_canvas.draw_idle()
            return
        
        ax = fig.add_subplot(111)
        
        # Calculate time range
        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        
        if start_sample >= end_sample:
            self.waveform_canvas.draw_idle()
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
        
        ax.grid(True, alpha=0.3)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
        self.waveform_canvas.draw_idle()
    
    def _plot_colormap(self):
        """Plot signal as colormap."""
        fig = self.colormap_canvas.figure
        fig.clear()
        
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            self.colormap_canvas.draw_idle()
            return
        
        ax = fig.add_subplot(111)
        
        # Calculate time range
        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        
        if start_sample >= end_sample:
            self.colormap_canvas.draw_idle()
            return
        
        # Extract time window
        time_samples = np.arange(start_sample, end_sample) / self.fs
        signal_window = self.signal_data[:, start_sample:end_sample]
        
        # Create colormap
        im = ax.imshow(signal_window, aspect='auto', origin='lower', 
                      extent=[time_samples[0], time_samples[-1], 0, signal_window.shape[0]],
                      cmap='hot', interpolation='nearest')
        
        # Use symmetric colormap normalization
        vmax = np.max(np.abs(signal_window))
        if vmax > 0:
            im.set_clim(-vmax, vmax)
        
        fig.colorbar(im, ax=ax, label='Amplitude', orientation='horizontal', shrink=0.8, pad=0.12)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.18)
        self.colormap_canvas.draw_idle()
    
    def _plot_spatial_colormap(self):
        """電極配置に合わせて固定でボックスを並べ、各ボックスの塗りつぶし色を
        そのチャンネルの現在時間窓内の最大値でカラーマッピングする。
        レイアウトが変わらないときは色だけ更新して軽量化。
        """
        fig = self.spatial_colormap_canvas.figure
        if self.signal_data is None or self.signal_data.shape[0] == 0:
            fig.clear()
            self.spatial_colormap_canvas.draw_idle()
            return
        if self.probe_data is None:
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'Probe configuration not available',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
            self.spatial_colormap_canvas.draw_idle()
            self._spatial_cache = None
            return

        start_sample = int(self.time_start * self.fs)
        end_sample = int((self.time_start + self.time_window_duration) * self.fs)
        end_sample = min(end_sample, self.signal_data.shape[1])
        if start_sample >= end_sample:
            if self._spatial_cache is None:
                fig.clear()
            self.spatial_colormap_canvas.draw_idle()
            return

        signal_window = self.signal_data[:, start_sample:end_sample]
        num_channels = signal_window.shape[0]
        # 各チャンネルで時間窓内の最大値を参照
        values = np.max(signal_window, axis=1)

        probe_ids = self.probe_data.get("id", [])
        probe_x = np.array(self.probe_data.get("x", []), dtype=float)
        probe_y = np.array(self.probe_data.get("y", []), dtype=float)
        probe_z = np.array(self.probe_data.get("z", []), dtype=float)
        if len(probe_ids) != num_channels:
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5,
                   f'Channel count mismatch\nSignal: {num_channels}, Probe: {len(probe_ids)}',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
            self.spatial_colormap_canvas.draw_idle()
            self._spatial_cache = None
            return

        # 選択されたスケールモードで表示値を計算し、norm/cmap を決める（カラーバー範囲は常に Cbar min/max）
        scale_mode = "raw"
        if getattr(self, "spatial_scale_combo", None) is not None:
            scale_mode = self.spatial_scale_combo.currentData() or "raw"
        data_full = self.signal_data
        data_min_full = float(data_full.min())
        cbar_min = self.spatial_cbar_min_spin.value()
        cbar_max = self.spatial_cbar_max_spin.value()
        if cbar_min >= cbar_max:
            cbar_max = cbar_min + 1.0

        if scale_mode == "raw":
            values_plot = values
            # TwoSlopeNorm は vmin < vcenter(0) < vmax が必須
            vmin_raw = cbar_min if cbar_min < 0 else -1.0
            vmax_raw = cbar_max if cbar_max > 0 else 1.0
            if vmin_raw >= vmax_raw:
                vmin_raw, vmax_raw = -1.0, 1.0
            norm_fixed = TwoSlopeNorm(vmin=vmin_raw, vcenter=0, vmax=vmax_raw)
            cmap_name = "hot"
        elif scale_mode == "abs":
            values_plot = np.abs(values)
            norm_fixed = Normalize(vmin=cbar_min, vmax=cbar_max)
            cmap_name = "hot"
        elif scale_mode == "baseline_min":
            baseline = data_min_full
            values_plot = values - baseline
            norm_fixed = Normalize(vmin=cbar_min, vmax=cbar_max)
            cmap_name = "hot"
        else:  # baseline_fixed: data - (min - 10)
            baseline = data_min_full - 10.0
            values_plot = values - baseline
            norm_fixed = Normalize(vmin=cbar_min, vmax=cbar_max)
            cmap_name = "hot"
        cmap = plt.get_cmap(cmap_name)
        cbar_label = "Amplitude" if scale_mode == "raw" else "Amplitude (0=floor)"

        layout_key = (num_channels, tuple(probe_x.tolist()), tuple(probe_y.tolist()), tuple(probe_z.tolist()), scale_mode, cbar_min, cbar_max)
        cache = self._spatial_cache
        if cache is not None and cache.get("layout_key") == layout_key:
            # レイアウト同一 → 色だけ更新
            rects = cache["rects"]
            for i, rect in enumerate(rects):
                if i < len(values_plot):
                    rect.set_facecolor(cmap(norm_fixed(values_plot[i])))
            self.spatial_colormap_canvas.draw_idle()
            return

        fig.clear()
        ax = fig.add_subplot(111)
        horiz = probe_y
        vert = probe_x
        if len(probe_z) == len(probe_y) and np.ptp(probe_z) > np.ptp(probe_y):
            horiz = probe_z
        all_pos = np.column_stack([horiz, vert])
        min_dist = np.inf
        for i in range(len(all_pos)):
            for j in range(i + 1, len(all_pos)):
                d = np.linalg.norm(all_pos[i] - all_pos[j])
                if d > 0:
                    min_dist = min(min_dist, d)
        if np.isfinite(min_dist) and min_dist > 0:
            box_size = min_dist * 0.8
        else:
            box_size = max(np.ptp(horiz), np.ptp(vert), 1.0) * 0.1 if (np.ptp(horiz) > 0 or np.ptp(vert) > 0) else 10.0
        for i in range(num_channels):
            color = cmap(norm_fixed(values_plot[i]))
            # 描画座標 (横, 縦) = (horiz, vert)、左が Y=0 になるよう xlim で設定
            rect = Rectangle(
                (horiz[i] - box_size / 2, vert[i] - box_size / 2),
                box_size, box_size,
                facecolor=color, edgecolor='gray', linewidth=0.5
            )
            ax.add_patch(rect)
        ax.set_aspect('equal')
        margin = box_size * 0.5
        x_left = min(0.0, float(np.min(horiz)) - margin)
        x_right = float(np.max(horiz)) + margin
        ax.set_xlim(x_left, x_right)
        ax.autoscale_view(scalex=False, scaley=True)
        sm = ScalarMappable(cmap=cmap, norm=norm_fixed)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, label=cbar_label, orientation='horizontal', shrink=0.8, pad=0.12)
        cbar.ax.tick_params(labelsize=8)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.18)
        self._spatial_cache = {
            "layout_key": layout_key,
            "rects": list(ax.patches),
            "ax": ax,
            "sm": sm,
            "cbar": cbar,
            "cmap": cmap,
        }
        self.spatial_colormap_canvas.draw_idle()
    
    def _clear_plots(self):
        """Clear all plots."""
        self._spatial_cache = None
        if getattr(self, "waveform_canvas", None):
            self.waveform_canvas.figure.clear()
            self.waveform_canvas.draw_idle()
        if getattr(self, "colormap_canvas", None):
            self.colormap_canvas.figure.clear()
            self.colormap_canvas.draw_idle()
        if getattr(self, "spatial_colormap_canvas", None):
            self.spatial_colormap_canvas.figure.clear()
            self.spatial_colormap_canvas.draw_idle()
