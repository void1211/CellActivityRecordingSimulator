"""Plot widget for displaying cell and probe configurations (3-panel view, overlap highlight, editable)."""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QTabWidget, QHBoxLayout, QCheckBox,
        QScrollArea, QLabel, QFrame, QGridLayout,
    )
    from PyQt5.QtCore import Qt, pyqtSignal
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle, Circle
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    pyqtSignal = None
    Rectangle = Circle = None
    FigureCanvas = None  # type: ignore[misc, assignment]
    Figure = None  # type: ignore[misc, assignment]

if PYQT_AVAILABLE:
    import matplotlib.pyplot as plt


def _compute_overlap_violations(
    x: List[float], y: List[float], z: List[float],
    cell_body_radius_um: float,
) -> np.ndarray:
    """Return boolean array True where cell violates min distance (2 * radius)."""
    if cell_body_radius_um <= 0 or len(x) < 2:
        return np.zeros(len(x), dtype=bool)
    pts = np.array([x, y, z], dtype=float).T
    n = len(pts)
    min_dist = 2.0 * cell_body_radius_um
    violating = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j])
            if d < min_dist:
                violating[i] = True
                violating[j] = True
    return violating


# 軸の最小スパン（μm）。これより狭いデータでも枠がつぶれないようにする
_PLOT_AXIS_MIN_SPAN = 50.0
_PLOT_AXIS_MARGIN = 0.1  # データ範囲に対する余白（10%）


def _set_axis_limits_fixed(ax, xdata: List[float], ydata: List[float],
                           min_span: float = _PLOT_AXIS_MIN_SPAN,
                           margin: float = _PLOT_AXIS_MARGIN) -> None:
    """Set axis limits with min span; use same span for x/y so aspect=equal does not override limits."""
    if not xdata and not ydata:
        half = min_span / 2.0
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        return
    xs = np.asarray(xdata) if xdata else np.array([0.0])
    ys = np.asarray(ydata) if ydata else np.array([0.0])
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    span_x = max(x_max - x_min, min_span)
    span_y = max(y_max - y_min, min_span)
    # Use same span for both axes so set_aspect('equal') + set_box_aspect(1) do not ignore limits
    span = max(span_x, span_y)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    pad = span * margin
    half_span = span / 2.0 + pad
    ax.set_xlim(cx - half_span, cx + half_span)
    ax.set_ylim(cy - half_span, cy + half_span)


def _set_axis_square(ax) -> None:
    """Make the axes box square (matplotlib 3.3+)."""
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        pass


class PlotWidget(QWidget):
    """Widget for placement plot (combined 3-panel XY/XZ/YZ) and signal plot tabs."""

    cells_edited = pyqtSignal(dict) if pyqtSignal else None  # type: ignore
    probe_edited = pyqtSignal(dict) if pyqtSignal else None  # type: ignore

    def __init__(self, parent: Optional[QWidget] = None):
        """Initialize the plot widget.
        
        Args:
            parent: Parent widget
        """
        super().__init__(parent)
        
        if not PYQT_AVAILABLE:
            from PyQt5.QtWidgets import QLabel
            error_label = QLabel("matplotlib または PyQt が利用できません")
            error_label.setAlignment(Qt.AlignCenter)
            layout = QVBoxLayout(self)
            layout.addWidget(error_label)
            return
        
        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Tab widget (only combined plot tab for placement; signal tab added below)
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        self.combined_tab = QWidget()
        self.tab_widget.addTab(self.combined_tab, "統合プロット")
        
        # Combined tab: checkboxes for visibility
        self.show_cells_cb = QCheckBox("条件細胞")
        self.show_cells_cb.setChecked(True)
        self.show_probe_cb = QCheckBox("電極")
        self.show_probe_cb.setChecked(True)
        self.show_noise_cb = QCheckBox("ノイズ細胞")
        self.show_noise_cb.setChecked(True)
        self.show_ids_cb = QCheckBox("ID表示")
        self.show_ids_cb.setChecked(True)
        self.show_cells_cb.stateChanged.connect(self._redraw_combined)
        self.show_probe_cb.stateChanged.connect(self._redraw_combined)
        self.show_noise_cb.stateChanged.connect(self._redraw_combined)
        self.show_ids_cb.stateChanged.connect(self._redraw_combined)
        combined_check_layout = QHBoxLayout()
        combined_check_layout.addWidget(self.show_cells_cb)
        combined_check_layout.addWidget(self.show_probe_cb)
        combined_check_layout.addWidget(self.show_noise_cb)
        combined_check_layout.addWidget(self.show_ids_cb)
        combined_check_layout.addStretch()
        
        # Signal plot tab
        try:
            from .signal_plot_widget_qt import SignalPlotWidget
            self.signal_tab = SignalPlotWidget()
            self.tab_widget.addTab(self.signal_tab, "信号プロット")
        except ImportError:
            self.signal_tab = None
        
        # 条件細胞スパイク波形タブ（スクロール可能）
        self.spike_waveforms_tab = QWidget()
        self.spike_waveforms_scroll = QScrollArea()
        self.spike_waveforms_scroll.setWidgetResizable(True)
        self.spike_waveforms_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.spike_waveforms_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.spike_waveforms_content = QWidget()
        self.spike_waveforms_layout = QGridLayout(self.spike_waveforms_content)
        self.spike_waveforms_layout.setContentsMargins(4, 4, 4, 4)
        self.spike_waveforms_scroll.setWidget(self.spike_waveforms_content)
        spike_waveforms_outer = QVBoxLayout(self.spike_waveforms_tab)
        spike_waveforms_outer.setContentsMargins(0, 0, 0, 0)
        spike_waveforms_outer.addWidget(self.spike_waveforms_scroll)
        self.tab_widget.addTab(self.spike_waveforms_tab, "条件細胞スパイク波形")
        self._spike_waveform_settings: Optional[Dict[str, Any]] = None
        
        self.combined_canvas = FigureCanvas(Figure(figsize=(9, 3)))
        combined_layout = QVBoxLayout(self.combined_tab)
        combined_layout.setContentsMargins(0, 0, 0, 0)
        combined_layout.addLayout(combined_check_layout)
        combined_layout.addWidget(self.combined_canvas)
        
        # Store current data and cell_body_radius for overlap coloring
        self.cells_data: Optional[Dict[str, Any]] = None
        self.probe_data: Optional[Dict[str, Any]] = None
        self.noise_cells_data: Optional[Dict[str, Any]] = None
        self._cell_body_radius_um: float = 7.5
        self._combined_pick_cid = None
        self._combined_button_cid = None
        # Selection for click-to-move: first click = select, second click = move to that position
        self._edit_selected_role: Optional[str] = None  # "cells" | "probe"
        self._edit_selected_index: Optional[int] = None
        self._ax_xy = self._ax_xz = self._ax_yz = None  # set in _plot_combined for button_press
    
    def update_cells_plot(
        self,
        cells_data: Optional[Dict[str, Any]] = None,
        cell_body_radius_um: Optional[float] = None,
    ):
        """Store cells data and radius (used by combined plot)."""
        if cells_data is not None:
            self.cells_data = cells_data
        if cell_body_radius_um is not None:
            self._cell_body_radius_um = cell_body_radius_um
    
    def update_probe_plot(self, probe_data: Optional[Dict[str, Any]] = None):
        """Store probe data (used by combined plot)."""
        if probe_data is not None:
            self.probe_data = probe_data
    
    def update_combined_plot(self, 
                            cells_data: Optional[Dict[str, Any]] = None,
                            probe_data: Optional[Dict[str, Any]] = None,
                            noise_cells_data: Optional[Dict[str, Any]] = None,
                            cell_body_radius_um: Optional[float] = None):
        """Update the combined plot (3-panel). Overlap violation coloring uses cell_body_radius_um."""
        if cells_data is not None:
            self.cells_data = cells_data
        if probe_data is not None:
            self.probe_data = probe_data
        if cell_body_radius_um is not None:
            self._cell_body_radius_um = cell_body_radius_um
        # Always update noise_cells_data so that None clears it when switching condition
        self.noise_cells_data = noise_cells_data
        
        self._update_noise_checkbox_state()
        self._plot_combined(
            self.combined_canvas,
            self.cells_data,
            self.probe_data,
            self.noise_cells_data,
        )
    
    def _update_noise_checkbox_state(self):
        """Enable noise checkbox only when noise data is available."""
        if hasattr(self, "show_noise_cb"):
            has_noise = (
                self.noise_cells_data is not None
                and len(self.noise_cells_data.get("x", [])) > 0
            )
            self.show_noise_cb.setEnabled(has_noise)
            if not has_noise:
                self.show_noise_cb.setChecked(False)
    
    def _redraw_combined(self):
        """Redraw combined plot when checkbox state changes."""
        self._plot_combined(
            self.combined_canvas,
            self.cells_data,
            self.probe_data,
            self.noise_cells_data,
        )
    
    def update_all_plots(self,
                        cells_data: Optional[Dict[str, Any]] = None,
                        probe_data: Optional[Dict[str, Any]] = None,
                        noise_cells_data: Optional[Dict[str, Any]] = None,
                        cell_body_radius_um: Optional[float] = None,
                        settings: Optional[Dict[str, Any]] = None):
        """Update combined plot and condition-cell spike waveforms (cells/probe data stored)."""
        self.update_cells_plot(cells_data, cell_body_radius_um=cell_body_radius_um)
        self.update_probe_plot(probe_data)
        self.update_combined_plot(cells_data, probe_data, noise_cells_data, cell_body_radius_um=cell_body_radius_um)
        if settings is not None:
            self._spike_waveform_settings = settings
        self._update_spike_waveforms_tab()
    
    def _update_spike_waveforms_tab(self):
        """条件細胞のスパイク波形をタブに描画する（スクロール可能）。gabor/exponential 時のみ生成。"""
        layout = self.spike_waveforms_layout
        # 既存の子ウィジェットを削除
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        cells_data = self.cells_data
        settings = self._spike_waveform_settings
        spike_type = (settings or {}).get("spikeSettings", {}).get("spikeType", "")
        if not cells_data or not settings or spike_type not in ("gabor", "exponential"):
            placeholder = QLabel("条件細胞と設定（スパイクタイプ gabor または exponential）を読み込むと波形を表示します。")
            placeholder.setWordWrap(True)
            placeholder.setStyleSheet("color: gray; padding: 12px;")
            layout.addWidget(placeholder, 0, 0, 1, 3)
            return
        ids = cells_data.get("id", [])
        n_cells = max(len(ids), len(cells_data.get("x", [])), len(cells_data.get("y", [])), len(cells_data.get("z", [])))
        if n_cells == 0:
            placeholder = QLabel("条件細胞がありません。")
            placeholder.setStyleSheet("color: gray; padding: 12px;")
            layout.addWidget(placeholder, 0, 0, 1, 3)
            return
        try:
            from ..generators.template import BaseTemplate
        except Exception:
            placeholder = QLabel("スパイクテンプレート生成モジュールを読み込めませんでした。")
            placeholder.setStyleSheet("color: gray; padding: 12px;")
            layout.addWidget(placeholder, 0, 0, 1, 3)
            return
        fs = float(settings.get("baseSettings", {}).get("fs", 30000.0))
        n_cols = 3
        for i in range(n_cells):
            try:
                template_obj = BaseTemplate.generate(settings)
                wav = template_obj.get_template()
            except Exception:
                wav = np.zeros(int(fs * 0.01))  # 10 ms fallback
            wav = np.asarray(wav).ravel()
            t_ms = np.arange(len(wav)) / fs * 1000.0
            cell_id = ids[i] if i < len(ids) else i
            cell_widget = QWidget()
            cell_layout = QVBoxLayout(cell_widget)
            cell_layout.setContentsMargins(2, 2, 2, 2)
            lbl = QLabel(f"ID: {cell_id}")
            lbl.setAlignment(Qt.AlignCenter)
            cell_layout.addWidget(lbl)
            size_inch = 2.2
            fig = Figure(figsize=(size_inch, size_inch))
            ax = fig.add_subplot(111)
            ax.plot(t_ms, wav, color="C0", linewidth=0.8)
            ax.set_xlabel("Time (ms)", fontsize=7)
            ax.tick_params(axis="both", labelsize=6)
            try:
                ax.set_box_aspect(1)
            except AttributeError:
                pass
            fig.tight_layout(pad=0.3)
            canvas = FigureCanvas(fig)
            canvas.setMinimumSize(int(size_inch * 80), int(size_inch * 80))
            cell_layout.addWidget(canvas)
            row_idx, col_idx = i // n_cols, i % n_cols
            layout.addWidget(cell_widget, row_idx, col_idx)
    
    def _on_combined_pick(self, event):
        """First click: select cell or electrode (highlight and wait for second click to move)."""
        if event.ind is None or len(event.ind) == 0:
            return
        idx = int(event.ind[0])
        role = getattr(event.artist, "_plot_role", None)
        if role == "cells" and self.cells_data is not None:
            xl = self.cells_data.get("x", [])
            if idx >= len(xl):
                return
            self._edit_selected_role = "cells"
            self._edit_selected_index = idx
            self._redraw_combined()
        elif role == "probe" and self.probe_data is not None:
            xl = self.probe_data.get("x", [])
            if idx >= len(xl):
                return
            self._edit_selected_role = "probe"
            self._edit_selected_index = idx
            self._redraw_combined()

    def _on_combined_button_press(self, event):
        """Second click: move selected point to clicked position (in data coords of that axis)."""
        if self._edit_selected_role is None or self._edit_selected_index is None:
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        ax = event.inaxes
        if ax not in (self._ax_xy, self._ax_xz, self._ax_yz):
            return
        idx = self._edit_selected_index
        import copy as copy_mod
        if self._edit_selected_role == "cells" and self.cells_data is not None:
            xl = self.cells_data.get("x", [])
            yl = self.cells_data.get("y", [])
            zl = self.cells_data.get("z", [])
            while len(xl) <= idx:
                xl.append(0.0)
            while len(yl) <= idx:
                yl.append(0.0)
            while len(zl) <= idx:
                zl.append(0.0)
            if ax == self._ax_xy:
                xl[idx], yl[idx] = float(event.xdata), float(event.ydata)
            elif ax == self._ax_xz:
                xl[idx], zl[idx] = float(event.xdata), float(event.ydata)
            else:
                yl[idx], zl[idx] = float(event.xdata), float(event.ydata)
            if self.cells_edited is not None:
                self.cells_edited.emit(copy_mod.deepcopy(self.cells_data))
        elif self._edit_selected_role == "probe" and self.probe_data is not None:
            xl = self.probe_data.get("x", [])
            yl = self.probe_data.get("y", [])
            zl = self.probe_data.get("z", [])
            while len(xl) <= idx:
                xl.append(0.0)
            while len(yl) <= idx:
                yl.append(0.0)
            while len(zl) <= idx:
                zl.append(0.0)
            if ax == self._ax_xy:
                xl[idx], yl[idx] = float(event.xdata), float(event.ydata)
            elif ax == self._ax_xz:
                xl[idx], zl[idx] = float(event.xdata), float(event.ydata)
            else:
                yl[idx], zl[idx] = float(event.xdata), float(event.ydata)
            if self.probe_edited is not None:
                self.probe_edited.emit(copy_mod.deepcopy(self.probe_data))
        self._edit_selected_role = None
        self._edit_selected_index = None
        self._redraw_combined()

    def _plot_combined(self, canvas: FigureCanvas,
                      cells_data: Optional[Dict[str, Any]],
                      probe_data: Optional[Dict[str, Any]],
                      noise_cells_data: Optional[Dict[str, Any]] = None):
        """Plot combined cells, probe, and noise in 3-panel view (XY, XZ, YZ). Overlap violations in red. Click-to-edit."""
        fig = canvas.figure
        fig.clear()
        
        show_cells = hasattr(self, "show_cells_cb") and self.show_cells_cb.isChecked()
        show_probe = hasattr(self, "show_probe_cb") and self.show_probe_cb.isChecked()
        show_noise = (
            hasattr(self, "show_noise_cb")
            and self.show_noise_cb.isChecked()
            and self.show_noise_cb.isEnabled()
        )
        show_ids = hasattr(self, "show_ids_cb") and self.show_ids_cb.isChecked()
        
        ax_xy = fig.add_subplot(131)
        ax_xz = fig.add_subplot(132)
        ax_yz = fig.add_subplot(133)
        
        # 描画順: 電極 → 細胞 → ノイズ（先に描いたものが下/背面になる）
        if show_probe and probe_data:
            ids = probe_data.get("id", [])
            xs = list(probe_data.get("x", []))
            ys = list(probe_data.get("y", []))
            zs = list(probe_data.get("z", []))
            n = max(len(xs), len(ys), len(zs))
            while len(xs) < n:
                xs.append(0.0)
            while len(ys) < n:
                ys.append(0.0)
            while len(zs) < n:
                zs.append(0.0)
            w_um = probe_data.get("electrode_width_um")
            h_um = probe_data.get("electrode_height_um")
            shape = probe_data.get("electrode_shape", "rectangle")
            use_patches = (w_um is not None and h_um is not None and w_um > 0 and h_um > 0
                          and Rectangle is not None and Circle is not None)
            if n > 0:
                if use_patches:
                    if shape == "circle":
                        r = float(w_um) / 2.0
                        for i in range(n):
                            ax_xy.add_patch(Circle((xs[i], ys[i]), r, facecolor='red', edgecolor='darkred', alpha=0.7))
                            ax_xz.add_patch(Circle((xs[i], zs[i]), r, facecolor='red', edgecolor='darkred', alpha=0.7))
                            ax_yz.add_patch(Circle((ys[i], zs[i]), r, facecolor='red', edgecolor='darkred', alpha=0.7))
                    else:
                        w2, h2 = float(w_um) / 2.0, float(h_um) / 2.0
                        for i in range(n):
                            ax_xy.add_patch(Rectangle((xs[i] - w2, ys[i] - h2), w_um, h_um, facecolor='red', edgecolor='darkred', alpha=0.7))
                            ax_xz.add_patch(Rectangle((xs[i] - w2, zs[i] - h2), w_um, h_um, facecolor='red', edgecolor='darkred', alpha=0.7))
                            ax_yz.add_patch(Rectangle((ys[i] - w2, zs[i] - h2), w_um, h_um, facecolor='red', edgecolor='darkred', alpha=0.7))
                else:
                    ax_xy.scatter(xs, ys, c='red', marker='s', s=50, alpha=0.7)
                    ax_xz.scatter(xs, zs, c='red', marker='s', s=50, alpha=0.7)
                    ax_yz.scatter(ys, zs, c='red', marker='s', s=50, alpha=0.7)
                # Pickable scatter for click-to-edit (invisible if using patches)
                s_xy = ax_xy.scatter(xs, ys, c='red', s=1 if use_patches else 50, alpha=0.01 if use_patches else 0.7, picker=5)
                s_xz = ax_xz.scatter(xs, zs, c='red', s=1 if use_patches else 50, alpha=0.01 if use_patches else 0.7, picker=5)
                s_yz = ax_yz.scatter(ys, zs, c='red', s=1 if use_patches else 50, alpha=0.01 if use_patches else 0.7, picker=5)
                s_xy._plot_role = s_xz._plot_role = s_yz._plot_role = "probe"
                # Selection highlight for probe
                sel_i = self._edit_selected_index if self._edit_selected_role == "probe" else None
                if sel_i is not None and sel_i < n:
                    ax_xy.scatter([xs[sel_i]], [ys[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                    ax_xz.scatter([xs[sel_i]], [zs[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                    ax_yz.scatter([ys[sel_i]], [zs[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                if show_ids:
                    for i in range(n):
                        lbl = str(ids[i]) if i < len(ids) else str(i)
                        ax_xy.annotate(lbl, (xs[i], ys[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
                        ax_xz.annotate(lbl, (xs[i], zs[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
                        ax_yz.annotate(lbl, (ys[i], zs[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
        
        if show_cells and cells_data:
            ids = cells_data.get("id", [])
            xs = list(cells_data.get("x", []))
            ys = list(cells_data.get("y", []))
            zs = list(cells_data.get("z", []))
            n = max(len(xs), len(ys), len(zs))
            while len(xs) < n:
                xs.append(0.0)
            while len(ys) < n:
                ys.append(0.0)
            while len(zs) < n:
                zs.append(0.0)
            violating = _compute_overlap_violations(xs, ys, zs, self._cell_body_radius_um)
            colors = ['#d62728' if violating[i] else '#1f77b4' for i in range(n)]
            if n > 0:
                s_xy = ax_xy.scatter(xs, ys, c=colors, marker='o', s=50, alpha=0.7, picker=5)
                s_xz = ax_xz.scatter(xs, zs, c=colors, marker='o', s=50, alpha=0.7, picker=5)
                s_yz = ax_yz.scatter(ys, zs, c=colors, marker='o', s=50, alpha=0.7, picker=5)
                s_xy._plot_role = s_xz._plot_role = s_yz._plot_role = "cells"
                # Selection highlight
                sel_i = self._edit_selected_index if self._edit_selected_role == "cells" else None
                if sel_i is not None and sel_i < n:
                    ax_xy.scatter([xs[sel_i]], [ys[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                    ax_xz.scatter([xs[sel_i]], [zs[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                    ax_yz.scatter([ys[sel_i]], [zs[sel_i]], facecolors='none', edgecolors='gold', linewidths=3, s=120, zorder=5)
                if show_ids:
                    for i in range(n):
                        lbl = str(ids[i]) if i < len(ids) else str(i)
                        ax_xy.annotate(lbl, (xs[i], ys[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
                        ax_xz.annotate(lbl, (xs[i], zs[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
                        ax_yz.annotate(lbl, (ys[i], zs[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
        
        if show_noise and noise_cells_data:
            xs = list(noise_cells_data.get("x", []))
            ys = list(noise_cells_data.get("y", []))
            zs = list(noise_cells_data.get("z", []))
            if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
                ax_xy.scatter(xs, ys, c='gray', marker='.', s=10, alpha=0.5)
                ax_xz.scatter(xs, zs, c='gray', marker='.', s=10, alpha=0.5)
                ax_yz.scatter(ys, zs, c='gray', marker='.', s=10, alpha=0.5)
        
        # 統合プロット用: 表示対象の全データから軸範囲を計算（最小スパンでつぶれ防止）
        all_x_xy, all_y_xy = [], []
        all_x_xz, all_z_xz = [], []
        all_y_yz, all_z_yz = [], []
        if show_cells and cells_data:
            all_x_xy.extend(cells_data.get("x", []))
            all_y_xy.extend(cells_data.get("y", []))
            all_x_xz.extend(cells_data.get("x", []))
            all_z_xz.extend(cells_data.get("z", []))
            all_y_yz.extend(cells_data.get("y", []))
            all_z_yz.extend(cells_data.get("z", []))
        if show_probe and probe_data:
            all_x_xy.extend(probe_data.get("x", []))
            all_y_xy.extend(probe_data.get("y", []))
            all_x_xz.extend(probe_data.get("x", []))
            all_z_xz.extend(probe_data.get("z", []))
            all_y_yz.extend(probe_data.get("y", []))
            all_z_yz.extend(probe_data.get("z", []))
        if show_noise and noise_cells_data:
            all_x_xy.extend(noise_cells_data.get("x", []))
            all_y_xy.extend(noise_cells_data.get("y", []))
            all_x_xz.extend(noise_cells_data.get("x", []))
            all_z_xz.extend(noise_cells_data.get("z", []))
            all_y_yz.extend(noise_cells_data.get("y", []))
            all_z_yz.extend(noise_cells_data.get("z", []))
        ax_xy.set_xlabel('X (μm)')
        ax_xy.set_ylabel('Y (μm)')
        ax_xy.set_title('XY')
        ax_xy.set_aspect('equal', adjustable='box')
        _set_axis_square(ax_xy)
        ax_xy.grid(True, alpha=0.3)
        _set_axis_limits_fixed(ax_xy, all_x_xy, all_y_xy)
        ax_xz.set_xlabel('X (μm)')
        ax_xz.set_ylabel('Z (μm)')
        ax_xz.set_title('XZ')
        ax_xz.set_aspect('equal', adjustable='box')
        _set_axis_square(ax_xz)
        ax_xz.grid(True, alpha=0.3)
        _set_axis_limits_fixed(ax_xz, all_x_xz, all_z_xz)
        ax_yz.set_xlabel('Y (μm)')
        ax_yz.set_ylabel('Z (μm)')
        ax_yz.set_title('YZ')
        ax_yz.set_aspect('equal', adjustable='box')
        _set_axis_square(ax_yz)
        ax_yz.grid(True, alpha=0.3)
        _set_axis_limits_fixed(ax_yz, all_y_yz, all_z_yz)
        
        self._ax_xy, self._ax_xz, self._ax_yz = ax_xy, ax_xz, ax_yz
        fig.tight_layout()
        canvas.draw()
        
        if hasattr(self, "_combined_pick_cid") and self._combined_pick_cid is not None:
            try:
                canvas.mpl_disconnect(self._combined_pick_cid)
            except Exception:
                pass
        if hasattr(self, "_combined_button_cid") and self._combined_button_cid is not None:
            try:
                canvas.mpl_disconnect(self._combined_button_cid)
            except Exception:
                pass
        self._combined_pick_cid = canvas.mpl_connect("pick_event", self._on_combined_pick)
        self._combined_button_cid = canvas.mpl_connect("button_press_event", self._on_combined_button_press)
    
    def _clear_plot(self, canvas: FigureCanvas):
        """Clear a plot.
        
        Args:
            canvas: Matplotlib canvas
        """
        fig = canvas.figure
        fig.clear()
        canvas.draw()
