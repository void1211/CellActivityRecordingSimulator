"""Plot widget for displaying cell and probe configurations."""

from typing import Optional, Dict, Any, List
import numpy as np

try:
    from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTabWidget
    from PyQt5.QtCore import Qt
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    PYQT_AVAILABLE = True
    PYQT_VERSION = 5
except ImportError:
    try:
        from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTabWidget
        from PyQt6.QtCore import Qt
        from matplotlib.backends.backend_qt6agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        PYQT_AVAILABLE = True
        PYQT_VERSION = 6
    except ImportError:
        PYQT_AVAILABLE = False
        PYQT_VERSION = None

if PYQT_AVAILABLE:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D


class PlotWidget(QWidget):
    """Widget for displaying plots with tabs."""
    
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
        
        # Tab widget
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        # Create tabs
        self.cells_tab = QWidget()
        self.probe_tab = QWidget()
        self.combined_tab = QWidget()
        
        self.tab_widget.addTab(self.cells_tab, "細胞配置")
        self.tab_widget.addTab(self.probe_tab, "電極配置")
        self.tab_widget.addTab(self.combined_tab, "統合プロット")
        
        # Signal plot tab
        try:
            from .signal_plot_widget_qt import SignalPlotWidget
            self.signal_tab = SignalPlotWidget()
            self.tab_widget.addTab(self.signal_tab, "信号プロット")
        except ImportError:
            self.signal_tab = None
        
        # Create canvas for each tab
        self.cells_canvas = FigureCanvas(Figure(figsize=(6, 6)))
        self.probe_canvas = FigureCanvas(Figure(figsize=(6, 6)))
        self.combined_canvas = FigureCanvas(Figure(figsize=(6, 6)))
        
        # Layout for each tab
        cells_layout = QVBoxLayout(self.cells_tab)
        cells_layout.setContentsMargins(0, 0, 0, 0)
        cells_layout.addWidget(self.cells_canvas)
        
        probe_layout = QVBoxLayout(self.probe_tab)
        probe_layout.setContentsMargins(0, 0, 0, 0)
        probe_layout.addWidget(self.probe_canvas)
        
        combined_layout = QVBoxLayout(self.combined_tab)
        combined_layout.setContentsMargins(0, 0, 0, 0)
        combined_layout.addWidget(self.combined_canvas)
        
        # Store current data
        self.cells_data: Optional[Dict[str, Any]] = None
        self.probe_data: Optional[Dict[str, Any]] = None
    
    def update_cells_plot(self, cells_data: Optional[Dict[str, Any]] = None):
        """Update the cells plot.
        
        Args:
            cells_data: Cells data dictionary with 'id', 'x', 'y', 'z' lists
        """
        if cells_data is not None:
            self.cells_data = cells_data
        
        if self.cells_data is None:
            self._clear_plot(self.cells_canvas)
            return
        
        self._plot_cells(self.cells_canvas, self.cells_data)
    
    def update_probe_plot(self, probe_data: Optional[Dict[str, Any]] = None):
        """Update the probe plot.
        
        Args:
            probe_data: Probe data dictionary with 'id', 'x', 'y', 'z' lists
        """
        if probe_data is not None:
            self.probe_data = probe_data
        
        if self.probe_data is None:
            self._clear_plot(self.probe_canvas)
            return
        
        self._plot_probe(self.probe_canvas, self.probe_data)
    
    def update_combined_plot(self, 
                            cells_data: Optional[Dict[str, Any]] = None,
                            probe_data: Optional[Dict[str, Any]] = None):
        """Update the combined plot.
        
        Args:
            cells_data: Cells data dictionary with 'id', 'x', 'y', 'z' lists
            probe_data: Probe data dictionary with 'id', 'x', 'y', 'z' lists
        """
        if cells_data is not None:
            self.cells_data = cells_data
        if probe_data is not None:
            self.probe_data = probe_data
        
        if self.cells_data is None and self.probe_data is None:
            self._clear_plot(self.combined_canvas)
            return
        
        self._plot_combined(self.combined_canvas, self.cells_data, self.probe_data)
    
    def update_all_plots(self,
                        cells_data: Optional[Dict[str, Any]] = None,
                        probe_data: Optional[Dict[str, Any]] = None):
        """Update all plots.
        
        Args:
            cells_data: Cells data dictionary with 'id', 'x', 'y', 'z' lists
            probe_data: Probe data dictionary with 'id', 'x', 'y', 'z' lists
        """
        self.update_cells_plot(cells_data)
        self.update_probe_plot(probe_data)
        self.update_combined_plot(cells_data, probe_data)
    
    def _plot_cells(self, canvas: FigureCanvas, cells_data: Dict[str, Any]):
        """Plot cells configuration.
        
        Args:
            canvas: Matplotlib canvas
            cells_data: Cells data dictionary
        """
        fig = canvas.figure
        fig.clear()
        
        ax = fig.add_subplot(111, projection='3d')
        
        ids = cells_data.get("id", [])
        xs = cells_data.get("x", [])
        ys = cells_data.get("y", [])
        zs = cells_data.get("z", [])
        
        if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
            ax.scatter(xs, ys, zs, c='blue', marker='o', s=50, label='Cells')
            
            # Add ID labels
            for i, cell_id in enumerate(ids):
                if i < len(xs) and i < len(ys) and i < len(zs):
                    ax.text(xs[i], ys[i], zs[i], f'  {cell_id}', fontsize=8)
        
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        ax.set_title('Cell Placement')
        ax.legend()
        
        fig.tight_layout()
        canvas.draw()
    
    def _plot_probe(self, canvas: FigureCanvas, probe_data: Dict[str, Any]):
        """Plot probe configuration.
        
        Args:
            canvas: Matplotlib canvas
            probe_data: Probe data dictionary
        """
        fig = canvas.figure
        fig.clear()
        
        ax = fig.add_subplot(111, projection='3d')
        
        ids = probe_data.get("id", [])
        xs = probe_data.get("x", [])
        ys = probe_data.get("y", [])
        zs = probe_data.get("z", [])
        
        if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
            ax.scatter(xs, ys, zs, c='red', marker='s', s=50, label='Electrodes')
            
            # Add ID labels
            for i, contact_id in enumerate(ids):
                if i < len(xs) and i < len(ys) and i < len(zs):
                    ax.text(xs[i], ys[i], zs[i], f'  {contact_id}', fontsize=8)
        
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        ax.set_title('Probe Placement')
        ax.legend()
        
        fig.tight_layout()
        canvas.draw()
    
    def _plot_combined(self, canvas: FigureCanvas,
                      cells_data: Optional[Dict[str, Any]],
                      probe_data: Optional[Dict[str, Any]]):
        """Plot combined cells and probe configuration.
        
        Args:
            canvas: Matplotlib canvas
            cells_data: Cells data dictionary (optional)
            probe_data: Probe data dictionary (optional)
        """
        fig = canvas.figure
        fig.clear()
        
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot cells if available
        if cells_data:
            ids = cells_data.get("id", [])
            xs = cells_data.get("x", [])
            ys = cells_data.get("y", [])
            zs = cells_data.get("z", [])
            
            if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
                ax.scatter(xs, ys, zs, c='blue', marker='o', s=50, label='Cells', alpha=0.7)
                
                # Add ID labels for cells
                for i, cell_id in enumerate(ids):
                    if i < len(xs) and i < len(ys) and i < len(zs):
                        ax.text(xs[i], ys[i], zs[i], f'  C{cell_id}', fontsize=7, color='blue')
        
        # Plot probe if available
        if probe_data:
            ids = probe_data.get("id", [])
            xs = probe_data.get("x", [])
            ys = probe_data.get("y", [])
            zs = probe_data.get("z", [])
            
            if len(xs) > 0 and len(ys) > 0 and len(zs) > 0:
                ax.scatter(xs, ys, zs, c='red', marker='s', s=50, label='Electrodes', alpha=0.7)
                
                # Add ID labels for probe
                for i, contact_id in enumerate(ids):
                    if i < len(xs) and i < len(ys) and i < len(zs):
                        ax.text(xs[i], ys[i], zs[i], f'  E{contact_id}', fontsize=7, color='red')
        
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        ax.set_title('Cell and Probe Placement')
        ax.legend()
        
        fig.tight_layout()
        canvas.draw()
    
    def _clear_plot(self, canvas: FigureCanvas):
        """Clear a plot.
        
        Args:
            canvas: Matplotlib canvas
        """
        fig = canvas.figure
        fig.clear()
        canvas.draw()
