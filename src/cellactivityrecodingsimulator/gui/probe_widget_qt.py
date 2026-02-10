"""Probe configuration widget for GUI application using PyQt5."""

from typing import Optional, Dict, Any
import json
from pathlib import Path

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel,
        QPushButton, QTableWidget, QTableWidgetItem,
        QHeaderView, QMessageBox, QDialog, QFormLayout, QDialogButtonBox,
        QSpinBox, QDoubleSpinBox, QComboBox, QGroupBox
    )
    from PyQt5.QtCore import Qt, QSettings
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False


def _probe_settings() -> "QSettings":
    """Return QSettings for probe generation params persistence."""
    return QSettings("CellActivityRecordingSimulator", "CARS")


class ProbeWidget(QWidget):
    """Widget for editing probe configuration."""
    
    def __init__(self, parent: Optional[QWidget] = None, probe_data: Optional[Dict[str, Any]] = None):
        """Initialize probe widget.
        
        Args:
            parent: Parent widget
            probe_data: Initial probe data dictionary (optional)
        """
        super().__init__(parent)
        
        self.probe_data = probe_data or {"id": [], "x": [], "y": [], "z": []}
        
        # Create main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Title
        title = QLabel("電極配置設定")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        main_layout.addWidget(title)
        
        # Electrode shape/size group
        electrode_group = QGroupBox("電極の表示")
        electrode_layout = QFormLayout(electrode_group)
        self.electrode_shape = QComboBox()
        self.electrode_shape.addItems(["矩形", "円"])
        electrode_layout.addRow("形:", self.electrode_shape)
        self.electrode_width_um = QDoubleSpinBox()
        self.electrode_width_um.setMinimum(0.1)
        self.electrode_width_um.setMaximum(1000)
        self.electrode_width_um.setSingleStep(1)
        self.electrode_width_um.setSuffix(" μm")
        self.electrode_width_um.setValue(10)
        electrode_layout.addRow("横の長さ:", self.electrode_width_um)
        self.electrode_height_um = QDoubleSpinBox()
        self.electrode_height_um.setMinimum(0.1)
        self.electrode_height_um.setMaximum(1000)
        self.electrode_height_um.setSingleStep(1)
        self.electrode_height_um.setSuffix(" μm")
        self.electrode_height_um.setValue(10)
        electrode_layout.addRow("縦の長さ:", self.electrode_height_um)
        main_layout.addWidget(electrode_group)
        self._restore_electrode_settings()
        
        # Buttons layout
        button_layout = QHBoxLayout()
        
        add_btn = QPushButton("行を追加")
        add_btn.clicked.connect(self._add_row)
        button_layout.addWidget(add_btn)
        
        remove_btn = QPushButton("選択行を削除")
        remove_btn.clicked.connect(self._remove_row)
        button_layout.addWidget(remove_btn)
        
        button_layout.addStretch()
        
        # Generation button
        grid_btn = QPushButton("グリッド配置")
        grid_btn.clicked.connect(self._generate_grid_dialog)
        button_layout.addWidget(grid_btn)
        
        main_layout.addLayout(button_layout)
        
        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["ID", "X (μm)", "Y (μm)", "Z (μm)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        main_layout.addWidget(self.table)
        
        # Load initial data
        if probe_data:
            self.load_data(probe_data)
    
    def _restore_electrode_settings(self):
        """Restore electrode shape/size from QSettings (when probe_data lacks them)."""
        s = _probe_settings()
        g = "probe/electrode"
        if s.contains(f"{g}/shape"):
            idx = 1 if s.value(f"{g}/shape", "rectangle") == "circle" else 0
            self.electrode_shape.setCurrentIndex(idx)
        if s.contains(f"{g}/width_um"):
            self.electrode_width_um.setValue(float(s.value(f"{g}/width_um", 10)))
        if s.contains(f"{g}/height_um"):
            self.electrode_height_um.setValue(float(s.value(f"{g}/height_um", 10)))
    
    def _save_electrode_settings(self):
        """Save electrode shape/size to QSettings."""
        s = _probe_settings()
        g = "probe/electrode"
        s.setValue(f"{g}/shape", "circle" if self.electrode_shape.currentIndex() == 1 else "rectangle")
        s.setValue(f"{g}/width_um", self.electrode_width_um.value())
        s.setValue(f"{g}/height_um", self.electrode_height_um.value())
        s.sync()
    
    def _add_row(self):
        """Add a new row to the table."""
        row = self.table.rowCount()
        self.table.insertRow(row)
        
        # Set default values
        self.table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
        self.table.setItem(row, 1, QTableWidgetItem("0"))
        self.table.setItem(row, 2, QTableWidgetItem("0"))
        self.table.setItem(row, 3, QTableWidgetItem("0"))
    
    def _remove_row(self):
        """Remove selected rows from the table."""
        selected_rows = set()
        for item in self.table.selectedItems():
            selected_rows.add(item.row())
        
        if not selected_rows:
            QMessageBox.warning(self, "警告", "削除する行を選択してください")
            return
        
        # Remove rows in reverse order
        for row in sorted(selected_rows, reverse=True):
            self.table.removeRow(row)
    
    def load_data(self, data: Dict[str, Any]):
        """Load probe data into the table and electrode display settings.
        
        Args:
            data: Probe data dictionary with 'id', 'x', 'y', 'z' and optional electrode_shape, electrode_width_um, electrode_height_um
        """
        ids = data.get("id", [])
        xs = data.get("x", [])
        ys = data.get("y", [])
        zs = data.get("z", [])
        
        num_rows = max(len(ids), len(xs), len(ys), len(zs))
        
        self.table.setRowCount(num_rows)
        
        for i in range(num_rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(ids[i] if i < len(ids) else i + 1)))
            self.table.setItem(i, 1, QTableWidgetItem(str(xs[i] if i < len(xs) else 0)))
            self.table.setItem(i, 2, QTableWidgetItem(str(ys[i] if i < len(ys) else 0)))
            self.table.setItem(i, 3, QTableWidgetItem(str(zs[i] if i < len(zs) else 0)))
        
        if "electrode_shape" in data or "electrode_width_um" in data:
            shape = data.get("electrode_shape", "rectangle")
            if shape == "circle":
                self.electrode_shape.setCurrentIndex(1)
            else:
                self.electrode_shape.setCurrentIndex(0)
            self.electrode_width_um.setValue(float(data.get("electrode_width_um", 10)))
            self.electrode_height_um.setValue(float(data.get("electrode_height_um", 10)))
        else:
            self._restore_electrode_settings()
        
        self.probe_data = data
    
    def get_data(self) -> Dict[str, Any]:
        """Get probe data from the table and electrode display settings.
        
        Returns:
            Probe data dictionary with 'id', 'x', 'y', 'z' and electrode_shape, electrode_width_um, electrode_height_um
        """
        ids = []
        xs = []
        ys = []
        zs = []
        
        for row in range(self.table.rowCount()):
            id_item = self.table.item(row, 0)
            x_item = self.table.item(row, 1)
            y_item = self.table.item(row, 2)
            z_item = self.table.item(row, 3)
            
            if id_item and x_item and y_item and z_item:
                try:
                    ids.append(int(id_item.text()))
                    xs.append(float(x_item.text()))
                    ys.append(float(y_item.text()))
                    zs.append(float(z_item.text()))
                except ValueError:
                    continue
        
        self._save_electrode_settings()
        shape = "circle" if self.electrode_shape.currentIndex() == 1 else "rectangle"
        return {
            "id": ids,
            "x": xs,
            "y": ys,
            "z": zs,
            "electrode_shape": shape,
            "electrode_width_um": self.electrode_width_um.value(),
            "electrode_height_um": self.electrode_height_um.value(),
        }
    
    def generate_grid(self, nx: int, ny: int, nz: int,
                     x_start: float, x_spacing: float,
                     y_start: float, y_spacing: float,
                     z_start: float, z_spacing: float):
        """Generate grid probe positions.
        
        Args:
            nx, ny, nz: Number of contacts in each direction
            x_start, x_spacing: X grid parameters
            y_start, y_spacing: Y grid parameters
            z_start, z_spacing: Z grid parameters
        """
        ids = []
        xs = []
        ys = []
        zs = []
        
        contact_id = 1
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    ids.append(contact_id)
                    xs.append(x_start + ix * x_spacing)
                    ys.append(y_start + iy * y_spacing)
                    zs.append(z_start + iz * z_spacing)
                    contact_id += 1
        
        data = {"id": ids, "x": xs, "y": ys, "z": zs}
        self.load_data(data)
    
    def _generate_grid_dialog(self):
        """Open dialog for grid generation."""
        dialog = GridProbeDialog(self)
        if dialog.exec_():
            params = dialog.get_params()
            if params:
                self.generate_grid(**params)


class GridProbeDialog(QDialog):
    """Dialog for grid probe generation parameters (params persisted via QSettings)."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("グリッド配置パラメータ")
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        form = QFormLayout()
        
        self.nx = QSpinBox()
        self.nx.setMinimum(1)
        self.nx.setMaximum(100)
        self.nx.setValue(10)
        form.addRow("X方向の数:", self.nx)
        
        self.ny = QSpinBox()
        self.ny.setMinimum(1)
        self.ny.setMaximum(100)
        self.ny.setValue(10)
        form.addRow("Y方向の数:", self.ny)
        
        self.nz = QSpinBox()
        self.nz.setMinimum(1)
        self.nz.setMaximum(100)
        self.nz.setValue(1)
        form.addRow("Z方向の数:", self.nz)
        
        self.x_start = QDoubleSpinBox()
        self.x_start.setMinimum(-10000)
        self.x_start.setMaximum(10000)
        self.x_start.setValue(-450)
        form.addRow("X開始位置 (μm):", self.x_start)
        
        self.x_spacing = QDoubleSpinBox()
        self.x_spacing.setMinimum(0.1)
        self.x_spacing.setMaximum(1000)
        self.x_spacing.setValue(100)
        form.addRow("X間隔 (μm):", self.x_spacing)
        
        self.y_start = QDoubleSpinBox()
        self.y_start.setMinimum(-10000)
        self.y_start.setMaximum(10000)
        self.y_start.setValue(-450)
        form.addRow("Y開始位置 (μm):", self.y_start)
        
        self.y_spacing = QDoubleSpinBox()
        self.y_spacing.setMinimum(0.1)
        self.y_spacing.setMaximum(1000)
        self.y_spacing.setValue(100)
        form.addRow("Y間隔 (μm):", self.y_spacing)
        
        self.z_start = QDoubleSpinBox()
        self.z_start.setMinimum(-10000)
        self.z_start.setMaximum(10000)
        self.z_start.setValue(0)
        form.addRow("Z開始位置 (μm):", self.z_start)
        
        self.z_spacing = QDoubleSpinBox()
        self.z_spacing.setMinimum(0.1)
        self.z_spacing.setMaximum(1000)
        self.z_spacing.setValue(100)
        form.addRow("Z間隔 (μm):", self.z_spacing)
        
        layout.addLayout(form)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self._restore_params()
    
    def _restore_params(self):
        """Restore params from QSettings."""
        s = _probe_settings()
        g = "probe/grid_params"
        for key, widget, default in [
            ("nx", self.nx, 10), ("ny", self.ny, 10), ("nz", self.nz, 1),
            ("x_start", self.x_start, -450), ("x_spacing", self.x_spacing, 100),
            ("y_start", self.y_start, -450), ("y_spacing", self.y_spacing, 100),
            ("z_start", self.z_start, 0), ("z_spacing", self.z_spacing, 100),
        ]:
            if s.contains(f"{g}/{key}"):
                val = s.value(f"{g}/{key}", default)
                if isinstance(widget, QSpinBox):
                    widget.setValue(int(val))
                else:
                    widget.setValue(float(val))
    
    def _save_params(self):
        """Save params to QSettings."""
        s = _probe_settings()
        g = "probe/grid_params"
        p = self.get_params()
        for k, v in p.items():
            s.setValue(f"{g}/{k}", v)
        s.sync()
    
    def accept(self):
        self._save_params()
        super().accept()
    
    def get_params(self):
        """Get generation parameters."""
        return {
            "nx": self.nx.value(),
            "ny": self.ny.value(),
            "nz": self.nz.value(),
            "x_start": self.x_start.value(),
            "x_spacing": self.x_spacing.value(),
            "y_start": self.y_start.value(),
            "y_spacing": self.y_spacing.value(),
            "z_start": self.z_start.value(),
            "z_spacing": self.z_spacing.value(),
        }
