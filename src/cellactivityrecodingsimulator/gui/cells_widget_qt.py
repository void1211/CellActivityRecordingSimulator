"""Cells configuration widget for GUI application using PyQt5."""

from typing import Optional, Dict, Any, List
import json
from pathlib import Path

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QTableWidget, QTableWidgetItem,
        QHeaderView, QMessageBox, QSpinBox, QDoubleSpinBox, QDialog,
        QFormLayout, QDialogButtonBox
    )
    from PyQt5.QtCore import Qt, QSettings
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False


class CellsWidget(QWidget):
    """Widget for editing cells configuration."""
    
    def __init__(self, parent: Optional[QWidget] = None, cells_data: Optional[Dict[str, Any]] = None):
        """Initialize cells widget.
        
        Args:
            parent: Parent widget
            cells_data: Initial cells data dictionary (optional)
        """
        super().__init__(parent)
        
        self.cells_data = cells_data or {"id": [], "x": [], "y": [], "z": []}
        
        # Create main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Title
        title = QLabel("細胞配置設定")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        main_layout.addWidget(title)
        
        # Buttons layout
        button_layout = QHBoxLayout()
        
        add_btn = QPushButton("行を追加")
        add_btn.clicked.connect(self._add_row)
        button_layout.addWidget(add_btn)
        
        remove_btn = QPushButton("選択行を削除")
        remove_btn.clicked.connect(self._remove_row)
        button_layout.addWidget(remove_btn)
        
        button_layout.addStretch()
        
        # Generation buttons
        random_btn = QPushButton("ランダム生成")
        random_btn.clicked.connect(self._generate_random_dialog)
        button_layout.addWidget(random_btn)
        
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
        if cells_data:
            self.load_data(cells_data)
    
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
        """Load cells data into the table.
        
        Args:
            data: Cells data dictionary with 'id', 'x', 'y', 'z' lists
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
        
        self.cells_data = data
    
    def get_data(self) -> Dict[str, Any]:
        """Get cells data from the table.
        
        Returns:
            Cells data dictionary with 'id', 'x', 'y', 'z' lists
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
        
        return {
            "id": ids,
            "x": xs,
            "y": ys,
            "z": zs
        }
    
    def generate_random(self, num_cells: int, x_min: float, x_max: float,
                       y_min: float, y_max: float, z_min: float, z_max: float,
                       cell_body_radius_um: float = 7.5):
        """Generate random cell positions with no soma overlap.
        
        Args:
            num_cells: Number of cells to generate
            x_min, x_max: X coordinate range
            y_min, y_max: Y coordinate range
            z_min, z_max: Z coordinate range
            cell_body_radius_um: Soma radius (μm). Minimum center-to-center distance = 2 * this.
        """
        import random
        
        min_distance = 2.0 * cell_body_radius_um
        xs, ys, zs = [], [], []
        max_attempts_per_cell = 5000
        volume = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)
        min_volume_per_cell = (4.0 / 3.0) * 3.14159 * (cell_body_radius_um ** 3)
        if volume / num_cells < min_volume_per_cell * 2:
            QMessageBox.warning(
                self, "注意",
                "範囲に対して細胞数が多すぎる可能性があります。"
                "細胞体の重なりを避けられない場合は数を減らすか範囲を広げてください。"
            )
        
        for _ in range(num_cells):
            for attempt in range(max_attempts_per_cell):
                x = random.uniform(x_min, x_max)
                y = random.uniform(y_min, y_max)
                z = random.uniform(z_min, z_max)
                overlap = False
                for i in range(len(xs)):
                    d = ((x - xs[i]) ** 2 + (y - ys[i]) ** 2 + (z - zs[i]) ** 2) ** 0.5
                    if d < min_distance:
                        overlap = True
                        break
                if not overlap:
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)
                    break
            else:
                # この細胞の配置に失敗（試行回数超過）
                QMessageBox.warning(
                    self, "警告",
                    f"細胞 {len(xs)+1} 個目で配置に失敗しました。範囲を広げるか細胞数を減らしてください。"
                )
                break
        
        if not xs:
            return
        ids = list(range(1, len(xs) + 1))
        data = {"id": ids, "x": xs, "y": ys, "z": zs}
        self.load_data(data)
    
    def generate_grid(self, nx: int, ny: int, nz: int,
                     x_start: float, x_spacing: float,
                     y_start: float, y_spacing: float,
                     z_start: float, z_spacing: float):
        """Generate grid cell positions.
        
        Args:
            nx, ny, nz: Number of cells in each direction
            x_start, x_spacing: X grid parameters
            y_start, y_spacing: Y grid parameters
            z_start, z_spacing: Z grid parameters
        """
        ids = []
        xs = []
        ys = []
        zs = []
        
        cell_id = 1
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    ids.append(cell_id)
                    xs.append(x_start + ix * x_spacing)
                    ys.append(y_start + iy * y_spacing)
                    zs.append(z_start + iz * z_spacing)
                    cell_id += 1
        
        data = {"id": ids, "x": xs, "y": ys, "z": zs}
        self.load_data(data)
    
    def _generate_random_dialog(self):
        """Open dialog for random generation."""
        dialog = RandomCellsDialog(self)
        if dialog.exec_():
            params = dialog.get_params()
            if params:
                self.generate_random(**params)
    
    def _generate_grid_dialog(self):
        """Open dialog for grid generation."""
        dialog = GridCellsDialog(self)
        if dialog.exec_():
            params = dialog.get_params()
            if params:
                self.generate_grid(**params)


def _cells_settings() -> "QSettings":
    """Return QSettings for cells/probe generation params persistence."""
    return QSettings("CellActivityRecordingSimulator", "CARS")


class RandomCellsDialog(QDialog):
    """Dialog for random cell generation parameters (params persisted via QSettings)."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ランダム生成パラメータ")
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        form = QFormLayout()
        
        self.num_cells = QSpinBox()
        self.num_cells.setMinimum(1)
        self.num_cells.setMaximum(10000)
        self.num_cells.setValue(100)
        form.addRow("細胞数:", self.num_cells)
        
        self.x_min = QDoubleSpinBox()
        self.x_min.setMinimum(-10000)
        self.x_min.setMaximum(10000)
        self.x_min.setValue(-500)
        form.addRow("X最小値 (μm):", self.x_min)
        
        self.x_max = QDoubleSpinBox()
        self.x_max.setMinimum(-10000)
        self.x_max.setMaximum(10000)
        self.x_max.setValue(500)
        form.addRow("X最大値 (μm):", self.x_max)
        
        self.y_min = QDoubleSpinBox()
        self.y_min.setMinimum(-10000)
        self.y_min.setMaximum(10000)
        self.y_min.setValue(-500)
        form.addRow("Y最小値 (μm):", self.y_min)
        
        self.y_max = QDoubleSpinBox()
        self.y_max.setMinimum(-10000)
        self.y_max.setMaximum(10000)
        self.y_max.setValue(500)
        form.addRow("Y最大値 (μm):", self.y_max)
        
        self.z_min = QDoubleSpinBox()
        self.z_min.setMinimum(-10000)
        self.z_min.setMaximum(10000)
        self.z_min.setValue(-500)
        form.addRow("Z最小値 (μm):", self.z_min)
        
        self.z_max = QDoubleSpinBox()
        self.z_max.setMinimum(-10000)
        self.z_max.setMaximum(10000)
        self.z_max.setValue(500)
        form.addRow("Z最大値 (μm):", self.z_max)
        
        self.cell_body_radius_um = QDoubleSpinBox()
        self.cell_body_radius_um.setMinimum(0.1)
        self.cell_body_radius_um.setMaximum(200)
        self.cell_body_radius_um.setSingleStep(0.5)
        self.cell_body_radius_um.setValue(7.5)
        form.addRow("細胞体の半径 (μm):", self.cell_body_radius_um)
        form.addRow("", QLabel("細胞体の重なりを避け、中心間距離 ≥ 2×半径 で配置します。"))
        
        layout.addLayout(form)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self._restore_params()
    
    def _restore_params(self):
        """Restore params from QSettings."""
        s = _cells_settings()
        g = "cells/random_params"
        if s.contains(f"{g}/num_cells"):
            self.num_cells.setValue(int(s.value(f"{g}/num_cells", 100)))
        if s.contains(f"{g}/x_min"):
            self.x_min.setValue(float(s.value(f"{g}/x_min", -500)))
        if s.contains(f"{g}/x_max"):
            self.x_max.setValue(float(s.value(f"{g}/x_max", 500)))
        if s.contains(f"{g}/y_min"):
            self.y_min.setValue(float(s.value(f"{g}/y_min", -500)))
        if s.contains(f"{g}/y_max"):
            self.y_max.setValue(float(s.value(f"{g}/y_max", 500)))
        if s.contains(f"{g}/z_min"):
            self.z_min.setValue(float(s.value(f"{g}/z_min", -500)))
        if s.contains(f"{g}/z_max"):
            self.z_max.setValue(float(s.value(f"{g}/z_max", 500)))
        if s.contains(f"{g}/cell_body_radius_um"):
            self.cell_body_radius_um.setValue(float(s.value(f"{g}/cell_body_radius_um", 7.5)))
    
    def _save_params(self):
        """Save params to QSettings."""
        s = _cells_settings()
        g = "cells/random_params"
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
            "num_cells": self.num_cells.value(),
            "x_min": self.x_min.value(),
            "x_max": self.x_max.value(),
            "y_min": self.y_min.value(),
            "y_max": self.y_max.value(),
            "z_min": self.z_min.value(),
            "z_max": self.z_max.value(),
            "cell_body_radius_um": self.cell_body_radius_um.value(),
        }


class GridCellsDialog(QDialog):
    """Dialog for grid cell generation parameters (params persisted via QSettings)."""
    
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
        s = _cells_settings()
        g = "cells/grid_params"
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
        s = _cells_settings()
        g = "cells/grid_params"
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
