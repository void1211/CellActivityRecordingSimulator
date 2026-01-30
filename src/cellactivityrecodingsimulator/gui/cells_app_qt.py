"""Cells configuration application window using PyQt5."""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, Callable
import json

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QFileDialog, QMessageBox, QStatusBar, QMenuBar, QMenu
    )
    from PyQt5.QtCore import Qt
    PYQT_AVAILABLE = True
    PYQT_VERSION = 5
except ImportError:
    try:
        from PyQt6.QtWidgets import (
            QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
            QPushButton, QFileDialog, QMessageBox, QStatusBar, QMenuBar, QMenu
        )
        from PyQt6.QtCore import Qt
        PYQT_AVAILABLE = True
        PYQT_VERSION = 6
    except ImportError:
        PYQT_AVAILABLE = False
        PYQT_VERSION = None

if PYQT_AVAILABLE:
    try:
        from .cells_widget_qt import CellsWidget
    except ImportError:
        # Fallback for direct execution
        import sys
        from pathlib import Path
        parent_dir = Path(__file__).parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        from cells_widget_qt import CellsWidget


class CellsApp(QMainWindow):
    """Application window for cells configuration using PyQt."""
    
    def __init__(self, initial_data: Optional[Dict[str, Any]] = None, 
                 save_path: Optional[Path] = None,
                 on_save_callback: Optional[Callable[[], None]] = None):
        """Initialize the application.
        
        Args:
            initial_data: Initial cells data dictionary to load (optional)
            save_path: Path to automatically save to (optional)
            on_save_callback: Callback function to call after successful save (optional)
        """
        super().__init__()
        self.setWindowTitle("細胞配置エディタ - Cell Activity Recording Simulator")
        self.setGeometry(100, 100, 900, 700)
        
        self.save_path = save_path
        self.on_save_callback = on_save_callback
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        
        # Cells widget
        try:
            self.cells_widget = CellsWidget(cells_data=initial_data)
            main_layout.addWidget(self.cells_widget)
        except Exception as e:
            import traceback
            error_msg = f"細胞配置ウィジェットの初期化に失敗しました: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            QMessageBox.critical(self, "エラー", error_msg)
            self.cells_widget = None
        
        # Button layout
        button_layout = QHBoxLayout()
        
        save_btn = QPushButton("条件ディレクトリに保存")
        save_btn.clicked.connect(self._save_to_condition_dir)
        button_layout.addWidget(save_btn)
        
        button_layout.addStretch()
        
        main_layout.addLayout(button_layout)
        
        # Status bar
        self.statusBar().showMessage("準備完了")
        
        # Menu bar
        self._create_menu()
    
    def _create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("ファイル")
        file_menu.addAction("条件ディレクトリに保存", self._save_to_condition_dir)
        file_menu.addSeparator()
        file_menu.addAction("終了", self.close)
        
        generate_menu = menubar.addMenu("生成")
        generate_menu.addAction("ランダム生成", self._generate_random)
        generate_menu.addAction("グリッド配置", self._generate_grid)
    
    def _save_to_condition_dir(self):
        """Save cells data to condition directory."""
        if self.cells_widget is None:
            QMessageBox.warning(self, "エラー", "細胞配置ウィジェットが初期化されていません")
            return
        
        # Check if save_path is set
        if not self.save_path:
            QMessageBox.warning(self, "エラー", "条件ディレクトリが指定されていません。\nメインウィンドウで実験ディレクトリと条件ディレクトリを設定してください。")
            return
        
        save_path = self.save_path
        
        # Check if file exists and show warning
        if save_path.exists():
            reply = QMessageBox.warning(
                self,
                "上書き確認",
                f"ファイルが既に存在します:\n{save_path}\n\n上書きしますか？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
        
        try:
            # Ensure directory exists
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            data = self.cells_widget.get_data()
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            self.statusBar().showMessage(f"条件ディレクトリに保存しました: {save_path.name}")
            QMessageBox.information(self, "成功", f"条件ディレクトリに保存しました:\n{save_path}")
            
            # Call callback to update main window
            if self.on_save_callback:
                try:
                    self.on_save_callback()
                except Exception as e:
                    print(f"コールバック実行エラー: {str(e)}")
        except Exception as e:
            self.statusBar().showMessage(f"エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"保存に失敗しました:\n{str(e)}")
    
    def _generate_random(self):
        """Generate random cell positions."""
        if self.cells_widget is None:
            QMessageBox.warning(self, "エラー", "細胞配置ウィジェットが初期化されていません")
            return
        
        from .cells_widget_qt import RandomCellsDialog
        dialog = RandomCellsDialog(self)
        if dialog.exec_():
            params = dialog.get_params()
            if params:
                self.cells_widget.generate_random(**params)
    
    def _generate_grid(self):
        """Generate grid cell positions."""
        if self.cells_widget is None:
            QMessageBox.warning(self, "エラー", "細胞配置ウィジェットが初期化されていません")
            return
        
        from .cells_widget_qt import GridCellsDialog
        dialog = GridCellsDialog(self)
        if dialog.exec_():
            params = dialog.get_params()
            if params:
                self.cells_widget.generate_grid(**params)


def main():
    """Entry point for cells app."""
    if not PYQT_AVAILABLE:
        print("PyQt5 or PyQt6 is required to run this application.")
        sys.exit(1)
    
    app = QApplication(sys.argv)
    window = CellsApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
