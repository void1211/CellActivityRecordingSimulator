"""Simple GUI application for settings widget using PyQt5."""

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
except ImportError:
    PYQT_AVAILABLE = False

if PYQT_AVAILABLE:
    try:
        from .settings_widget_qt import SettingsWidget
    except ImportError:
        # Fallback for direct execution
        import sys
        from pathlib import Path
        parent_dir = Path(__file__).parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        from settings_widget_qt import SettingsWidget


class SettingsApp(QMainWindow):
    """Simple application to test settings widget using PyQt."""
    
    def __init__(self, initial_settings: Optional[Dict[str, Any]] = None,
                 save_path: Optional[Path] = None,
                 on_save_callback: Optional[Callable[[], None]] = None):
        """Initialize the application.
        
        Args:
            initial_settings: Initial settings dictionary to load (optional)
            save_path: Path to automatically save to (optional)
            on_save_callback: Callback function to call after successful save (optional)
        """
        super().__init__()
        self.setWindowTitle("設定エディタ - Cell Activity Recording Simulator")
        self.setGeometry(100, 100, 900, 700)
        
        self.save_path = save_path
        self.on_save_callback = on_save_callback
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        
        # Settings widget
        try:
            print("設定ウィジェットを初期化しています...")
            self.settings_widget = SettingsWidget(settings=initial_settings)
            print("設定ウィジェットの初期化が完了しました")
            main_layout.addWidget(self.settings_widget)
        except Exception as e:
            import traceback
            error_msg = f"設定ウィジェットの初期化に失敗しました: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            QMessageBox.critical(self, "エラー", error_msg)
            self.settings_widget = None
        
        # Button layout
        button_layout = QHBoxLayout()
        
        load_file_btn = QPushButton("ファイルから読み込み")
        load_file_btn.clicked.connect(self._load_from_file)
        button_layout.addWidget(load_file_btn)
        default_btn = QPushButton("デフォルト設定")
        default_btn.clicked.connect(self._load_default)
        button_layout.addWidget(default_btn)
        button_layout.addStretch()
        save_btn = QPushButton("条件ディレクトリに保存")
        save_btn.clicked.connect(self._save_to_condition_dir)
        button_layout.addWidget(save_btn)
        save_as_btn = QPushButton("名前を付けて保存")
        save_as_btn.clicked.connect(self._save_as)
        button_layout.addWidget(save_as_btn)
        main_layout.addLayout(button_layout)
        
        # Status bar
        self.statusBar().showMessage("準備完了")
        
        # Menu bar
        self._create_menu()
    
    def _create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("ファイル")
        file_menu.addAction("ファイルから読み込み...", self._load_from_file)
        file_menu.addAction("名前を付けて保存...", self._save_as)
        file_menu.addSeparator()
        file_menu.addAction("条件ディレクトリに保存", self._save_to_condition_dir)
        file_menu.addSeparator()
        file_menu.addAction("終了", self.close)
        edit_menu = menubar.addMenu("編集")
        edit_menu.addAction("デフォルト設定を読み込む", self._load_default)
    
    def _load_from_file(self):
        """Load settings from a JSON file (any path)."""
        if self.settings_widget is None:
            QMessageBox.warning(self, "エラー", "設定ウィジェットが初期化されていません")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "設定ファイルを開く", "", "JSON (*.json);;All Files (*)"
        )
        if not file_path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                settings = json.load(f)
            self.settings_widget.load_settings(settings)
            self.statusBar().showMessage(f"読み込みました: {Path(file_path).name}")
            QMessageBox.information(self, "成功", f"設定を読み込みました:\n{file_path}")
        except Exception as e:
            self.statusBar().showMessage(f"エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def _save_as(self):
        """Save settings to a user-chosen path."""
        if self.settings_widget is None:
            QMessageBox.warning(self, "エラー", "設定ウィジェットが初期化されていません")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "名前を付けて保存", "", "JSON (*.json);;All Files (*)"
        )
        if not file_path:
            return
        if not file_path.endswith(".json"):
            file_path = file_path + ".json"
        try:
            settings = self.settings_widget.get_settings()
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2, ensure_ascii=False)
            self.statusBar().showMessage(f"保存しました: {Path(file_path).name}")
            QMessageBox.information(self, "成功", f"設定を保存しました:\n{file_path}")
        except Exception as e:
            self.statusBar().showMessage(f"エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"保存に失敗しました:\n{str(e)}")

    def _save_to_condition_dir(self):
        """Save settings to condition directory."""
        if self.settings_widget is None:
            QMessageBox.warning(self, "エラー", "設定ウィジェットが初期化されていません")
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
            
            settings = self.settings_widget.get_settings()
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2, ensure_ascii=False)
            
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
    
    def _load_default(self):
        """Load default settings."""
        if self.settings_widget is None:
            QMessageBox.warning(self, "エラー", "設定ウィジェットが初期化されていません")
            return
        
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # Try to import default_settings
            try:
                from ..settings.config import default_settings
            except ImportError:
                # Fallback for direct execution
                import sys
                from pathlib import Path
                sys.path.insert(0, str(Path(__file__).parent.parent.parent))
                from cellactivityrecodingsimulator.settings.config import default_settings
            
            settings = default_settings()
            self.settings_widget.load_settings(settings)
            self.statusBar().showMessage("デフォルト設定を読み込みました")
            QMessageBox.information(self, "成功", "デフォルト設定を読み込みました")
        except Exception as e:
            self.statusBar().showMessage(f"エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"デフォルト設定の読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()


def main():
    """Entry point for settings app."""
    if not PYQT_AVAILABLE:
        print("エラー: PyQt5がインストールされていません")
        print("インストール方法: pip install PyQt5")
        sys.exit(1)
    
    try:
        print("設定エディタを起動しています...")
        app = QApplication(sys.argv)
        window = SettingsApp()
        print("設定エディタウィンドウを表示しています...")
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
