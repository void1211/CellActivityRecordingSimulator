"""Main window for GUI application using PyQt5."""

import sys
from pathlib import Path
from typing import Optional

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QFileDialog, QMessageBox, QStatusBar, QMenuBar, QMenu,
        QTabWidget, QLabel, QLineEdit, QTextEdit, QProgressBar,
        QGridLayout, QComboBox, QGroupBox, QInputDialog
    )
    from PyQt5.QtCore import Qt, QThread, pyqtSignal
    from PyQt5.QtGui import QTextCursor
    PYQT_AVAILABLE = True
    PYQT_VERSION = 5
except ImportError:
    try:
        from PyQt6.QtWidgets import (
            QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
            QPushButton, QFileDialog, QMessageBox, QStatusBar, QMenuBar, QMenu,
            QTabWidget, QLabel, QLineEdit, QTextEdit, QProgressBar,
            QGridLayout, QComboBox, QGroupBox, QInputDialog
        )
        from PyQt6.QtCore import Qt, QThread, pyqtSignal
        from PyQt6.QtGui import QTextCursor
        PYQT_AVAILABLE = True
        PYQT_VERSION = 6
    except ImportError:
        PYQT_AVAILABLE = False
        PYQT_VERSION = None

if PYQT_AVAILABLE:
    # Import will be done in methods to handle both relative and absolute imports
    pass


class SimulationThread(QThread):
    """Thread for running simulation in background."""
    
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)
    
    def __init__(self, project_root: Path, example_dir: Optional[str], conditions: str,
                 test_mode: bool, plot: bool, debug: bool):
        """Initialize simulation thread.
        
        Args:
            project_root: Project root directory
            example_dir: Example directory path
            conditions: Conditions pattern
            test_mode: Test mode flag
            plot: Plot flag
            debug: Debug flag
        """
        super().__init__()
        self.project_root = project_root
        self.example_dir = example_dir
        self.conditions = conditions
        self.test_mode = test_mode
        self.plot = plot
        self.debug = debug
    
    def run(self):
        """Run simulation."""
        import sys
        import logging
        from logging import StreamHandler
        
        class LogHandler(StreamHandler):
            """Custom log handler that emits to Qt signal."""
            def __init__(self, signal):
                super().__init__()
                self.signal = signal
            
            def emit(self, record):
                try:
                    msg = self.format(record)
                    self.signal.emit(msg)
                except Exception:
                    self.handleError(record)
        
        # Capture stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        class StreamCapture:
            """Capture stdout/stderr and emit to signal."""
            def __init__(self, signal):
                self.signal = signal
                self.buffer = ""
                self.last_progress_lines = {}  # Store last progress line for each progress bar name
            
            def _extract_progress_name(self, line):
                """Extract progress bar name from line (e.g., 'ノイズ割振中' from 'ノイズ割振中: 12%|...')."""
                import re
                # Match pattern like "名前: XX%|..."
                match = re.match(r'^([^:]+):\s*\d+%', line)
                if match:
                    return match.group(1).strip()
                return None
            
            def write(self, text):
                # Filter out ANSI escape sequences and tqdm control characters
                import re
                # Remove ANSI escape sequences
                text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
                # Remove carriage return
                text = text.replace('\r', '')
                
                self.buffer += text
                # Emit complete lines
                while '\n' in self.buffer:
                    line, self.buffer = self.buffer.split('\n', 1)
                    line = line.strip()
                    
                    # Skip empty lines
                    if not line:
                        continue
                    
                    # Check if this is a tqdm progress line (contains % and |)
                    if '%' in line and '|' in line:
                        # Extract progress bar name
                        progress_name = self._extract_progress_name(line)
                        if progress_name:
                            # Store last progress line for this progress bar
                            self.last_progress_lines[progress_name] = line
                        else:
                            # If we can't extract name, just store as generic
                            self.last_progress_lines['_generic'] = line
                    else:
                        # Emit all stored progress lines before emitting regular line
                        for progress_line in self.last_progress_lines.values():
                            self.signal.emit(progress_line)
                        self.last_progress_lines.clear()
                        # Emit regular line
                        self.signal.emit(line)
                return len(text)
            
            def flush(self):
                # Emit remaining buffer if any
                if self.buffer.strip():
                    line = self.buffer.rstrip()
                    # Remove ANSI escape sequences
                    import re
                    line = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', line)
                    if line:
                        # Check if it's a progress line
                        if '%' in line and '|' in line:
                            progress_name = self._extract_progress_name(line)
                            if progress_name:
                                self.last_progress_lines[progress_name] = line
                            else:
                                self.last_progress_lines['_generic'] = line
                        else:
                            # Emit all stored progress lines before emitting regular line
                            for progress_line in self.last_progress_lines.values():
                                self.signal.emit(progress_line)
                            self.last_progress_lines.clear()
                            self.signal.emit(line)
                    self.buffer = ""
                # Emit all remaining progress lines
                for progress_line in self.last_progress_lines.values():
                    self.signal.emit(progress_line)
                self.last_progress_lines.clear()
        
        stdout_capture = StreamCapture(self.log_message)
        stderr_capture = StreamCapture(self.log_message)
        
        try:
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture
            
            # Setup custom logging handler
            root_logger = logging.getLogger()
            # Remove existing handlers
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
            
            # Add custom handler
            log_handler = LogHandler(self.log_message)
            log_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
            root_logger.addHandler(log_handler)
            root_logger.setLevel(logging.INFO if not self.debug else logging.DEBUG)
            
            import argparse
            from cellactivityrecodingsimulator.core.cli import main as cli_main
            
            args = argparse.Namespace(
                example_dir=self.example_dir if not self.test_mode else None,
                conditions=self.conditions,
                plot=self.plot,
                test=self.test_mode,
                debug=self.debug
            )
            
            cli_main(self.project_root, args)
            self.finished.emit(True, "シミュレーションが正常に完了しました")
        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            self.log_message.emit(error_msg)
            self.finished.emit(False, error_msg)
        finally:
            # Restore stdout and stderr
            sys.stdout = old_stdout
            sys.stderr = old_stderr


class MainWindow(QMainWindow):
    """Main window for the simulator application."""
    
    def __init__(self):
        """Initialize the main window."""
        super().__init__()
        self.setWindowTitle("Cell Activity Recording Simulator")
        self.setGeometry(100, 100, 1200, 800)
        
        # Data
        self.example_dir = ""
        self.condition_dir = ""
        self.conditions_pattern = "condition*"
        self.is_running = False
        self.simulation_thread: Optional[SimulationThread] = None
        
        # Track open windows
        self.settings_window: Optional[QMainWindow] = None
        self.cells_window: Optional[QMainWindow] = None
        self.probe_window: Optional[QMainWindow] = None
        
        # Track progress bar lines for updating
        self.progress_line_indices = {}  # Map progress bar name to line index in log
        
        # Loaded settings data
        self.loaded_settings: Optional[dict] = None
        self.loaded_cells_data: Optional[dict] = None
        self.loaded_probe_data: Optional[dict] = None
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main grid layout (2x2)
        grid_layout = QGridLayout(central_widget)
        grid_layout.setSpacing(5)
        
        # Top row: Settings | Plot
        # Left: Settings section
        settings_group = QWidget()
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setContentsMargins(5, 5, 5, 5)
        
        settings_title = QLabel("設定")
        settings_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        settings_layout.addWidget(settings_title)
        
        # Example directory
        dir_layout = QHBoxLayout()
        dir_layout.addWidget(QLabel("実験ディレクトリ:"))
        self.example_dir_input = QLineEdit()
        self.example_dir_input.setPlaceholderText("実験ディレクトリを選択してください")
        self.example_dir_input.textChanged.connect(self._on_example_dir_changed)
        dir_layout.addWidget(self.example_dir_input)
        browse_dir_btn = QPushButton("参照")
        browse_dir_btn.clicked.connect(self._browse_example_dir)
        dir_layout.addWidget(browse_dir_btn)
        settings_layout.addLayout(dir_layout)
        
        # Condition directory selection
        condition_layout = QHBoxLayout()
        condition_layout.addWidget(QLabel("条件ディレクトリ:"))
        self.condition_combo = QComboBox()
        self.condition_combo.setEditable(True)  # Allow editing for new directory names
        self.condition_combo.currentTextChanged.connect(self._on_condition_changed)
        self.condition_combo.lineEdit().editingFinished.connect(self._on_condition_edited)
        condition_layout.addWidget(self.condition_combo)
        refresh_btn = QPushButton("更新")
        refresh_btn.clicked.connect(self._refresh_conditions)
        condition_layout.addWidget(refresh_btn)
        new_condition_btn = QPushButton("新規作成")
        new_condition_btn.clicked.connect(self._create_new_condition)
        condition_layout.addWidget(new_condition_btn)
        settings_layout.addLayout(condition_layout)
        
        # File status
        status_group = QGroupBox("ファイル状態")
        status_layout = QVBoxLayout(status_group)
        self.settings_status_label = QLabel("設定: 未読み込み")
        self.cells_status_label = QLabel("細胞配置: 未読み込み")
        self.probe_status_label = QLabel("電極配置: 未読み込み")
        status_layout.addWidget(self.settings_status_label)
        status_layout.addWidget(self.cells_status_label)
        status_layout.addWidget(self.probe_status_label)
        settings_layout.addWidget(status_group)
        
        # Configuration buttons
        config_layout = QVBoxLayout()
        
        self.settings_btn = QPushButton("設定を開く")
        self.settings_btn.clicked.connect(self._open_settings)
        self.settings_btn.setEnabled(False)  # Initially disabled
        config_layout.addWidget(self.settings_btn)
        
        self.cells_btn = QPushButton("細胞配置を開く")
        self.cells_btn.clicked.connect(self._open_cells_config)
        self.cells_btn.setEnabled(False)  # Initially disabled
        config_layout.addWidget(self.cells_btn)
        
        self.probe_btn = QPushButton("電極配置を開く")
        self.probe_btn.clicked.connect(self._open_probe_config)
        self.probe_btn.setEnabled(False)  # Initially disabled
        config_layout.addWidget(self.probe_btn)
        
        settings_layout.addLayout(config_layout)
        settings_layout.addStretch()
        
        # Right: Plot section
        plot_group = QWidget()
        plot_layout = QVBoxLayout(plot_group)
        plot_layout.setContentsMargins(5, 5, 5, 5)
        
        plot_title = QLabel("プロット")
        plot_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        plot_layout.addWidget(plot_title)
        
        # Plot widget with tabs
        try:
            from .plot_widget_qt import PlotWidget
            self.plot_widget = PlotWidget()
            plot_layout.addWidget(self.plot_widget)
        except ImportError as e:
            # Fallback if plot widget cannot be imported
            self.plot_widget = QWidget()
            self.plot_widget.setMinimumHeight(300)
            self.plot_widget.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
            plot_label = QLabel(f"プロットエリア\n(プロットウィジェットの読み込みに失敗しました: {str(e)})")
            plot_label.setAlignment(Qt.AlignCenter)
            plot_label_layout = QVBoxLayout(self.plot_widget)
            plot_label_layout.addWidget(plot_label)
            plot_layout.addWidget(self.plot_widget)
        
        plot_layout.addStretch()
        
        # Add top row to grid (row 0)
        grid_layout.addWidget(settings_group, 0, 0, 1, 1)
        grid_layout.addWidget(plot_group, 0, 1, 1, 1)
        
        # Bottom row: Control | Log
        # Left: Control section
        control_group = QWidget()
        control_layout = QVBoxLayout(control_group)
        control_layout.setContentsMargins(5, 5, 5, 5)
        
        control_title = QLabel("実行制御")
        control_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        control_layout.addWidget(control_title)
        
        # Control buttons
        button_layout = QVBoxLayout()
        
        self.run_btn = QPushButton("実行")
        self.run_btn.clicked.connect(self._run_simulation)
        self.run_btn.setMinimumHeight(40)
        button_layout.addWidget(self.run_btn)
        
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self._stop_simulation)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setMinimumHeight(40)
        button_layout.addWidget(self.stop_btn)
        
        control_layout.addLayout(button_layout)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        control_layout.addWidget(self.progress_bar)
        
        control_layout.addStretch()
        
        # Right: Log section
        log_group = QWidget()
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(5, 5, 5, 5)
        
        log_title_layout = QHBoxLayout()
        log_title = QLabel("ログ")
        log_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        log_title_layout.addWidget(log_title)
        log_title_layout.addStretch()
        
        clear_log_btn = QPushButton("クリア")
        clear_log_btn.clicked.connect(self._clear_log)
        log_title_layout.addWidget(clear_log_btn)
        log_layout.addLayout(log_title_layout)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        
        # Add bottom row to grid (row 1)
        grid_layout.addWidget(control_group, 1, 0, 1, 1)
        grid_layout.addWidget(log_group, 1, 1, 1, 1)
        
        # Set stretch factors
        # Top row: 3/4 height, Bottom row: 1/4 height
        # Left column: 1/4 width, Right column: 3/4 width
        grid_layout.setRowStretch(0, 3)  # Top row (3/4 of height)
        grid_layout.setRowStretch(1, 1)   # Bottom row (1/4 of height)
        grid_layout.setColumnStretch(0, 1)  # Left column (1/4 of width)
        grid_layout.setColumnStretch(1, 3)  # Right column (3/4 of width)
        
        # Status bar
        self.statusBar().showMessage("準備完了")
        
        # Menu bar
        self._create_menu()
    
    def _create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("ファイル")
        file_menu.addAction("終了", self.close)
        
        config_menu = menubar.addMenu("設定")
        self.settings_action = config_menu.addAction("シミュレーション設定", self._open_settings)
        self.settings_action.setEnabled(False)  # Initially disabled
        self.cells_action = config_menu.addAction("細胞配置", self._open_cells_config)
        self.cells_action.setEnabled(False)  # Initially disabled
        self.probe_action = config_menu.addAction("電極配置", self._open_probe_config)
        self.probe_action.setEnabled(False)  # Initially disabled
    
    def _browse_example_dir(self):
        """Browse for example directory."""
        directory = QFileDialog.getExistingDirectory(self, "実験ディレクトリを選択")
        if directory:
            self.example_dir_input.setText(directory)
            self.example_dir = directory
            self._refresh_conditions()
            self._update_config_buttons_state()
    
    def _on_example_dir_changed(self, text: str):
        """Handle example directory text change."""
        self.example_dir = text
        if text:
            self._refresh_conditions()
        else:
            self.condition_dir = ""
            self._update_file_status()
        self._update_config_buttons_state()
    
    def _refresh_conditions(self):
        """Refresh condition directories list."""
        self.condition_combo.clear()
        if not self.example_dir:
            return
        
        try:
            example_path = Path(self.example_dir)
            if not example_path.exists():
                return
            
            # Find condition directories
            condition_dirs = []
            for item in example_path.iterdir():
                if item.is_dir() and item.name.startswith("condition"):
                    condition_dirs.append(item.name)
            
            condition_dirs.sort()
            
            if condition_dirs:
                self.condition_combo.addItems(condition_dirs)
                # Auto-select first condition if available
                if self.condition_combo.count() > 0:
                    self.condition_combo.setCurrentIndex(0)
            else:
                self.condition_combo.addItem("(条件ディレクトリが見つかりません)")
        except Exception as e:
            self.log_text.append(f"条件ディレクトリの検索エラー: {str(e)}")
    
    def _update_config_buttons_state(self):
        """Update the enabled state of configuration buttons based on directory selection."""
        enabled = bool(self.example_dir and self.condition_dir)
        self.settings_btn.setEnabled(enabled)
        self.cells_btn.setEnabled(enabled)
        self.probe_btn.setEnabled(enabled)
        if hasattr(self, 'settings_action'):
            self.settings_action.setEnabled(enabled)
            self.cells_action.setEnabled(enabled)
            self.probe_action.setEnabled(enabled)
    
    def _on_condition_changed(self, condition_name: str):
        """Handle condition directory selection change."""
        if not condition_name or condition_name == "(条件ディレクトリが見つかりません)":
            self.condition_dir = ""
            self._update_file_status()
            self._update_config_buttons_state()
            return
        
        # Auto-detect mode based on directory existence
        if self.example_dir:
            condition_path = Path(self.example_dir) / condition_name
            self.condition_dir = condition_name
            if condition_path.exists():
                # Existing directory - auto-load files
                self._load_existing_files()
            else:
                # New directory - clear loaded data
                self.loaded_settings = None
                self.loaded_cells_data = None
                self.loaded_probe_data = None
            self._update_file_status()
            self._update_config_buttons_state()
    
    def _on_condition_edited(self):
        """Handle condition directory name editing finished."""
        condition_name = self.condition_combo.currentText().strip()
        if not condition_name:
            return
        
        # Check if it's a new directory
        if self.example_dir:
            condition_path = Path(self.example_dir) / condition_name
            if not condition_path.exists():
                # New directory - update status
                self.condition_dir = condition_name
                self._update_file_status()
    
    def _create_new_condition(self):
        """Create a new condition directory."""
        if not self.example_dir:
            QMessageBox.warning(self, "警告", "まず実験ディレクトリを選択してください")
            return
        
        # Get directory name from combo box or ask user
        condition_name = self.condition_combo.currentText().strip()
        if not condition_name:
            condition_name, ok = QInputDialog.getText(
                self,
                "新規条件ディレクトリ",
                "条件ディレクトリ名を入力してください:",
                text="condition_new"
            )
            if not ok or not condition_name:
                return
        
        # Validate directory name
        if not condition_name or '/' in condition_name or '\\' in condition_name:
            QMessageBox.warning(self, "警告", "無効なディレクトリ名です")
            return
        
        try:
            condition_path = Path(self.example_dir) / condition_name
            if condition_path.exists():
                reply = QMessageBox.question(
                    self,
                    "確認",
                    f"条件ディレクトリ '{condition_name}' は既に存在します。\n使用しますか？",
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply == QMessageBox.No:
                    return
            else:
                # Create new directory
                condition_path.mkdir(parents=True, exist_ok=True)
                self.log_text.append(f"新しい条件ディレクトリを作成しました: {condition_path}")
            
            # Add to combo box if not already there
            if self.condition_combo.findText(condition_name) == -1:
                self.condition_combo.addItem(condition_name)
            
            # Select the new condition
            self.condition_combo.setCurrentText(condition_name)
            self.condition_dir = condition_name
            
            # Clear loaded data for new directory (auto-detect mode)
            self.loaded_settings = None
            self.loaded_cells_data = None
            self.loaded_probe_data = None
            
            self._update_file_status()
            self._update_config_buttons_state()
            QMessageBox.information(self, "成功", f"条件ディレクトリ '{condition_name}' を準備しました")
        except Exception as e:
            self.log_text.append(f"条件ディレクトリ作成エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"条件ディレクトリの作成に失敗しました:\n{str(e)}")
    
    
    def _load_existing_files(self):
        """Load existing configuration files from condition directory."""
        if not self.example_dir or not self.condition_dir:
            return
        
        try:
            condition_path = Path(self.example_dir) / self.condition_dir
            
            # Load settings.json
            settings_path = condition_path / "settings.json"
            if settings_path.exists():
                import json
                with open(settings_path, "r", encoding="utf-8") as f:
                    self.loaded_settings = json.load(f)
                try:
                    self.log_text.append(f"設定ファイルを読み込みました: {settings_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_settings = None
            
            # Load cells.json
            cells_path = condition_path / "cells.json"
            if cells_path.exists():
                import json
                with open(cells_path, "r", encoding="utf-8") as f:
                    self.loaded_cells_data = json.load(f)
                try:
                    self.log_text.append(f"細胞配置ファイルを読み込みました: {cells_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_cells_data = None
            
            # Load probe.json
            probe_path = condition_path / "probe.json"
            if probe_path.exists():
                import json
                with open(probe_path, "r", encoding="utf-8") as f:
                    self.loaded_probe_data = json.load(f)
                try:
                    self.log_text.append(f"電極配置ファイルを読み込みました: {probe_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_probe_data = None
            
            self._update_file_status()
            # Update plots after loading files
            self._update_plots()
            # Update probe data in signal plot widget
            if hasattr(self, 'plot_widget') and hasattr(self.plot_widget, 'signal_tab'):
                if self.plot_widget.signal_tab is not None:
                    self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
        except Exception as e:
            try:
                self.log_text.append(f"ファイル読み込みエラー: {str(e)}")
            except RuntimeError:
                pass  # Widget already deleted
            QMessageBox.warning(self, "エラー", f"ファイルの読み込みに失敗しました:\n{str(e)}")
    
    def _update_file_status(self):
        """Update file status labels."""
        if not self.example_dir or not self.condition_dir:
            self.settings_status_label.setText("設定: 未読み込み")
            self.cells_status_label.setText("細胞配置: 未読み込み")
            self.probe_status_label.setText("電極配置: 未読み込み")
            return
        
        condition_path = Path(self.example_dir) / self.condition_dir
        
        # Settings status
        settings_path = condition_path / "settings.json"
        if settings_path.exists() and self.loaded_settings:
            self.settings_status_label.setText(f"設定: ✓ 読み込み済み ({settings_path.name})")
            self.settings_status_label.setStyleSheet("color: green;")
        elif settings_path.exists():
            self.settings_status_label.setText(f"設定: ⚠ ファイルあり ({settings_path.name})")
            self.settings_status_label.setStyleSheet("color: orange;")
        else:
            self.settings_status_label.setText("設定: ✗ ファイルなし")
            self.settings_status_label.setStyleSheet("color: red;")
        
        # Cells status
        cells_path = condition_path / "cells.json"
        if cells_path.exists() and self.loaded_cells_data:
            self.cells_status_label.setText(f"細胞配置: ✓ 読み込み済み ({cells_path.name})")
            self.cells_status_label.setStyleSheet("color: green;")
        elif cells_path.exists():
            self.cells_status_label.setText(f"細胞配置: ⚠ ファイルあり ({cells_path.name})")
            self.cells_status_label.setStyleSheet("color: orange;")
        else:
            self.cells_status_label.setText("細胞配置: ✗ ファイルなし")
            self.cells_status_label.setStyleSheet("color: red;")
        
        # Probe status
        probe_path = condition_path / "probe.json"
        if probe_path.exists() and self.loaded_probe_data:
            self.probe_status_label.setText(f"電極配置: ✓ 読み込み済み ({probe_path.name})")
            self.probe_status_label.setStyleSheet("color: green;")
        elif probe_path.exists():
            self.probe_status_label.setText(f"電極配置: ⚠ ファイルあり ({probe_path.name})")
            self.probe_status_label.setStyleSheet("color: orange;")
        else:
            self.probe_status_label.setText("電極配置: ✗ ファイルなし")
            self.probe_status_label.setStyleSheet("color: red;")
    
    def _open_settings(self):
        """Open settings widget in a new window."""
        try:
            # If window already exists and is visible, bring it to front
            if self.settings_window is not None and self.settings_window.isVisible():
                self.settings_window.raise_()
                self.settings_window.activateWindow()
                return
            # If window exists but is not visible, reset it
            if self.settings_window is not None:
                self.settings_window = None
            
            try:
                from .settings_app_qt import SettingsApp
            except ImportError:
                # Fallback for direct execution
                import sys
                import pathlib
                parent_dir = pathlib.Path(__file__).parent
                if str(parent_dir) not in sys.path:
                    sys.path.insert(0, str(parent_dir))
                from settings_app_qt import SettingsApp
            
            # Pass loaded settings if available (auto-detect: if loaded_settings exists, use it)
            initial_settings = self.loaded_settings if self.loaded_settings is not None else None
            save_path = None
            if self.example_dir and self.condition_dir:
                save_path = Path(self.example_dir) / self.condition_dir / "settings.json"
            
            # Callback to update main window after save
            def on_settings_saved():
                if self.example_dir and self.condition_dir:
                    self._load_existing_files()
                    self._update_plots()
            
            self.settings_window = SettingsApp(
                initial_settings=initial_settings, 
                save_path=save_path,
                on_save_callback=on_settings_saved
            )
            self.settings_window.show()
            self.settings_window.raise_()
            self.settings_window.activateWindow()
            
            # Reload files when window is closed
            def on_settings_closed():
                try:
                    if self.example_dir and self.condition_dir:
                        self._load_existing_files()
                        self._update_plots()
                except RuntimeError:
                    # Widget already deleted, ignore
                    pass
                finally:
                    self.settings_window = None
            
            self.settings_window.destroyed.connect(on_settings_closed)
        except Exception as e:
            import traceback
            error_msg = f"設定ウィンドウを開けませんでした:\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(self, "エラー", f"設定ウィンドウを開けませんでした:\n{str(e)}")
            self.settings_window = None
    
    def _open_cells_config(self):
        """Open cells configuration widget in a new window."""
        try:
            # If window already exists and is visible, bring it to front
            if self.cells_window is not None and self.cells_window.isVisible():
                self.cells_window.raise_()
                self.cells_window.activateWindow()
                return
            # If window exists but is not visible, reset it
            if self.cells_window is not None:
                self.cells_window = None
            
            try:
                from .cells_app_qt import CellsApp
            except ImportError:
                # Fallback for direct execution
                import sys
                import pathlib
                parent_dir = pathlib.Path(__file__).parent
                if str(parent_dir) not in sys.path:
                    sys.path.insert(0, str(parent_dir))
                from cells_app_qt import CellsApp
            
            # Use loaded data if available, otherwise try to load from directory
            cells_data = None
            save_path = None
            if self.example_dir and self.condition_dir:
                cells_path = Path(self.example_dir) / self.condition_dir / "cells.json"
                save_path = cells_path
                if self.loaded_cells_data:
                    cells_data = self.loaded_cells_data
                elif cells_path.exists():
                    try:
                        import json
                        with open(cells_path, "r", encoding="utf-8") as f:
                            cells_data = json.load(f)
                    except Exception:
                        pass
            
            # Callback to update main window after save
            def on_cells_saved():
                if self.example_dir and self.condition_dir:
                    self._load_existing_files()
                    self._update_plots()
            
            self.cells_window = CellsApp(
                initial_data=cells_data,
                save_path=save_path,
                on_save_callback=on_cells_saved
            )
            self.cells_window.show()
            self.cells_window.raise_()
            self.cells_window.activateWindow()
            
            # Reload files when window is closed
            def on_cells_closed():
                try:
                    if self.example_dir and self.condition_dir:
                        self._load_existing_files()
                        self._update_plots()
                except RuntimeError:
                    # Widget already deleted, ignore
                    pass
                finally:
                    self.cells_window = None
            
            self.cells_window.destroyed.connect(on_cells_closed)
        except Exception as e:
            import traceback
            error_msg = f"細胞配置ウィンドウを開けませんでした:\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(self, "エラー", f"細胞配置ウィンドウを開けませんでした:\n{str(e)}")
            self.cells_window = None
    
    def _open_probe_config(self):
        """Open probe configuration widget in a new window."""
        try:
            # If window already exists and is visible, bring it to front
            if self.probe_window is not None and self.probe_window.isVisible():
                self.probe_window.raise_()
                self.probe_window.activateWindow()
                return
            # If window exists but is not visible, reset it
            if self.probe_window is not None:
                self.probe_window = None
            
            try:
                from .probe_app_qt import ProbeApp
            except ImportError:
                # Fallback for direct execution
                import sys
                import pathlib
                parent_dir = pathlib.Path(__file__).parent
                if str(parent_dir) not in sys.path:
                    sys.path.insert(0, str(parent_dir))
                from probe_app_qt import ProbeApp
            
            # Use loaded data if available, otherwise try to load from directory
            probe_data = None
            save_path = None
            if self.example_dir and self.condition_dir:
                probe_path = Path(self.example_dir) / self.condition_dir / "probe.json"
                save_path = probe_path
                if self.loaded_probe_data:
                    probe_data = self.loaded_probe_data
                elif probe_path.exists():
                    try:
                        import json
                        with open(probe_path, "r", encoding="utf-8") as f:
                            probe_data = json.load(f)
                    except Exception:
                        pass
            
            # Callback to update main window after save
            def on_probe_saved():
                if self.example_dir and self.condition_dir:
                    self._load_existing_files()
                    self._update_plots()
            
            self.probe_window = ProbeApp(
                initial_data=probe_data,
                save_path=save_path,
                on_save_callback=on_probe_saved
            )
            self.probe_window.show()
            self.probe_window.raise_()
            self.probe_window.activateWindow()
            
            # Reload files when window is closed
            def on_probe_closed():
                try:
                    if self.example_dir and self.condition_dir:
                        self._load_existing_files()
                        self._update_plots()
                except RuntimeError:
                    # Widget already deleted, ignore
                    pass
                finally:
                    self.probe_window = None
            
            self.probe_window.destroyed.connect(on_probe_closed)
        except Exception as e:
            import traceback
            error_msg = f"電極配置ウィンドウを開けませんでした:\n{str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(self, "エラー", f"電極配置ウィンドウを開けませんでした:\n{str(e)}")
            self.probe_window = None
    
    def _run_simulation(self):
        """Run simulation."""
        if self.is_running:
            QMessageBox.warning(self, "警告", "シミュレーションは既に実行中です")
            return
        
        # Get values from UI
        self.example_dir = self.example_dir_input.text()
        
        # Validation
        if not self.example_dir:
            QMessageBox.warning(self, "警告", "実験ディレクトリを選択してください")
            return
        
        if not self.condition_dir:
            QMessageBox.warning(self, "警告", "条件ディレクトリを選択してください")
            return
        
        # Check required files exist
        condition_path = Path(self.example_dir) / self.condition_dir
        settings_path = condition_path / "settings.json"
        cells_path = condition_path / "cells.json"
        probe_path = condition_path / "probe.json"
        
        missing_files = []
        if not settings_path.exists():
            missing_files.append(f"設定ファイル: {settings_path.name}")
        if not cells_path.exists():
            missing_files.append(f"細胞配置ファイル: {cells_path.name}")
        if not probe_path.exists():
            missing_files.append(f"電極配置ファイル: {probe_path.name}")
        
        if missing_files:
            missing_list = "\n".join(f"  - {f}" for f in missing_files)
            reply = QMessageBox.warning(
                self,
                "必要なファイルが見つかりません",
                f"以下のファイルが見つかりません:\n\n{missing_list}\n\n"
                f"設定ウィンドウでファイルを作成してから実行してください。\n"
                f"実行を続行しますか？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
        
        # Ensure settings file exists (critical for simulation)
        if not settings_path.exists():
            QMessageBox.critical(
                self,
                "エラー",
                f"設定ファイルが見つかりません:\n{settings_path}\n\n"
                f"設定ウィンドウで設定ファイルを作成してから実行してください。"
            )
            return
        
        # Update UI
        self.is_running = True
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress
        self.statusBar().showMessage("シミュレーション実行中...")
        
        # Get project root
        project_root = Path(__file__).parent.parent.parent.parent
        
        # Start simulation thread
        # Use condition_dir if specified, otherwise use pattern
        conditions = self.condition_dir if self.condition_dir else self.conditions_pattern
        
        self.simulation_thread = SimulationThread(
            project_root=project_root,
            example_dir=self.example_dir if self.example_dir else None,
            conditions=conditions,
            test_mode=False,
            plot=False,
            debug=False
        )
        self.simulation_thread.finished.connect(self._simulation_finished)
        self.simulation_thread.log_message.connect(self._append_log)
        self.simulation_thread.start()
    
    def _stop_simulation(self):
        """Stop simulation."""
        if self.simulation_thread and self.simulation_thread.isRunning():
            self.simulation_thread.terminate()
            self.simulation_thread.wait()
            self._simulation_finished(False, "シミュレーションが停止されました")
    
    def _simulation_finished(self, success: bool, message: str):
        """Handle simulation completion.
        
        Args:
            success: Whether simulation succeeded
            message: Completion message
        """
        self.is_running = False
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        
        if success:
            self.statusBar().showMessage("シミュレーション完了")
            QMessageBox.information(self, "成功", message)
            # Load signal data for plotting
            self._load_signal_data()
        else:
            self.statusBar().showMessage("シミュレーション失敗")
            QMessageBox.critical(self, "エラー", message)
    
    def _load_signal_data(self):
        """Load signal data after simulation completion."""
        if not hasattr(self, 'plot_widget') or not hasattr(self.plot_widget, 'signal_tab'):
            return
        
        if self.plot_widget.signal_tab is None:
            return
        
        if not self.example_dir or not self.condition_dir:
            return
        
        try:
            # Find signal files in cars directory
            cars_dir = Path(self.example_dir) / self.condition_dir / "cars"
            if not cars_dir.exists():
                return
            
            # Get sampling frequency from settings
            fs = 30000.0  # Default
            if self.loaded_settings:
                fs = self.loaded_settings.get("baseSettings", {}).get("fs", 30000.0)
            
            # Set cars directory and load initial signal
            self.plot_widget.signal_tab.fs = fs
            self.plot_widget.signal_tab.set_cars_dir(cars_dir)
            
            # Set probe data for spatial colormap
            if self.loaded_probe_data:
                self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
        except Exception as e:
            print(f"Error loading signal data: {e}")
    
    def _append_log(self, message: str):
        """Append message to log area.
        
        Args:
            message: Log message
        """
        import re
        
        # Check if this is a tqdm progress line (contains % and |)
        if '%' in message and '|' in message:
            # Extract progress bar name
            match = re.match(r'^([^:]+):\s*\d+%', message)
            if match:
                progress_name = match.group(1).strip()
                
                # Check if we have a previous line for this progress bar
                if progress_name in self.progress_line_indices:
                    # Update existing line using QTextCursor
                    line_index = self.progress_line_indices[progress_name]
                    cursor = self.log_text.textCursor()
                    
                    # Get the document
                    doc = self.log_text.document()
                    block = doc.findBlockByNumber(line_index)
                    
                    if block.isValid():
                        # Move cursor to the start of the line
                        cursor.setPosition(block.position())
                        # Select the entire line
                        if PYQT_VERSION == 5:
                            cursor.movePosition(QTextCursor.EndOfLine, QTextCursor.KeepAnchor)
                        else:
                            cursor.movePosition(QTextCursor.MoveOperation.EndOfLine, QTextCursor.MoveMode.KeepAnchor)
                        # Replace with new message
                        cursor.removeSelectedText()
                        cursor.insertText(message)
                        # Set cursor back to the widget
                        self.log_text.setTextCursor(cursor)
                    else:
                        # Line was removed, just append
                        self.log_text.append(message)
                        self.progress_line_indices[progress_name] = doc.blockCount() - 1
                else:
                    # New progress bar, append and track
                    self.log_text.append(message)
                    self.progress_line_indices[progress_name] = self.log_text.document().blockCount() - 1
            else:
                # Progress line without recognizable name, just append
                self.log_text.append(message)
        else:
            # Regular line - clear progress line indices when non-progress line appears
            # (this means progress bars are done)
            if self.progress_line_indices:
                self.progress_line_indices.clear()
            self.log_text.append(message)
        
        # Auto-scroll to bottom
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def _clear_log(self):
        """Clear log area."""
        self.log_text.clear()
        self.progress_line_indices.clear()
    
    def _update_plots(self):
        """Update all plots with current data."""
        if not hasattr(self, 'plot_widget') or not hasattr(self.plot_widget, 'update_all_plots'):
            return
        
        try:
            self.plot_widget.update_all_plots(
                cells_data=self.loaded_cells_data,
                probe_data=self.loaded_probe_data
            )
            # Update probe data in signal plot widget
            if hasattr(self.plot_widget, 'signal_tab') and self.plot_widget.signal_tab is not None:
                self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
        except Exception as e:
            # Silently fail if plot update fails
            pass


def main():
    """Entry point for main window app."""
    if not PYQT_AVAILABLE:
        print("エラー: PyQt5またはPyQt6がインストールされていません")
        print("インストール方法:")
        print("  pip install PyQt5")
        print("  または")
        print("  pip install PyQt6")
        sys.exit(1)
    
    try:
        print("メインウィンドウを起動しています...")
        app = QApplication(sys.argv)
        window = MainWindow()
        print("メインウィンドウを表示しています...")
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
