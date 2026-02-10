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
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSettings
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False


class SimulationThread(QThread):
    """Thread for running simulation in background."""
    
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)
    progress_update = pyqtSignal(str, int)  # operation name, percent (0-100)
    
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
            """Capture stdout/stderr: progress lines -> progress_update, other lines -> log_message."""
            def __init__(self, log_signal, progress_signal):
                self.log_signal = log_signal
                self.progress_signal = progress_signal
                self.buffer = ""
            
            def _parse_tqdm_line(self, line):
                """Extract (name, percent) from tqdm line or None if not tqdm."""
                import re
                # tqdm 形式: "desc:  N%|..." または "desc:  N%" のみ（改行で分割される場合あり）
                match = re.search(r'([^:]+):\s*(\d+)%', line)
                if match:
                    name = match.group(1).strip()
                    percent = min(100, max(0, int(match.group(2))))
                    return (name, percent)
                return None
            
            def write(self, text):
                import re
                text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
                # tqdm は \r で同じ行を上書きするため、\r を改行として扱い進捗を都度更新する
                text = text.replace('\r', '\n')
                self.buffer += text
                while '\n' in self.buffer:
                    line, self.buffer = self.buffer.split('\n', 1)
                    line = line.strip()
                    if not line:
                        continue
                    parsed = self._parse_tqdm_line(line)
                    if parsed is not None:
                        name, percent = parsed
                        self.progress_signal.emit(name, percent)
                    else:
                        self.log_signal.emit(line)
                return len(text)
            
            def flush(self):
                import re
                if self.buffer.strip():
                    line = self.buffer.rstrip()
                    line = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', line)
                    if line:
                        parsed = self._parse_tqdm_line(line)
                        if parsed is not None:
                            self.progress_signal.emit(parsed[0], parsed[1])
                        else:
                            self.log_signal.emit(line)
                    self.buffer = ""
        
        stdout_capture = StreamCapture(self.log_message, self.progress_update)
        stderr_capture = StreamCapture(self.log_message, self.progress_update)
        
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
        
        # 進捗セグメント: tqdm の操作名 -> (全体の開始%, 幅%)。逆戻りしないよう各処理に固有の区間を割り当て
        self._tqdm_to_segment = {
            "条件細胞の生成": (0, 33),
            "背景活動細胞生成中": (33, 17),
            "ノイズ割振中": (50, 16),
            "ノイズ割振中 (GPU)": (50, 16),
            "チャンネル信号生成中": (66, 34),
        }
        # 表示用ラベル（ステージ名）
        self._tqdm_to_label = {
            "条件細胞の生成": "条件細胞の生成",
            "背景活動細胞生成中": "ノイズ細胞の生成",
            "ノイズ割振中": "ノイズ細胞の生成",
            "ノイズ割振中 (GPU)": "ノイズ細胞の生成",
            "チャンネル信号生成中": "チャンネル信号の生成",
        }
        
        # Loaded settings data
        self.loaded_settings: Optional[dict] = None
        self.loaded_settings_path: Optional[Path] = None  # Path from which settings were loaded (condition dir or external file)
        self.loaded_cells_data: Optional[dict] = None
        self.loaded_cells_path: Optional[Path] = None
        self.loaded_probe_data: Optional[dict] = None
        self.loaded_probe_path: Optional[Path] = None
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main grid layout (2x2)
        grid_layout = QGridLayout(central_widget)
        grid_layout.setSpacing(5)
        
        # Top row: Settings | Plot
        # Left: Three visually separated sections (設定 / 細胞配置 / 電極配置)
        left_column = QWidget()
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(10)

        # --- 設定 (Settings) ---
        settings_group = QGroupBox("設定")
        settings_layout = QVBoxLayout(settings_group)
        # 実験ディレクトリ: PATH [参照]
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
        # 条件ディレクトリ: [combo] [更新] [新規作成]
        condition_layout = QHBoxLayout()
        condition_layout.addWidget(QLabel("条件ディレクトリ:"))
        self.condition_combo = QComboBox()
        self.condition_combo.setEditable(True)
        self.condition_combo.currentTextChanged.connect(self._on_condition_changed)
        self.condition_combo.lineEdit().editingFinished.connect(self._on_condition_edited)
        condition_layout.addWidget(self.condition_combo)
        new_condition_btn = QPushButton("新規作成")
        new_condition_btn.clicked.connect(self._create_new_condition)
        condition_layout.addWidget(new_condition_btn)
        settings_layout.addLayout(condition_layout)
        self.settings_status_label = QLabel("設定: 未読み込み")
        settings_layout.addWidget(self.settings_status_label)
        self.settings_btn = QPushButton("設定を開く")
        self.settings_btn.clicked.connect(self._open_settings)
        self.settings_btn.setEnabled(False)
        settings_layout.addWidget(self.settings_btn)
        self.load_settings_file_btn = QPushButton("設定ファイルを読み込み")
        self.load_settings_file_btn.clicked.connect(self._load_settings_from_file)
        self.load_settings_file_btn.setToolTip("任意のパスから settings.json を読み込む")
        settings_layout.addWidget(self.load_settings_file_btn)
        left_layout.addWidget(settings_group)

        # --- 細胞配置 (Cells) ---
        cells_group = QGroupBox("細胞配置")
        cells_layout = QVBoxLayout(cells_group)
        self.cells_status_label = QLabel("細胞配置: 未読み込み")
        cells_layout.addWidget(self.cells_status_label)
        self.cells_btn = QPushButton("細胞配置を開く")
        self.cells_btn.clicked.connect(self._open_cells_config)
        self.cells_btn.setEnabled(False)
        cells_layout.addWidget(self.cells_btn)
        self.load_cells_file_btn = QPushButton("細胞配置ファイルを読み込み")
        self.load_cells_file_btn.clicked.connect(self._load_cells_from_file)
        self.load_cells_file_btn.setToolTip("任意のパスから cells.json を読み込む")
        cells_layout.addWidget(self.load_cells_file_btn)
        left_layout.addWidget(cells_group)

        # --- 電極配置 (Probe) ---
        probe_group = QGroupBox("電極配置")
        probe_layout = QVBoxLayout(probe_group)
        self.probe_status_label = QLabel("電極配置: 未読み込み")
        probe_layout.addWidget(self.probe_status_label)
        self.probe_btn = QPushButton("電極配置を開く")
        self.probe_btn.clicked.connect(self._open_probe_config)
        self.probe_btn.setEnabled(False)
        probe_layout.addWidget(self.probe_btn)
        self.load_probe_file_btn = QPushButton("電極配置ファイルを読み込み")
        self.load_probe_file_btn.clicked.connect(self._load_probe_from_file)
        self.load_probe_file_btn.setToolTip("任意のパスから probe.json を読み込む")
        probe_layout.addWidget(self.load_probe_file_btn)
        left_layout.addWidget(probe_group)

        left_layout.addStretch()
        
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
            if hasattr(self.plot_widget, "cells_edited") and self.plot_widget.cells_edited is not None:
                self.plot_widget.cells_edited.connect(self._on_plot_cells_edited)
            if hasattr(self.plot_widget, "probe_edited") and self.plot_widget.probe_edited is not None:
                self.plot_widget.probe_edited.connect(self._on_plot_probe_edited)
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
        grid_layout.addWidget(left_column, 0, 0, 1, 1)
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
        
        # Progress (only for long-running operations; not shown in log)
        self.progress_label = QLabel("")
        self.progress_label.setWordWrap(True)
        self.progress_label.setStyleSheet("color: #333; font-size: 12px;")
        self.progress_label.setVisible(False)
        control_layout.addWidget(self.progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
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

        # Restore last experiment dir after all widgets exist (avoids signal firing before condition_combo exists)
        self._restore_last_experiment_dir()
    
    def _create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("ファイル")
        file_menu.addAction("終了", self.close)
        
        config_menu = menubar.addMenu("設定")
        config_menu.addAction("設定ファイルを読み込み...", self._load_settings_from_file)
        config_menu.addAction("細胞配置ファイルを読み込み...", self._load_cells_from_file)
        config_menu.addAction("電極配置ファイルを読み込み...", self._load_probe_from_file)
        config_menu.addSeparator()
        self.settings_action = config_menu.addAction("シミュレーション設定", self._open_settings)
        self.settings_action.setEnabled(False)  # Initially disabled
        self.cells_action = config_menu.addAction("細胞配置", self._open_cells_config)
        self.cells_action.setEnabled(False)  # Initially disabled
        self.probe_action = config_menu.addAction("電極配置", self._open_probe_config)
        self.probe_action.setEnabled(False)  # Initially disabled
    
    def _settings(self) -> "QSettings":
        """Return QSettings instance for this application."""
        return QSettings("CellActivityRecordingSimulator", "CARS")

    def _restore_last_experiment_dir(self):
        """Restore last used experiment directory from saved settings."""
        s = self._settings()
        last_dir = s.value("main/last_experiment_dir", "", type=str) or ""
        if last_dir and Path(last_dir).exists():
            self.example_dir_input.setText(last_dir)
            self.example_dir = last_dir
            self._refresh_conditions()
            self._update_config_buttons_state()

    def _save_experiment_dir(self, directory: str):
        """Save experiment directory to settings for next session."""
        if directory:
            s = self._settings()
            s.setValue("main/last_experiment_dir", directory)
            s.sync()

    def _browse_example_dir(self):
        """Browse for example directory."""
        s = self._settings()
        start_dir = s.value("main/last_experiment_dir", "", type=str) or ""
        if not start_dir or not Path(start_dir).exists():
            start_dir = ""
        directory = QFileDialog.getExistingDirectory(
            self, "実験ディレクトリを選択", start_dir
        )
        if directory:
            self.example_dir_input.setText(directory)
            self.example_dir = directory
            self._save_experiment_dir(directory)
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
    
    def _get_condition_path(self) -> Optional[Path]:
        """条件ディレクトリの実際のパス（絶対パスの場合はそのまま、相対の場合は実験ディレクトリ直下）。"""
        if not self.condition_dir or self.condition_dir == "(条件ディレクトリが見つかりません)":
            return None
        p = Path(self.condition_dir)
        if p.is_absolute():
            return p
        if self.example_dir:
            return Path(self.example_dir) / self.condition_dir
        return None

    def _refresh_conditions(self):
        """Refresh condition directories list (under experiment dir)."""
        self.condition_combo.clear()
        if not self.example_dir:
            return
        
        try:
            example_path = Path(self.example_dir)
            if not example_path.exists():
                return
            
            # 条件ディレクトリ: 実験ディレクトリ直下のすべてのサブディレクトリ
            condition_dirs = []
            for item in example_path.iterdir():
                if item.is_dir():
                    condition_dirs.append(item.name)
            
            condition_dirs.sort()
            
            if condition_dirs:
                self.condition_combo.addItems(condition_dirs)
                if self.condition_combo.count() > 0:
                    self.condition_combo.setCurrentIndex(0)
            else:
                self.condition_combo.addItem("(条件ディレクトリが見つかりません)")
        except Exception as e:
            self.log_text.append(f"条件ディレクトリの検索エラー: {str(e)}")
    
    def _update_config_buttons_state(self):
        """Update the enabled state of configuration buttons based on directory selection."""
        enabled = bool(self._get_condition_path())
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
        
        self.condition_dir = condition_name
        condition_path = self._get_condition_path()
        if condition_path and condition_path.exists():
            self._load_existing_files()
        elif condition_path and self.example_dir and not condition_path.exists():
            self.loaded_settings = None
            self.loaded_settings_path = None
            self.loaded_cells_data = None
            self.loaded_cells_path = None
            self.loaded_probe_data = None
            self.loaded_probe_path = None
        self._update_file_status()
        self._update_config_buttons_state()
    
    def _on_condition_edited(self):
        """Handle condition directory name editing finished."""
        condition_name = self.condition_combo.currentText().strip()
        if not condition_name:
            return
        
        # Check if it's a new directory
        self.condition_dir = condition_name
        condition_path = self._get_condition_path()
        if self.example_dir and condition_path and not condition_path.exists():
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
            self.loaded_settings_path = None
            self.loaded_cells_data = None
            self.loaded_cells_path = None
            self.loaded_probe_data = None
            self.loaded_probe_path = None
            
            self._update_file_status()
            self._update_config_buttons_state()
            QMessageBox.information(self, "成功", f"条件ディレクトリ '{condition_name}' を準備しました")
        except Exception as e:
            self.log_text.append(f"条件ディレクトリ作成エラー: {str(e)}")
            QMessageBox.critical(self, "エラー", f"条件ディレクトリの作成に失敗しました:\n{str(e)}")
    
    
    def _load_existing_files(self):
        """Load existing configuration files from condition directory."""
        condition_path = self._get_condition_path()
        if not condition_path:
            return
        
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            
            # Load settings.json
            settings_path = condition_path / "settings.json"
            if settings_path.exists():
                import json
                with open(settings_path, "r", encoding="utf-8") as f:
                    self.loaded_settings = json.load(f)
                self.loaded_settings_path = settings_path
                try:
                    self.log_text.append(f"設定ファイルを読み込みました: {settings_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_settings = None
                self.loaded_settings_path = None
            
            # Load cells.json
            cells_path = condition_path / "cells.json"
            if cells_path.exists():
                import json
                with open(cells_path, "r", encoding="utf-8") as f:
                    self.loaded_cells_data = json.load(f)
                self.loaded_cells_path = cells_path
                try:
                    self.log_text.append(f"細胞配置ファイルを読み込みました: {cells_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_cells_data = None
                self.loaded_cells_path = None
            
            # Load probe.json
            probe_path = condition_path / "probe.json"
            if probe_path.exists():
                import json
                with open(probe_path, "r", encoding="utf-8") as f:
                    self.loaded_probe_data = json.load(f)
                self.loaded_probe_path = probe_path
                try:
                    self.log_text.append(f"電極配置ファイルを読み込みました: {probe_path}")
                except RuntimeError:
                    pass  # Widget already deleted
            else:
                self.loaded_probe_data = None
                self.loaded_probe_path = None
            
            self._update_file_status()
            # Update plots after loading files
            self._update_plots()
            # Update probe data in signal plot widget
            if hasattr(self, 'plot_widget') and hasattr(self.plot_widget, 'signal_tab'):
                if self.plot_widget.signal_tab is not None:
                    self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
            # Load existing channel signal results (cars) if present
            cars_dir = condition_path / "cars"
            if cars_dir.exists():
                self._load_signal_data()
                if (cars_dir / "signalRaw.npy").exists():
                    try:
                        self.log_text.append(f"チャンネル信号を読み込みました: {cars_dir}")
                    except RuntimeError:
                        pass  # Widget already deleted
        except Exception as e:
            try:
                self.log_text.append(f"ファイル読み込みエラー: {str(e)}")
            except RuntimeError:
                pass  # Widget already deleted
            QMessageBox.warning(self, "エラー", f"ファイルの読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()
    
    def _update_file_status(self):
        """Update file status labels."""
        condition_path = self._get_condition_path()
        if not condition_path:
            # No condition dir: show status from externally loaded paths if any
            if self.loaded_settings is not None and self.loaded_settings_path is not None:
                self.settings_status_label.setText(f"設定: ✓ 読み込み済み ({self.loaded_settings_path.name})")
                self.settings_status_label.setStyleSheet("color: green;")
            else:
                self.settings_status_label.setText("設定: 未読み込み")
                self.settings_status_label.setStyleSheet("")
            if self.loaded_cells_data is not None and self.loaded_cells_path is not None:
                self.cells_status_label.setText(f"細胞配置: ✓ 読み込み済み ({self.loaded_cells_path.name})")
                self.cells_status_label.setStyleSheet("color: green;")
            else:
                self.cells_status_label.setText("細胞配置: 未読み込み")
                self.cells_status_label.setStyleSheet("")
            if self.loaded_probe_data is not None and self.loaded_probe_path is not None:
                self.probe_status_label.setText(f"電極配置: ✓ 読み込み済み ({self.loaded_probe_path.name})")
                self.probe_status_label.setStyleSheet("color: green;")
            else:
                self.probe_status_label.setText("電極配置: 未読み込み")
                self.probe_status_label.setStyleSheet("")
            return
        
        # Settings status: may come from condition dir or from external file (loaded_settings_path)
        settings_path = condition_path / "settings.json"
        if self.loaded_settings is not None:
            display_name = (self.loaded_settings_path.name if self.loaded_settings_path else settings_path.name) if settings_path.exists() else (self.loaded_settings_path.name if self.loaded_settings_path else "読み込み済み")
            self.settings_status_label.setText(f"設定: ✓ 読み込み済み ({display_name})")
            self.settings_status_label.setStyleSheet("color: green;")
        elif settings_path.exists():
            self.settings_status_label.setText(f"設定: ⚠ ファイルあり ({settings_path.name})")
            self.settings_status_label.setStyleSheet("color: orange;")
        else:
            self.settings_status_label.setText("設定: ✗ ファイルなし")
            self.settings_status_label.setStyleSheet("color: red;")
        
        # Cells status (may come from condition dir or external file)
        cells_path = condition_path / "cells.json"
        if self.loaded_cells_data is not None:
            display_name = (self.loaded_cells_path.name if self.loaded_cells_path else cells_path.name) if cells_path.exists() else (self.loaded_cells_path.name if self.loaded_cells_path else "読み込み済み")
            self.cells_status_label.setText(f"細胞配置: ✓ 読み込み済み ({display_name})")
            self.cells_status_label.setStyleSheet("color: green;")
        elif cells_path.exists():
            self.cells_status_label.setText(f"細胞配置: ⚠ ファイルあり ({cells_path.name})")
            self.cells_status_label.setStyleSheet("color: orange;")
        else:
            self.cells_status_label.setText("細胞配置: ✗ ファイルなし")
            self.cells_status_label.setStyleSheet("color: red;")
        
        # Probe status (may come from condition dir or external file)
        probe_path = condition_path / "probe.json"
        if self.loaded_probe_data is not None:
            display_name = (self.loaded_probe_path.name if self.loaded_probe_path else probe_path.name) if probe_path.exists() else (self.loaded_probe_path.name if self.loaded_probe_path else "読み込み済み")
            self.probe_status_label.setText(f"電極配置: ✓ 読み込み済み ({display_name})")
            self.probe_status_label.setStyleSheet("color: green;")
        elif probe_path.exists():
            self.probe_status_label.setText(f"電極配置: ⚠ ファイルあり ({probe_path.name})")
            self.probe_status_label.setStyleSheet("color: orange;")
        else:
            self.probe_status_label.setText("電極配置: ✗ ファイルなし")
            self.probe_status_label.setStyleSheet("color: red;")
    
    def _load_settings_from_file(self):
        """Load settings from a JSON file at an arbitrary path (not limited to condition dir)."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "設定ファイルを開く", "", "JSON (*.json);;All Files (*)"
        )
        if not file_path:
            return
        import json
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                self.loaded_settings = json.load(f)
            self.loaded_settings_path = Path(file_path)
            self._update_file_status()
            try:
                self.log_text.append(f"設定ファイルを読み込みました: {file_path}")
            except RuntimeError:
                pass
            QMessageBox.information(self, "読み込み完了", f"設定を読み込みました:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"設定ファイルの読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def _load_cells_from_file(self):
        """Load cells configuration from a JSON file at an arbitrary path."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "細胞配置ファイルを開く", "", "JSON (*.json);;All Files (*)"
        )
        if not file_path:
            return
        import json
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                self.loaded_cells_data = json.load(f)
            self.loaded_cells_path = Path(file_path)
            self._update_file_status()
            self._update_plots()
            try:
                self.log_text.append(f"細胞配置ファイルを読み込みました: {file_path}")
            except RuntimeError:
                pass
            QMessageBox.information(self, "読み込み完了", f"細胞配置を読み込みました:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"細胞配置ファイルの読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def _load_probe_from_file(self):
        """Load probe configuration from a JSON file at an arbitrary path."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "電極配置ファイルを開く", "", "JSON (*.json);;All Files (*)"
        )
        if not file_path:
            return
        import json
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                self.loaded_probe_data = json.load(f)
            self.loaded_probe_path = Path(file_path)
            self._update_file_status()
            self._update_plots()
            if hasattr(self, "plot_widget") and hasattr(self.plot_widget, "signal_tab") and self.plot_widget.signal_tab is not None:
                self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
            try:
                self.log_text.append(f"電極配置ファイルを読み込みました: {file_path}")
            except RuntimeError:
                pass
            QMessageBox.information(self, "読み込み完了", f"電極配置を読み込みました:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"電極配置ファイルの読み込みに失敗しました:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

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
            cond_path = self._get_condition_path()
            if cond_path:
                save_path = cond_path / "settings.json"
            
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
            cond_path = self._get_condition_path()
            if cond_path:
                cells_path = cond_path / "cells.json"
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
            cond_path = self._get_condition_path()
            if cond_path:
                probe_path = cond_path / "probe.json"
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
        
        condition_path = self._get_condition_path()
        if not condition_path:
            QMessageBox.warning(self, "警告", "条件ディレクトリを選択してください")
            return
        
        # Check required files exist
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
        self.progress_label.setText("条件細胞の生成 (準備中...)")
        self.progress_label.setVisible(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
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
        self.simulation_thread.progress_update.connect(self._on_progress_update)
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
        self.progress_label.setVisible(False)
        self.progress_label.setText("")
        self.progress_bar.setVisible(False)
        
        if success:
            self.statusBar().showMessage("シミュレーション完了")
            QMessageBox.information(self, "成功", message)
            # Load signal data for plotting
            self._load_signal_data()
            # Refresh combined plot so noise cells from cars dir are shown
            self._update_plots()
        else:
            self.statusBar().showMessage("シミュレーション失敗")
            QMessageBox.critical(self, "エラー", message)
    
    def _load_signal_data(self):
        """Load signal data after simulation completion."""
        if not hasattr(self, 'plot_widget') or not hasattr(self.plot_widget, 'signal_tab'):
            return
        
        if self.plot_widget.signal_tab is None:
            return
        
        condition_path = self._get_condition_path()
        if not condition_path:
            return
        
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # Find signal files in cars directory
            cars_dir = condition_path / "cars"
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
        finally:
            QApplication.restoreOverrideCursor()
    
    def _on_progress_update(self, operation_name: str, percent: int):
        """進捗を更新。各 tqdm 操作に固有のセグメントを割り当て、バーが逆戻りしないようにする。"""
        segment = self._tqdm_to_segment.get(operation_name)
        if segment is None:
            return
        segment_start, segment_span = segment
        overall = min(100, int(segment_start + segment_span * percent / 100))
        label = self._tqdm_to_label.get(operation_name, operation_name)
        self.progress_label.setText(f"{label} ({percent}%)")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(overall)
        self.progress_bar.setVisible(True)
        self.progress_label.setVisible(True)
    
    def _append_log(self, message: str):
        """Append message to log area. Progress bar lines are not sent here (handled by progress_update)."""
        self.log_text.append(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def closeEvent(self, event):
        """Save experiment directory when closing window."""
        if self.example_dir and Path(self.example_dir).exists():
            self._save_experiment_dir(self.example_dir)
        super().closeEvent(event)

    def _clear_log(self):
        """Clear log area."""
        self.log_text.clear()
    
    def _get_noise_cells_data_for_plot(self) -> Optional[dict]:
        """Load noise unit positions from cars dir if available. Returns dict with x, y, z lists or None."""
        condition_path = self._get_condition_path()
        if not condition_path:
            return None
        cars_dir = condition_path / "cars"
        noise_path = cars_dir / "noise_unit_positions.npy"
        if not noise_path.exists():
            return None
        try:
            import numpy as np
            pos = np.load(noise_path)
            if pos.size == 0 or pos.ndim != 2 or pos.shape[1] < 3:
                return None
            return {
                "x": pos[:, 0].tolist(),
                "y": pos[:, 1].tolist(),
                "z": pos[:, 2].tolist(),
            }
        except Exception:
            return None

    def _update_plots(self):
        """Update all plots with current data (3-panel, overlap coloring)."""
        if not hasattr(self, 'plot_widget') or not hasattr(self.plot_widget, 'update_all_plots'):
            return
        
        try:
            noise_cells = self._get_noise_cells_data_for_plot()
            cell_body_radius_um = None
            if self.loaded_settings:
                cell_body_radius_um = self.loaded_settings.get("cellSettings", {}).get("cell_body_radius_um", 7.5)
            self.plot_widget.update_all_plots(
                cells_data=self.loaded_cells_data,
                probe_data=self.loaded_probe_data,
                noise_cells_data=noise_cells,
                cell_body_radius_um=cell_body_radius_um,
                settings=self.loaded_settings,
            )
            # Update probe data in signal plot widget
            if hasattr(self.plot_widget, 'signal_tab') and self.plot_widget.signal_tab is not None:
                self.plot_widget.signal_tab.set_probe_data(self.loaded_probe_data)
        except Exception as e:
            # Silently fail if plot update fails
            pass

    def _on_plot_cells_edited(self, cells_data: dict):
        """Handle cell position edit from combined plot (click-to-edit)."""
        self.loaded_cells_data = cells_data
        self._update_plots()

    def _on_plot_probe_edited(self, probe_data: dict):
        """Handle electrode position edit from combined plot (click-to-edit)."""
        self.loaded_probe_data = probe_data
        self._update_plots()


def main():
    """Entry point for main window app (cars-gui command)."""
    if not PYQT_AVAILABLE:
        print("エラー: GUI 用の依存がインストールされていません")
        print("インストール方法: pip install cellactivityrecodingsimulator[gui]")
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
