"""Main GUI application for the simulator."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
import threading
import logging
import sys
from typing import Optional

# 循環インポートを避けるため、必要になったときにインポート
# from ..core.simulator import Simulator
# from ..core.cli import find_conditions


class TextHandler(logging.Handler):
    """Logging handler that outputs to a Tkinter text widget."""
    
    def __init__(self, text_widget: tk.Text):
        super().__init__()
        self.text_widget = text_widget
        
    def emit(self, record):
        msg = self.format(record)
        
        def append():
            self.text_widget.insert(tk.END, msg + '\n')
            self.text_widget.see(tk.END)
        
        self.text_widget.after(0, append)


class SimulatorGUI:
    """Main GUI application class."""
    
    def __init__(self, root: Optional[tk.Tk] = None):
        """Initialize the GUI application.
        
        Args:
            root: Tkinter root window (creates new if None)
        """
        try:
            self.root = root or tk.Tk()
            self.root.title("Cell Activity Recording Simulator")
            self.root.geometry("1000x700")
            
            # macOS specific: Bring window to front
            if sys.platform == "darwin":
                self.root.lift()
                self.root.attributes("-topmost", True)
                self.root.after_idle(self.root.attributes, "-topmost", False)
            
            # Variables
            self.example_dir = tk.StringVar()
            self.conditions_pattern = tk.StringVar(value="condition*")
            self.test_mode = tk.BooleanVar(value=False)
            self.plot_enabled = tk.BooleanVar(value=False)
            self.debug_mode = tk.BooleanVar(value=False)
            
            # Simulation state
            self.is_running = False
            self.simulator_thread: Optional[threading.Thread] = None
            
            self._setup_ui()
            self._setup_logging()
            
            # Ensure window is visible
            self.root.deiconify()
            self.root.update_idletasks()
            self.root.update()
            
        except Exception as e:
            print(f"GUI初期化エラー: {e}")
            import traceback
            traceback.print_exc()
            if hasattr(self, 'root'):
                try:
                    self.root.destroy()
                except:
                    pass
            raise
        
    def _setup_ui(self):
        """Set up the user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="Cell Activity Recording Simulator v2.0",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Settings frame
        settings_frame = ttk.LabelFrame(main_frame, text="設定", padding="10")
        settings_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)
        
        # Example directory
        ttk.Label(settings_frame, text="実験ディレクトリ:").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 10), pady=5
        )
        example_entry = ttk.Entry(settings_frame, textvariable=self.example_dir, width=50)
        example_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10), pady=5)
        ttk.Button(
            settings_frame,
            text="参照",
            command=self._browse_example_dir
        ).grid(row=0, column=2, pady=5)
        
        # Conditions pattern
        ttk.Label(settings_frame, text="条件パターン:").grid(
            row=1, column=0, sticky=tk.W, padx=(0, 10), pady=5
        )
        ttk.Entry(settings_frame, textvariable=self.conditions_pattern, width=50).grid(
            row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 10), pady=5
        )
        ttk.Label(settings_frame, text="(例: condition*)").grid(
            row=1, column=2, sticky=tk.W, pady=5
        )
        
        # Options frame
        options_frame = ttk.LabelFrame(main_frame, text="オプション", padding="10")
        options_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Checkbutton(
            options_frame,
            text="テストモード",
            variable=self.test_mode
        ).grid(row=0, column=0, sticky=tk.W, padx=10, pady=5)
        
        ttk.Checkbutton(
            options_frame,
            text="プロット表示",
            variable=self.plot_enabled
        ).grid(row=0, column=1, sticky=tk.W, padx=10, pady=5)
        
        ttk.Checkbutton(
            options_frame,
            text="デバッグモード",
            variable=self.debug_mode
        ).grid(row=0, column=2, sticky=tk.W, padx=10, pady=5)
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=(0, 10))
        
        self.run_button = ttk.Button(
            button_frame,
            text="実行",
            command=self._run_simulation,
            style="Accent.TButton"
        )
        self.run_button.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame,
            text="停止",
            command=self._stop_simulation
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame,
            text="クリア",
            command=self._clear_log
        ).pack(side=tk.LEFT, padx=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            main_frame,
            mode='indeterminate'
        )
        self.progress.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Log frame
        log_frame = ttk.LabelFrame(main_frame, text="ログ", padding="10")
        log_frame.grid(row=5, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)
        
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=20,
            width=100,
            wrap=tk.WORD
        )
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status bar
        self.status_var = tk.StringVar(value="準備完了")
        status_bar = ttk.Label(
            main_frame,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        status_bar.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E))
        
    def _setup_logging(self):
        """Set up logging to the GUI text widget."""
        # Remove default handlers
        root_logger = logging.getLogger()
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Add text handler
        text_handler = TextHandler(self.log_text)
        text_handler.setFormatter(
            logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
        )
        root_logger.addHandler(text_handler)
        root_logger.setLevel(logging.INFO)
        
    def _browse_example_dir(self):
        """Browse for example directory."""
        directory = filedialog.askdirectory(
            title="実験ディレクトリを選択",
            initialdir=str(Path.cwd())
        )
        if directory:
            self.example_dir.set(directory)
            
    def _clear_log(self):
        """Clear the log text widget."""
        self.log_text.delete(1.0, tk.END)
        
    def _run_simulation(self):
        """Run the simulation in a separate thread."""
        if self.is_running:
            messagebox.showwarning("警告", "シミュレーションは既に実行中です")
            return
        
        # Validate inputs
        if not self.test_mode.get() and not self.example_dir.get():
            messagebox.showerror("エラー", "実験ディレクトリを指定するか、テストモードを有効にしてください")
            return
        
        # Disable run button and start progress
        self.run_button.config(state=tk.DISABLED)
        self.progress.start()
        self.is_running = True
        self.status_var.set("実行中...")
        
        # Run in separate thread
        self.simulator_thread = threading.Thread(
            target=self._simulation_worker,
            daemon=True
        )
        self.simulator_thread.start()
        
    def _simulation_worker(self):
        """Worker function to run simulation in background thread."""
        try:
            from ..core.cli import main as cli_main
            import argparse
            
            # Prepare arguments
            args = argparse.Namespace(
                example_dir=self.example_dir.get() if not self.test_mode.get() else None,
                conditions=self.conditions_pattern.get(),
                plot=self.plot_enabled.get(),
                test=self.test_mode.get(),
                debug=self.debug_mode.get()
            )
            
            project_root = Path(__file__).parent.parent.parent.parent
            
            # Run simulation
            cli_main(project_root, args)
            
            # Update UI on completion
            self.root.after(0, self._simulation_complete, True, "シミュレーションが正常に完了しました")
            
        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            logging.error(error_msg, exc_info=True)
            self.root.after(0, self._simulation_complete, False, error_msg)
            
    def _simulation_complete(self, success: bool, message: str):
        """Handle simulation completion."""
        self.is_running = False
        self.run_button.config(state=tk.NORMAL)
        self.progress.stop()
        
        if success:
            self.status_var.set("完了")
            messagebox.showinfo("完了", message)
        else:
            self.status_var.set("エラー")
            messagebox.showerror("エラー", message)
            
    def _stop_simulation(self):
        """Stop the simulation (placeholder - actual implementation would require signal handling)."""
        if self.is_running:
            response = messagebox.askyesno(
                "確認",
                "シミュレーションを停止しますか？\n（現在の処理は完了するまで続行されます）"
            )
            if response:
                # Note: Actual stopping would require more sophisticated thread management
                self.status_var.set("停止要求中...")
                logging.warning("停止要求が送信されました")
                
    def run(self):
        """Start the GUI application."""
        try:
            # Ensure window is visible before starting mainloop
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            self.root.mainloop()
        except Exception as e:
            print(f"GUI実行エラー: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Entry point for GUI application."""
    app = SimulatorGUI()
    app.run()


if __name__ == "__main__":
    main()
