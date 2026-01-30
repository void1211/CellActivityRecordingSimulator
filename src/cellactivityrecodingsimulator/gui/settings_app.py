"""Simple GUI application for settings widget only."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import json
import sys
import os

# Suppress Tk deprecation warning on macOS
os.environ['TK_SILENCE_DEPRECATION'] = '1'

from .settings_widget import SettingsWidget


class SettingsApp:
    """Simple application to test settings widget."""
    
    def __init__(self):
        """Initialize the application."""
        self.root = tk.Tk()
        self.root.title("設定エディタ - Cell Activity Recording Simulator")
        self.root.geometry("800x600")
        self.root.minsize(600, 400)
        
        # Configure root window
        self.root.configure(bg='white')
        
        # macOS specific: Bring window to front
        if sys.platform == "darwin":
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after_idle(self.root.attributes, "-topmost", False)
        
        # Menu bar
        self._create_menu()
        
        # Create main container with explicit background
        main_container = tk.Frame(self.root, bg='white')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Settings widget frame with explicit size
        settings_frame = tk.Frame(main_container, bg='white')
        settings_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Settings widget
        try:
            print("設定ウィジェットを初期化しています...")
            self.settings_widget = SettingsWidget(settings_frame)
            print("設定ウィジェットの初期化が完了しました")
            print(f"Notebook tabs: {self.settings_widget.notebook.tabs()}")
            print(f"Notebook size: {self.settings_widget.notebook.winfo_width()}x{self.settings_widget.notebook.winfo_height()}")
        except Exception as e:
            import traceback
            error_msg = f"設定ウィジェットの初期化に失敗しました: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            messagebox.showerror("エラー", error_msg)
            # Create a simple label to show error
            error_label = tk.Label(settings_frame, text=error_msg, foreground="red", wraplength=600, bg='white')
            error_label.pack(pady=20, padx=20)
            self.settings_widget = None
        
        # Button frame
        button_frame = tk.Frame(main_container, bg='white', height=50)
        button_frame.pack(fill=tk.X, side=tk.BOTTOM)
        button_frame.pack_propagate(False)
        
        ttk.Button(button_frame, text="設定を読み込む", command=self._load_settings).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="設定を保存", command=self._save_settings).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="設定を取得", command=self._get_settings).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="デフォルト設定", command=self._load_default).pack(side=tk.LEFT, padx=5)
        
        # Status bar
        self.status_var = tk.StringVar(value="準備完了")
        status_bar = ttk.Label(button_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
    
    def _create_menu(self):
        """Create menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="ファイル", menu=file_menu)
        file_menu.add_command(label="設定を読み込む", command=self._load_settings)
        file_menu.add_command(label="設定を保存", command=self._save_settings)
        file_menu.add_separator()
        file_menu.add_command(label="終了", command=self.root.quit)
        
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="編集", menu=edit_menu)
        edit_menu.add_command(label="デフォルト設定を読み込む", command=self._load_default)
    
    def _load_settings(self):
        """Load settings from file."""
        if self.settings_widget is None:
            messagebox.showerror("エラー", "設定ウィジェットが初期化されていません")
            return
        filename = filedialog.askopenfilename(
            title="設定ファイルを選択",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, "r") as f:
                    settings = json.load(f)
                self.settings_widget.load_settings(settings)
                self.status_var.set(f"設定を読み込みました: {Path(filename).name}")
                messagebox.showinfo("成功", "設定を読み込みました")
            except Exception as e:
                self.status_var.set(f"エラー: {str(e)}")
                messagebox.showerror("エラー", f"設定の読み込みに失敗しました:\n{str(e)}")
    
    def _save_settings(self):
        """Save settings to file."""
        if self.settings_widget is None:
            messagebox.showerror("エラー", "設定ウィジェットが初期化されていません")
            return
        filename = filedialog.asksaveasfilename(
            title="設定ファイルを保存",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                settings = self.settings_widget.get_settings()
                with open(filename, "w") as f:
                    json.dump(settings, f, indent=4, ensure_ascii=False)
                self.status_var.set(f"設定を保存しました: {Path(filename).name}")
                messagebox.showinfo("成功", "設定を保存しました")
            except Exception as e:
                self.status_var.set(f"エラー: {str(e)}")
                messagebox.showerror("エラー", f"設定の保存に失敗しました:\n{str(e)}")
    
    def _get_settings(self):
        """Get and display current settings."""
        if self.settings_widget is None:
            messagebox.showerror("エラー", "設定ウィジェットが初期化されていません")
            return
        try:
            settings = self.settings_widget.get_settings()
            # Show in a new window
            self._show_settings_window(settings)
        except Exception as e:
            messagebox.showerror("エラー", f"設定の取得に失敗しました:\n{str(e)}")
    
    def _show_settings_window(self, settings: dict):
        """Show settings in a new window."""
        window = tk.Toplevel(self.root)
        window.title("現在の設定")
        window.geometry("600x400")
        
        text_widget = tk.Text(window, wrap=tk.WORD)
        text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        text_widget.insert(tk.END, json.dumps(settings, indent=4, ensure_ascii=False))
        text_widget.config(state=tk.DISABLED)
        
        ttk.Button(window, text="閉じる", command=window.destroy).pack(pady=5)
    
    def _load_default(self):
        """Load default settings."""
        if self.settings_widget is None:
            messagebox.showerror("エラー", "設定ウィジェットが初期化されていません")
            return
        try:
            from ..settings.config import default_settings
            settings = default_settings()
            self.settings_widget.load_settings(settings)
            self.status_var.set("デフォルト設定を読み込みました")
            messagebox.showinfo("成功", "デフォルト設定を読み込みました")
        except Exception as e:
            self.status_var.set(f"エラー: {str(e)}")
            messagebox.showerror("エラー", f"デフォルト設定の読み込みに失敗しました:\n{str(e)}")
    
    def run(self):
        """Start the application."""
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.root.mainloop()


def main():
    """Entry point for settings app."""
    try:
        print("設定エディタを起動しています...")
        app = SettingsApp()
        print("設定エディタウィンドウを表示しています...")
        app.run()
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
