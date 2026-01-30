#!/usr/bin/env python3
"""GUI entry point using PyQt5."""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from cellactivityrecodingsimulator.gui.main_window_qt import main

if __name__ == "__main__":
    main()
