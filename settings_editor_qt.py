#!/usr/bin/env python3
"""Settings editor entry point using PyQt."""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

# Import the module directly
if __name__ == "__main__":
    from cellactivityrecodingsimulator.gui.settings_app_qt import main
    main()
