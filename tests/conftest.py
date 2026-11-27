"""
Pytest configuration for MediAlloc test suites.
Ensures src/ directory is accessible to imports prior to editable package installation.
"""

import sys
from pathlib import Path

# Add src to sys.path so medialloc package resolves cleanly
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
