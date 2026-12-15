"""Wastewatch v4: illegal-dumping detection and waste sorting (رصد المخلفات)."""
__version__ = "4.0.0"

# The algorithms (code + model files, one folder each) live in wastewatch/algorithms/, next to backend/.
import sys as _sys
from pathlib import Path as _Path
_V4_ROOT = str(_Path(__file__).resolve().parents[2])
if _V4_ROOT not in _sys.path:
    _sys.path.insert(0, _V4_ROOT)
