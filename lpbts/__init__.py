"""LP-BTS: learning-guided planning for one-to-many mobile charging in
wireless rechargeable sensor networks.

The event-driven WRSN simulator lives in ``simulator/`` as top-level modules;
importing this package puts that directory on ``sys.path``.
"""
import os as _os
import sys as _sys

_SIMULATOR_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "simulator")
if _SIMULATOR_DIR not in _sys.path:
    _sys.path.insert(0, _SIMULATOR_DIR)

__version__ = "1.0.0"
