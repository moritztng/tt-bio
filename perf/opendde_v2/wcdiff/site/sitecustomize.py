"""Loads probe.py into every interpreter the fair harness starts (folds run in spawned chip workers).
Chains the system sitecustomize this one shadows; only interpreters that carry tt-bio get the probe."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.remove(_here)
del sys.modules["sitecustomize"]
try:
    import sitecustomize  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, os.path.dirname(_here))
try:
    import tt_bio.protenix  # noqa: F401
except ImportError:
    pass
else:
    import probe  # noqa: F401
