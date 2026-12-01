"""Loads step_probe.py into every interpreter step_probe.sh starts, including the fold worker `predict` spawns
(a patch made in the CLI parent never reaches it). Chains the system sitecustomize this one shadows."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.remove(_here)
del sys.modules["sitecustomize"]
try:
    import sitecustomize  # noqa: F401  the shadowed system hook
except ImportError:
    pass
sys.path.insert(0, os.path.dirname(_here))
try:
    import tt_bio.protenix  # noqa: F401  only interpreters that carry tt-bio get the probe
except ImportError:
    pass
else:
    import step_probe  # noqa: F401
