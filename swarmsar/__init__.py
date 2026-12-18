"""SwarmSAR: multi-UAV search and rescue with audio-visual detection in AirSim."""

import sys as _sys

# Several modules log with symbols such as →, ≈ or emoji. On a Windows console
# using a legacy code page (cp1252) printing those raises UnicodeEncodeError and
# would crash a run mid-episode. Replace unencodable characters instead.
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):  # not a TextIOWrapper (e.g. captured by pytest)
        pass

__version__ = "0.1.0"
