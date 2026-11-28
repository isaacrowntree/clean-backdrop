#!/usr/bin/env python3
"""Clean Backdrop web UI: python app.py, then open http://localhost:5000.

The code lives in the clean_backdrop package (clean_backdrop/web.py); this file keeps
`python app.py` and `from app import shadow_lift, freq_separation, detect_floor` working.
Installed with uv/pip, the same UI is `clean-backdrop web`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clean_backdrop.web import *  # noqa: F401,F403,E402
from clean_backdrop.web import app, serve, state  # noqa: F401,E402
from clean_backdrop.core import detect_floor, freq_separation, shadow_lift  # noqa: F401,E402

if __name__ == '__main__':
    serve()
