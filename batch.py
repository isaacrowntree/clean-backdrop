#!/usr/bin/env python3
"""Clean Backdrop batch processor: python batch.py /path/to/folder [--lift 70 --texture 50 ...]

The code lives in clean_backdrop/batch.py; installed with uv/pip it is `clean-backdrop batch`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clean_backdrop.batch import main, process_image, to_wsl_path  # noqa: F401,E402

if __name__ == "__main__":
    main()
