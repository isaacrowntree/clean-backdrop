#!/usr/bin/env python3
"""Store birefnet-portrait's CPU masks of the fixtures (tests/data/masks/<name>.png) for the
model-free regression tests. Needs the model: clean-backdrop prepare."""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clean_backdrop import segment  # noqa: E402

from test_regression import DATA, FIXTURES, MASKS  # noqa: E402

os.makedirs(MASKS, exist_ok=True)
seg = segment.Segmenter("cpu")
for name in FIXTURES:
    m = seg.raw_mask(os.path.join(DATA, name))
    cv2.imwrite(os.path.join(MASKS, name + ".png"), m)
    print(name, m.shape)
