"""The package must produce the same pixels as the code it replaced (tests/legacy_reference.py,
verbatim from commit 8d57bbb) on the same inputs at the same settings.

- With stored masks (tests/data/masks/*.png: birefnet-portrait's masks of the fixtures, computed
  on the CPU), every route — core.clean, the CLI pipeline, batch.process_image — is compared bit
  for bit against the reference. Runs everywhere, no model needed.
- With the model downloaded, the whole thing including segmentation on the CPU is compared bit
  for bit, and the accelerated device (Core ML / CUDA) against the CPU within a stated tolerance.
"""

import os

import cv2
import numpy as np
import pytest
from PIL import Image

import legacy_reference as legacy
from clean_backdrop import batch, core, imageio, pipeline, segment

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MASKS = os.path.join(DATA, "masks")

FIXTURES = ["studio_seamless.jpg", "studio_floor.jpg", "studio_landscape.png", "studio_floor.tif",
            "astronaut.jpg", "astronaut.png"]

# (lift, texture, no_floor) as batch.py takes them: defaults, each technique alone, extremes.
SETTINGS = [(0.7, 0.5, False), (0.8, 0.0, False), (0.0, 0.6, False), (1.0, 1.0, False),
            (0.7, 0.5, True), (0.33, 0.17, False)]

needs_model = pytest.mark.skipif(segment.find_model() is None,
                                 reason="birefnet-portrait isn't downloaded (clean-backdrop prepare)")


def stored_mask(name):
    m = cv2.imread(os.path.join(MASKS, name + ".png"), cv2.IMREAD_UNCHANGED)
    assert m is not None, f"no stored mask for {name}: run tests/make_masks.py"
    return m


def pixels(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


class FixedMask:
    """Stands in for rembg.remove / the Segmenter with a stored mask."""

    def __init__(self, mask, device="cpu"):
        self.mask = mask
        self.device = device

    def remove(self, img, session=None, only_mask=False):
        assert only_mask
        return Image.fromarray(self.mask, mode="L")

    def raw_mask(self, path):
        return self.mask


def reference_output(tmp_path, name, mask, lift, tex, no_floor, monkeypatch):
    src = os.path.join(DATA, name)
    out = str(tmp_path / ("ref_" + name))
    fake = FixedMask(mask)
    monkeypatch.setattr(legacy, "remove", fake.remove)
    ok, _ = legacy.process_image(src, out, None, lift, tex, no_floor)
    assert ok
    return out


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("lift,tex,no_floor", SETTINGS)
def test_core_matches_reference_bit_for_bit(name, lift, tex, no_floor):
    img = cv2.imread(os.path.join(DATA, name))
    mask = stored_mask(name)
    # The reference steps, inline (batch.py's process_image between imread and save).
    sm = mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, k, iterations=3)
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    protected = cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    bg = (protected < 128).astype(np.uint8)
    h, w = img.shape[:2]
    fm = np.zeros((h, w), dtype=np.uint8) if no_floor else legacy.detect_floor(img, bg)[0]
    want = img.copy()
    if lift > 0:
        want = legacy.shadow_lift(want, bg, fm, sm, strength=lift)
    if tex > 0:
        want = legacy.freq_separation(want, bg, fm, sm, strength=tex)

    got, _ = core.clean(img, mask, lift=lift, texture=tex, floor=not no_floor)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("name", FIXTURES)
def test_decode_matches_cv2_imread(name):
    path = os.path.join(DATA, name)
    assert np.array_equal(imageio.load(path), cv2.imread(path))


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("lift,tex,no_floor", [SETTINGS[0], SETTINGS[1], SETTINGS[4]])
def test_cli_and_batch_files_match_reference(tmp_path, monkeypatch, name, lift, tex, no_floor):
    mask = stored_mask(name)
    ref = reference_output(tmp_path, name, mask, lift, tex, no_floor, monkeypatch)
    src = tmp_path / "in" / name
    src.parent.mkdir()
    src.write_bytes(open(os.path.join(DATA, name), "rb").read())

    # The CLI's pipeline
    params = {"lift": round(lift * 100), "texture": round(tex * 100), "floor": not no_floor}
    res = pipeline.process(str(src), FixedMask(mask), params)
    assert np.array_equal(pixels(res["output"]), pixels(ref))

    # batch.py
    fake = FixedMask(mask)
    monkeypatch.setattr(batch, "remove", fake.remove)
    out = str(tmp_path / ("batch_" + name))
    ok, _ = batch.process_image(str(src), out, None, lift, tex, no_floor)
    assert ok
    assert np.array_equal(pixels(out), pixels(ref))


@needs_model
@pytest.mark.model
@pytest.mark.parametrize("name", ["studio_seamless.jpg", "studio_floor.jpg", "astronaut.jpg"])
def test_whole_pipeline_on_cpu_matches_reference(tmp_path, name):
    from rembg import new_session
    session = new_session("birefnet-portrait", providers=["CPUExecutionProvider"])
    src = os.path.join(DATA, name)
    ref = str(tmp_path / ("ref_" + name))
    assert legacy.process_image(src, ref, session, 0.7, 0.5, False)[0]
    seg = segment.Segmenter("cpu")
    res = pipeline.process(src, seg, {}, out_dir=str(tmp_path))
    assert np.array_equal(pixels(res["output"]), pixels(ref))
    # and the stored mask is what birefnet gives today (else regenerate with make_masks.py)
    assert np.array_equal(seg.raw_mask(src), stored_mask(name))


# How far the accelerated route may move a pixel from the CPU route. The mask from Core ML (GPU,
# float32) differs from the CPU's by a level or two at soft edges; after the pipeline's 128
# thresholds that moves a few edge pixels. Measured on these fixtures; see README "Apple silicon".
MAX_EDGE_PIXELS_OVER_2 = 0.5  # percent of pixels differing by more than 2 levels
MAX_MEAN_ABS = 0.25


@needs_model
@pytest.mark.model
@pytest.mark.parametrize("name", ["studio_seamless.jpg", "studio_floor.jpg", "astronaut.jpg"])
def test_accelerated_device_close_to_cpu(name):
    devs, _ = segment.available()
    fast = next((d for d in ("cuda", "coreml") if d in devs), None)
    if fast is None:
        pytest.skip("no accelerated device here")
    src = os.path.join(DATA, name)
    img = imageio.load(src)
    cpu_mask = segment.Segmenter("cpu").raw_mask(src)
    fast_mask = segment.Segmenter(fast).raw_mask(src)
    a, _ = core.clean(img, cpu_mask)
    b, _ = core.clean(img, fast_mask)
    d = np.abs(a.astype(int) - b.astype(int))
    over = np.mean(d.max(axis=2) > 2) * 100
    assert over <= MAX_EDGE_PIXELS_OVER_2, f"{fast}: {over:.3f}% of pixels moved by more than 2 levels"
    assert d.mean() <= MAX_MEAN_ABS
