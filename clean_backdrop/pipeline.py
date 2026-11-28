"""One photo in, one cleaned photo out: what the CLI, batch.py and the /clean command share."""

import hashlib
import os
import time

import cv2
import numpy as np

from . import __version__, core, imageio
from .segment import MODEL_NAME

TOOL_ID = "clean-backdrop"
SUFFIX = "_clean"
PREVIEW_MAX_EDGE = 1600

DEFAULTS = {"lift": 70, "texture": 50, "floor": True}


def cache_dir():
    base = os.getenv("XDG_CACHE_HOME")
    if not base:
        if os.name == "nt":
            base = os.getenv("LOCALAPPDATA") or os.path.expanduser("~")
        elif os.uname().sysname == "Darwin":
            base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
        else:
            base = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "clean-backdrop")


class MaskCache:
    """birefnet masks by file content and device, so a preview after a slider move skips the
    model. PNG, so a cached mask is exactly the computed one. Keeps the newest 200."""

    KEEP = 200

    def __init__(self, folder=None):
        self.folder = folder or os.path.join(cache_dir(), "masks")

    def key(self, path, device):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        try:
            import rembg
            rv = getattr(rembg, "__version__", "")
        except Exception:
            rv = ""
        h.update(f"|{MODEL_NAME}|{device}|{rv}".encode())
        return h.hexdigest()[:40]

    def get(self, key):
        p = os.path.join(self.folder, key + ".png")
        if not os.path.exists(p):
            return None
        m = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if m is not None:
            try:
                os.utime(p)
            except OSError:
                pass
        return m

    def put(self, key, mask):
        try:
            os.makedirs(self.folder, exist_ok=True)
            ok, buf = cv2.imencode(".png", mask)
            if not ok:
                return
            tmp = os.path.join(self.folder, f".{key}.{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                f.write(buf.tobytes())
            os.replace(tmp, os.path.join(self.folder, key + ".png"))
            files = sorted(
                (os.path.join(self.folder, n) for n in os.listdir(self.folder) if n.endswith(".png")),
                key=lambda p: os.path.getmtime(p))
            for old in files[:-self.KEEP]:
                os.remove(old)
        except OSError:
            pass


def _prune(folder, keep):
    """Previews are throwaway: keep the newest few."""
    try:
        files = sorted((os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".jpg")),
                       key=os.path.getmtime)
        for old in files[:-keep]:
            os.remove(old)
    except OSError:
        pass


def strengths(params):
    p = dict(DEFAULTS)
    p.update(params or {})
    return p["lift"] / 100, p["texture"] / 100, bool(p["floor"])


def process(path, segmenter, params, out_dir=None, preview=False, progress=None,
            mask_cache=None, preview_dir=None):
    """Clean one file. Returns a result dict (output path, ms, floor row, device).

    progress(stage) is called as it goes. Raises imageio.Unreadable for files it can't read."""
    t0 = time.monotonic()
    p = dict(DEFAULTS)
    p.update(params or {})
    lift, texture, floor = strengths(p)

    def stage(s):
        if progress:
            progress(s)

    stage("reading")
    img = imageio.load(path)
    icc, exif, xmp = imageio.read_metadata(path)

    stage("segmenting")
    raw = None
    key = None
    if mask_cache is not None:
        key = mask_cache.key(path, segmenter.device)
        raw = mask_cache.get(key)
    if raw is None or raw.shape[:2] != img.shape[:2]:
        raw = segmenter.raw_mask(path)
        if mask_cache is not None:
            mask_cache.put(key, raw)
    if raw.shape[:2] != img.shape[:2]:
        raise imageio.Unreadable(
            f"the subject mask is {raw.shape[1]}x{raw.shape[0]} but the photo decodes as "
            f"{img.shape[1]}x{img.shape[0]} (unusual EXIF orientation?)")

    stage("cleaning")
    result, info = core.clean(img, raw, lift=lift, texture=texture, floor=floor)

    stage("writing")
    record = {"id": TOOL_ID, "version": __version__, "params": p}
    stamped = imageio.stamp_xmp(xmp, f"{TOOL_ID} {__version__}", record)
    src_abs = os.path.abspath(path)
    if preview:
        folder = preview_dir or os.path.join(cache_dir(), "previews")
        stem = os.path.splitext(os.path.basename(path))[0]
        small = imageio.resize_long_edge(result, PREVIEW_MAX_EDGE)
        tag = hashlib.sha1(f"{src_abs}|{sorted(p.items())}".encode()).hexdigest()[:10]
        hint = os.path.join(folder, f"{stem}{SUFFIX}-preview-{tag}.jpg")
        if os.path.exists(hint):
            os.remove(hint)
        out = imageio.write_new(
            hint, lambda t: imageio.encode_to(t, small, "jpg", icc=icc, exif=exif, xmp=stamped, jpeg_quality=92),
            "jpg", never=(src_abs,))
        _prune(folder, keep=50)
    else:
        hint = imageio.output_path(path, SUFFIX, out_dir)
        ext = os.path.splitext(path)[1].lstrip(".") or "jpg"
        out = imageio.write_new(
            hint, lambda t: imageio.encode_to(t, result, ext, icc=icc, exif=exif, xmp=stamped),
            ext, never=(src_abs,))

    h, w = img.shape[:2]
    return {
        "output": out,
        "ms": int((time.monotonic() - t0) * 1000),
        "width": w,
        "height": h,
        "floor_row": info["floor_row"],
        "device": segmenter.device,
    }
