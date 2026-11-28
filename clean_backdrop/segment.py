"""Subject segmentation with birefnet-portrait (rembg on ONNX Runtime), and which hardware runs it.

Devices, picked automatically (CLEAN_BACKDROP_DEVICE=cuda|coreml|cpu forces one):
- cuda:   NVIDIA GPU through onnxruntime-gpu (Windows/Linux). Without cuDNN it falls back to CPU.
- cpu:    everywhere; on Apple silicon this is the Mac route (ONNX Runtime's CPU kernels use NEON).
- coreml: ONNX Runtime's Core ML execution provider. Measured on Apple silicon with ONNX Runtime 1.32
          (README "Apple silicon"): the ML Program format fails to compile birefnet-portrait after
          ~15 minutes ("Conv: Required param 'pad' is missing"), and the NeuralNetwork format compiles in
          ~1 minute but runs 3-40x slower than the CPU (most of the graph falls back, with copies in
          between). Its masks match the CPU's to within 4 levels. So it is never picked automatically and
          not listed as available; CLEAN_BACKDROP_DEVICE=coreml tries it.

The model file lives where rembg keeps it (REMBG_HOME / U2NET_HOME / ~/.rembg), so a copy rembg
downloaded before is reused, and one downloaded here is what rembg finds.
"""

import hashlib
import os
import shutil
import sys
import urllib.request

MODEL_NAME = "birefnet-portrait"
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx"
MODEL_MD5 = "c3a64a6abf20250d090cd055f12a3b67"
MODEL_BYTES = 972_666_916

DEVICES = ["cuda", "coreml", "cpu"]


# ── Where the model lives (mirrors rembg.sessions.base without importing rembg, which is slow) ──

def _legacy_home():
    return os.path.expanduser(
        os.getenv("U2NET_HOME", os.path.join(os.getenv("XDG_DATA_HOME", "~"), ".u2net")))


def _rembg_home():
    if os.getenv("U2NET_HOME"):
        return _legacy_home()
    xdg = os.getenv("XDG_DATA_HOME")
    default = os.path.join(xdg, "rembg") if xdg else os.path.join("~", ".rembg")
    return os.path.expanduser(os.getenv("REMBG_HOME", default))


def model_target():
    """Where a fresh download goes."""
    return os.path.join(_rembg_home(), "models", MODEL_NAME, f"{MODEL_NAME}.onnx")


def find_model():
    """The model file if it is already on disk, else None."""
    for p in (model_target(), os.path.join(_legacy_home(), f"{MODEL_NAME}.onnx")):
        if os.path.exists(p):
            return p
    return None


class DownloadError(Exception):
    pass


def download_model(progress=None, should_stop=None):
    """Download the model with progress(bytes, total) callbacks; checked against its MD5.

    Written to a .part file and renamed into place, so an interrupted download leaves nothing
    that looks like a model. CLEAN_BACKDROP_MODEL_URL / _MD5 override the source (tests)."""
    found = find_model()
    if found:
        return found
    url = os.getenv("CLEAN_BACKDROP_MODEL_URL", MODEL_URL)
    want = os.getenv("CLEAN_BACKDROP_MODEL_MD5", MODEL_MD5)
    target = model_target()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = target + ".part"
    md5 = hashlib.md5()
    done = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "clean-backdrop"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0) or None
            if progress:
                progress(0, total)
            while True:
                if should_stop:
                    should_stop()
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                md5.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
            f.flush()
            os.fsync(f.fileno())
        if md5.hexdigest() != want:
            raise DownloadError(f"the downloaded model's checksum is wrong ({md5.hexdigest()}, expected {want})")
        os.replace(part, target)
        return target
    except DownloadError:
        _remove(part)
        raise
    except OSError as e:
        _remove(part)
        raise DownloadError(f"couldn't download {MODEL_NAME} from {url}: {e}") from e
    except BaseException:
        _remove(part)
        raise


def _remove(p):
    try:
        os.remove(p)
    except OSError:
        pass


# ── Hardware ──

def _ort_providers():
    try:
        import onnxruntime as ort
    except Exception:
        return None
    try:
        return ort.get_available_providers()
    except Exception:
        return []


def _nvidia_present():
    if shutil.which("nvidia-smi"):
        return True
    if sys.platform.startswith("linux") and os.path.exists("/proc/driver/nvidia/version"):
        return True
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        return os.path.exists(os.path.join(root, "System32", "nvcuda.dll"))
    return False


def available():
    """(devices usable here now, a note when something's missing). Cheap: no model loading."""
    provs = _ort_providers()
    if provs is None:
        return [], "ONNX Runtime isn't installed: reinstall clean-backdrop (pip install onnxruntime)."
    devs = []
    note = ""
    if "CUDAExecutionProvider" in provs:
        if _nvidia_present():
            devs.append("cuda")
        else:
            note = "No NVIDIA GPU found: segmentation runs on the CPU."
    if (sys.platform == "darwin" and "CoreMLExecutionProvider" in provs
            and os.getenv("CLEAN_BACKDROP_DEVICE", "").strip().lower() == "coreml"):
        devs.append("coreml")  # only on request: slower than the CPU for this model (see above)
    if "CPUExecutionProvider" in provs:
        devs.append("cpu")
    if sys.platform == "darwin" and not note:
        note = "On a Mac segmentation runs on the CPU (about 10 s a photo on Apple silicon); Core ML is slower for this model."
    return devs, note


def pick_device():
    """The device a run uses: CLEAN_BACKDROP_DEVICE if usable, else the fastest available."""
    devs, _ = available()
    want = os.getenv("CLEAN_BACKDROP_DEVICE", "").strip().lower()
    if want and want != "auto":
        return want if want in devs else None
    for d in DEVICES:
        if d in devs:
            return d
    return None


def coreml_cache_dir():
    base = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), "Library", "Caches")
    return os.path.join(base, "clean-backdrop", "coreml")


def ort_providers(device):
    if device == "cuda":
        try:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()  # CUDA/cuDNN from the [cuda] extra's nvidia-* packages, if installed
        except Exception:
            pass
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "coreml":
        os.makedirs(coreml_cache_dir(), exist_ok=True)
        return [
            ("CoreMLExecutionProvider", {
                # NeuralNetwork format on CPU+GPU: compiles (ML Program doesn't, for this model) and its
                # masks are within 4 levels of the CPU's; slower than the CPU though (module docstring).
                "ModelFormat": "NeuralNetwork",
                "MLComputeUnits": "CPUAndGPU",
                "ModelCacheDirectory": coreml_cache_dir(),
            }),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


class Segmenter:
    """birefnet-portrait on one device; the session loads on first use."""

    def __init__(self, device):
        self.device = device
        self._session = None

    def session(self):
        if self._session is None:
            from rembg import new_session
            self._session = new_session(MODEL_NAME, providers=ort_providers(self.device))
        return self._session

    def active_providers(self):
        if self._session is None:
            return []
        try:
            return list(self._session.inner_session.get_providers())
        except Exception:
            return []

    def raw_mask(self, path):
        """birefnet's mask for the file at path, exactly as batch.py computes it."""
        if stub_active():
            return _stub_mask(path)
        import numpy as np
        from PIL import Image
        from rembg import remove
        pil_img = Image.open(path).convert("RGB")
        return np.array(remove(pil_img, session=self.session(), only_mask=True))



# ── Test hook ──
# CLEAN_BACKDROP_TEST_MASK=ellipse[:<ms>] replaces birefnet with a centred ellipse (after waiting
# <ms>), so contract tests and front ends' conformance tests run without the 973 MB model.
# Never set it for real work.

def stub_active():
    return bool(os.getenv("CLEAN_BACKDROP_TEST_MASK"))


def _stub_mask(path):
    import time

    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    spec = os.getenv("CLEAN_BACKDROP_TEST_MASK", "")
    _, _, ms = spec.partition(":")
    if ms.strip().isdigit():
        end = time.monotonic() + int(ms) / 1000
        while time.monotonic() < end:  # short sleeps so a cancel signal lands promptly
            time.sleep(0.02)
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, int(h * 0.55)), (max(w // 6, 1), max(h // 3, 1)), 0, 0, 360, 255, -1)
    return m
