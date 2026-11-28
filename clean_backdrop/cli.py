"""The `clean-backdrop` command: tool contract v1 (describe / run / prepare) plus web and batch.

Contract: https://github.com/isaacrowntree/siftshot/blob/main/docs/tools/contract.md
stdout carries only JSON lines under --json; everything for humans goes to stderr.

Exit codes: 0 all inputs done; 1 some failed; 2 bad arguments or params; 3 can't run on this
machine (no usable hardware, or the model can't be downloaded); 130 cancelled.
"""

import argparse
import json
import os
import signal
import sys

from . import __version__, segment
from .pipeline import DEFAULTS, PREVIEW_MAX_EDGE, SUFFIX, TOOL_ID

CONTRACT = 1

EXIT_OK, EXIT_SOME_FAILED, EXIT_BAD_ARGS, EXIT_CANT_RUN, EXIT_CANCELLED = 0, 1, 2, 3, 130

PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "lift": {
            "type": "integer", "title": "Shadow lift", "minimum": 0, "maximum": 100,
            "default": DEFAULTS["lift"], "unit": "%",
            "description": "Blends cast shadows toward the clean wall colour, keeping the wall's natural gradient.",
        },
        "texture": {
            "type": "integer", "title": "Texture smoothing", "minimum": 0, "maximum": 100,
            "default": DEFAULTS["texture"], "unit": "%",
            "description": "Frequency separation: smooths marks, scuffs and paper texture, keeps the lighting.",
        },
        "floor": {
            "type": "boolean", "title": "Keep real floors", "default": DEFAULTS["floor"],
            "description": "Detects a real floor (wood, tile) and leaves it alone. Off treats everything as backdrop.",
        },
    },
    "additionalProperties": False,
    "x-order": ["lift", "texture", "floor"],
}

PRESETS = [
    {"name": "Default", "params": {"lift": 70, "texture": 50, "floor": True}},
    {"name": "Shadows only", "params": {"lift": 80, "texture": 0, "floor": True}},
    {"name": "Strong", "params": {"lift": 100, "texture": 60, "floor": True}},
    {"name": "Seamless paper", "params": {"lift": 80, "texture": 60, "floor": False}},
]


class Cancelled(BaseException):
    pass


class Events:
    """JSON lines on stdout, flushed per line; a cancel signal never cuts a line in half."""

    def __init__(self, json_mode):
        self.json = json_mode
        self.writing = False
        self.cancel_requested = False

    def emit(self, **ev):
        if not self.json:
            return
        self.writing = True
        try:
            sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        finally:
            self.writing = False
        if self.cancel_requested:
            raise Cancelled()

    def say(self, msg):
        print(msg, file=sys.stderr, flush=True)

    def install_cancel(self):
        def handler(signum, frame):
            self.cancel_requested = True
            if not self.writing:
                raise Cancelled()
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):  # SIGBREAK = Ctrl-Break on Windows
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    def check(self):
        if self.cancel_requested:
            raise Cancelled()


# ── describe ──

def describe():
    devs, note = segment.available()
    present = segment.find_model() is not None
    return {
        "contract": CONTRACT,
        "id": TOOL_ID,
        "name": "Clean backdrop",
        "version": __version__,
        "summary": "Removes shadows, seams and marks from studio backdrops while keeping the subject.",
        "homepage": "https://github.com/isaacrowntree/clean-backdrop",
        "licence": "MIT",
        "inputs": {"kinds": ["photo"], "formats": ["jpg", "jpeg", "png", "tif", "tiff"], "min": 1, "max": None},
        "outputs": {"kind": "photo", "suffix": SUFFIX, "format": "same"},
        "params": PARAMS_SCHEMA,
        "presets": PRESETS,
        "preview": {"supported": True, "max_edge": PREVIEW_MAX_EDGE, "format": "jpg"},
        "hardware": {
            "uses": ["cuda", "cpu"],
            "available": devs,
            "selected": segment.pick_device(),
            "note": note if devs else (note or "No ONNX Runtime device is usable on this machine."),
        },
        "models": [{"name": segment.MODEL_NAME, "bytes": segment.MODEL_BYTES, "present": present}],
    }


# ── params ──

class BadParams(Exception):
    pass


def load_params(path):
    if not path:
        return dict(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as f:
            given = json.load(f)
    except OSError as e:
        raise BadParams(f"can't read the params file: {e}") from e
    except ValueError as e:
        raise BadParams(f"the params file isn't JSON: {e}") from e
    return validate_params(given)


def validate_params(given):
    if not isinstance(given, dict):
        raise BadParams("params must be a JSON object")
    props = PARAMS_SCHEMA["properties"]
    out = dict(DEFAULTS)
    for k, v in given.items():
        if k not in props:
            raise BadParams(f"unknown parameter '{k}' (known: {', '.join(props)})")
        spec = props[k]
        if spec["type"] == "boolean":
            if not isinstance(v, bool):
                raise BadParams(f"'{k}' must be true or false")
        elif spec["type"] == "integer":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
                raise BadParams(f"'{k}' must be a whole number")
            v = int(v)
            if not spec["minimum"] <= v <= spec["maximum"]:
                raise BadParams(f"'{k}' must be between {spec['minimum']} and {spec['maximum']}")
        out[k] = v
    return out


# ── run ──

def run(args):
    ev = Events(args.json)
    ev.install_cancel()
    try:
        params = load_params(args.params)
    except BadParams as e:
        ev.emit(event="error", message=str(e), code="bad_params")
        ev.say(f"clean-backdrop: {e}")
        return EXIT_BAD_ARGS
    if args.out and os.path.exists(args.out) and not os.path.isdir(args.out):
        ev.emit(event="error", message=f"--out is not a folder: {args.out}", code="bad_args")
        return EXIT_BAD_ARGS

    inputs = args.inputs
    ok = failed = 0
    try:
        device = segment.pick_device()
        ev.emit(event="start", total=len(inputs), device=device)
        if device is None:
            _, note = segment.available()
            msg = note or "no ONNX Runtime device is usable on this machine"
            for p in inputs:
                ev.emit(event="error", input=os.path.abspath(p), message=msg, code="no_hardware")
            ev.emit(event="end", ok=0, failed=len(inputs))
            ev.say(f"clean-backdrop: {msg}")
            return EXIT_CANT_RUN

        from . import imageio, pipeline
        segmenter = segment.Segmenter(device)
        cache = None if os.getenv("CLEAN_BACKDROP_NO_MASK_CACHE") else pipeline.MaskCache()
        model_ready = False

        for i, path in enumerate(inputs):
            ap = os.path.abspath(path)

            def progress(stage, ap=ap, i=i):
                ev.check()
                ev.emit(event="progress", input=ap, done=i, total=len(inputs), stage=stage)

            if not os.path.isfile(path):
                ev.emit(event="error", input=ap, message="file not found", code="not_found")
                failed += 1
                continue
            if not model_ready and segment.find_model() is None and not segment.stub_active():
                try:
                    _download(ev, ap, i, len(inputs))
                except segment.DownloadError as e:
                    for rest in inputs[i:]:
                        ev.emit(event="error", input=os.path.abspath(rest), message=str(e), code="model_unavailable")
                    ev.emit(event="end", ok=ok, failed=failed + len(inputs) - i)
                    ev.say(f"clean-backdrop: {e}")
                    return EXIT_CANT_RUN
            model_ready = True
            try:
                res = pipeline.process(path, segmenter, params, out_dir=args.out, preview=args.preview,
                                       progress=progress, mask_cache=cache)
            except imageio.Unreadable as e:
                ev.emit(event="error", input=ap, message=str(e), code="unsupported")
                ev.say(f"{path}: {e}")
                failed += 1
                continue
            except (Cancelled, KeyboardInterrupt):
                raise
            except Exception as e:  # one bad file never stops the rest
                ev.emit(event="error", input=ap, message=f"{type(e).__name__}: {e}", code="failed")
                ev.say(f"{path}: {type(e).__name__}: {e}")
                failed += 1
                continue
            ok += 1
            ev.emit(event="result", input=ap, preview=bool(args.preview), **res)
            if not args.json:
                print(res["output"], flush=True)
        ev.emit(event="end", ok=ok, failed=failed)
        return EXIT_OK if failed == 0 else EXIT_SOME_FAILED
    except (Cancelled, KeyboardInterrupt):
        ev.cancel_requested = False
        _ignore_signals()
        ev.emit(event="end", ok=ok, failed=failed, cancelled=True)
        ev.say("clean-backdrop: cancelled")
        return EXIT_CANCELLED


def _ignore_signals():
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass


def _download(ev, ap, i, total):
    last = [-1]

    def progress(done, size):
        step = done >> 23  # an event per 8 MB
        if step != last[0] or done == size:
            last[0] = step
            ev.emit(event="progress", input=ap, done=i, total=total, stage="downloading",
                    bytes=done, total_bytes=size or segment.MODEL_BYTES)

    ev.say(f"Downloading {segment.MODEL_NAME} (~{segment.MODEL_BYTES // 1_000_000} MB)…")
    segment.download_model(progress, ev.check)


# ── prepare ──

def prepare(args):
    ev = Events(args.json)
    ev.install_cancel()
    try:
        device = segment.pick_device()
        ev.emit(event="start", total=1, device=device)
        last = [-1]

        def progress(done, size):
            step = done >> 23
            if step != last[0] or done == size:
                last[0] = step
                ev.emit(event="progress", stage="downloading", bytes=done,
                        total_bytes=size or segment.MODEL_BYTES, model=segment.MODEL_NAME)

        if segment.find_model() is None:
            ev.say(f"Downloading {segment.MODEL_NAME} (~{segment.MODEL_BYTES // 1_000_000} MB)…")
            try:
                segment.download_model(progress, ev.check)
            except segment.DownloadError as e:
                ev.emit(event="error", message=str(e), code="model_unavailable")
                ev.emit(event="end", ok=0, failed=1)
                ev.say(f"clean-backdrop: {e}")
                return EXIT_CANT_RUN
        size = os.path.getsize(segment.find_model())
        ev.emit(event="progress", stage="downloading", bytes=size, total_bytes=size, model=segment.MODEL_NAME)
        if device is None:
            ev.emit(event="error", message="no ONNX Runtime device is usable on this machine", code="no_hardware")
            ev.emit(event="end", ok=0, failed=1)
            return EXIT_CANT_RUN
        if device != "cpu" and not args.no_warm:
            # Core ML compiles the model once (minutes) and caches it; do that now, not on the first photo.
            ev.emit(event="progress", stage="compiling", device=device)
            segment.Segmenter(device).session()
        ev.emit(event="end", ok=1, failed=0)
        return EXIT_OK
    except (Cancelled, KeyboardInterrupt):
        _ignore_signals()
        ev.cancel_requested = False
        ev.emit(event="end", ok=0, failed=0, cancelled=True)
        return EXIT_CANCELLED


# ── entry ──

class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 2 like argparse, but also as a JSON event under --json
        if "--json" in sys.argv:
            sys.stdout.write(json.dumps({"event": "error", "message": message, "code": "bad_args"}) + "\n")
        super().error(message)


def build_parser():
    p = _Parser(prog="clean-backdrop", description="Clean studio backdrops: shadow lift + texture smoothing.")
    p.add_argument("--version", action="version", version=f"clean-backdrop {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    d = sub.add_parser("describe", help="what this tool takes and does, as JSON (tool contract v1)")
    d.add_argument("--json", action="store_true", help="JSON output (the only format)")

    r = sub.add_parser("run", help="clean photos; outputs are new files next to the inputs")
    r.add_argument("--json", action="store_true", help="JSON lines on stdout")
    r.add_argument("--params", metavar="FILE", help="JSON object of parameters (missing keys take defaults)")
    r.add_argument("--preview", action="store_true",
                   help=f"write a small JPEG (long edge {PREVIEW_MAX_EDGE}) to a temporary folder instead")
    r.add_argument("--out", metavar="DIR", help="write outputs into this folder")
    r.add_argument("inputs", nargs="+", metavar="INPUT")

    pr = sub.add_parser("prepare", help="download the model ahead of the first run")
    pr.add_argument("--json", action="store_true")
    pr.add_argument("--no-warm", action="store_true", help="don't compile the model for Core ML/CUDA")

    w = sub.add_parser("web", help="the local web UI (same as python app.py)")
    w.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only; the UI reads local files, so never expose it)")
    w.add_argument("--port", type=int, default=5000)

    sub.add_parser("batch", help="the batch script (same as python batch.py)", add_help=False)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "batch":
        from . import batch
        sys.argv = ["clean-backdrop batch"] + argv[1:]
        return batch.main()
    args = build_parser().parse_args(argv)
    if args.cmd == "describe":
        sys.stdout.write(json.dumps(describe(), indent=2) + "\n")
        return EXIT_OK
    if args.cmd == "run":
        return run(args)
    if args.cmd == "prepare":
        return prepare(args)
    if args.cmd == "web":
        from . import web
        web.serve(args.host, args.port)
        return EXIT_OK
    return EXIT_BAD_ARGS


def entry():
    sys.exit(main())


if __name__ == "__main__":
    entry()
