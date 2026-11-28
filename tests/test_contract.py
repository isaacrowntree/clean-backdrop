"""Tool contract v1 (siftshot docs/tools/contract.md): describe, run, prepare, exit codes, cancel,
outputs never over inputs, no partial files, metadata copied and stamped.

The CLI runs as a real subprocess. Segmentation is replaced by CLEAN_BACKDROP_TEST_MASK (a centred
ellipse), so none of this needs the 973 MB model; test_regression.py covers the real pixels.
"""

import hashlib
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest
from PIL import Image

from clean_backdrop import imageio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")


CACHE = None


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    """Previews and masks go to a temp cache, never the user's."""
    global CACHE
    CACHE = str(tmp_path / "cache")
    monkeypatch.setenv("XDG_CACHE_HOME", CACHE)


def cli(*args, env=None, timeout=120):
    e = dict(os.environ)
    e.update({"CLEAN_BACKDROP_TEST_MASK": "ellipse", "CLEAN_BACKDROP_NO_MASK_CACHE": "1"})
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "clean_backdrop.cli", *args], cwd=ROOT, env=e,
                          capture_output=True, text=True, timeout=timeout)


def events(stdout):
    lines = [l for l in stdout.splitlines() if l.strip()]
    return [json.loads(l) for l in lines]  # every stdout line must be JSON


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.fixture
def shoot(tmp_path):
    d = tmp_path / "shoot"
    d.mkdir()
    for n in ["studio_seamless.jpg", "studio_floor.tif", "studio_landscape.png", "not_a_photo.jpg"]:
        shutil.copy(os.path.join(DATA, n), d / n)
    return d


# ── describe ──

def test_describe_is_fast_offline_json():
    t = time.monotonic()
    r = cli("describe", "--json", env={"CLEAN_BACKDROP_TEST_MASK": ""})
    took = time.monotonic() - t
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert took < 3.0  # contract: under a second; generous for a cold CI interpreter
    assert d["contract"] == 1 and d["id"] == "clean-backdrop"
    for k in ["name", "version", "summary", "inputs", "outputs", "params", "presets", "preview", "hardware", "models"]:
        assert k in d
    props = d["params"]["properties"]
    assert set(d["params"]["x-order"]) == set(props)
    for spec in props.values():
        assert spec["type"] in ("integer", "number", "boolean", "string") or "enum" in spec
        assert "title" in spec and "default" in spec
    for p in d["presets"]:
        assert set(p["params"]) <= set(props)
    assert "cpu" in d["hardware"]["uses"]
    assert set(d["hardware"]["available"]) <= set(d["hardware"]["uses"])
    assert d["models"][0]["name"] == "birefnet-portrait"


def test_describe_matches_siftshot_schema_when_available():
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = os.environ.get("SIFTSHOT_DESCRIBE_SCHEMA")
    if not schema_path or not os.path.exists(schema_path):
        pytest.skip("set SIFTSHOT_DESCRIBE_SCHEMA to siftshot's docs/tools/describe.schema.json")
    d = json.loads(cli("describe", "--json").stdout)
    jsonschema.validate(d, json.load(open(schema_path)))


# ── run ──

def test_run_events_outputs_and_exit_code(shoot):
    before = {p.name: sha(p) for p in shoot.iterdir()}
    r = cli("run", "--json", *sorted(str(p) for p in shoot.iterdir()))
    ev = events(r.stdout)
    assert r.returncode == 1, r.stderr  # one input isn't a photo
    assert ev[0]["event"] == "start" and ev[0]["total"] == 4
    assert ev[-1] == {"event": "end", "ok": 3, "failed": 1}
    results = [e for e in ev if e["event"] == "result"]
    errors = [e for e in ev if e["event"] == "error"]
    assert len(results) == 3 and len(errors) == 1
    assert errors[0]["code"] == "unsupported" and errors[0]["input"].endswith("not_a_photo.jpg")
    assert any(e["event"] == "progress" and e["stage"] == "segmenting" for e in ev)
    for res in results:
        stem, ext = os.path.splitext(os.path.basename(res["input"]))
        assert res["output"] == os.path.join(str(shoot), f"{stem}_clean{ext}")
        assert os.path.exists(res["output"]) and isinstance(res["ms"], int)
    # inputs untouched, nothing partial left
    assert {p.name: sha(shoot / p.name) for p in shoot.iterdir() if p.name in before} == before
    assert not [p for p in os.listdir(shoot) if ".part" in p]


def test_metadata_copied_and_stamped(shoot):
    src = shoot / "studio_seamless.jpg"
    r = cli("run", "--json", str(src))
    assert r.returncode == 0, r.stderr
    out = [e for e in events(r.stdout) if e["event"] == "result"][0]["output"]
    icc, exif, xmp = imageio.read_metadata(str(src))
    icc2, exif2, xmp2 = imageio.read_metadata(out)
    assert icc2 == icc and exif2 == exif
    x = xmp2.decode()
    assert 'xmp:Rating="4"' in x and "<rdf:li>studio</rdf:li>" in x  # the input's XMP kept
    assert 'CreatorTool="clean-backdrop ' in x
    assert "siftshot:Tool=" in x and "&quot;lift&quot;:70" in x
    with Image.open(out) as im:
        assert im.size == Image.open(src).size and im.format == "JPEG"


@pytest.mark.parametrize("name", ["studio_floor.tif", "studio_landscape.png"])
def test_xmp_stamped_in_tiff_and_png(shoot, name):
    r = cli("run", "--json", str(shoot / name))
    out = [e for e in events(r.stdout) if e["event"] == "result"][0]["output"]
    icc, _, xmp = imageio.read_metadata(out)
    assert icc == imageio.read_metadata(str(shoot / name))[0]
    assert b"clean-backdrop " in xmp and b"siftshot:Tool" in xmp


def test_never_replaces_an_existing_output(shoot):
    src = str(shoot / "studio_seamless.jpg")
    taken = shoot / "studio_seamless_clean.jpg"
    taken.write_bytes(b"someone else's file")
    r = cli("run", "--json", src)
    out = [e for e in events(r.stdout) if e["event"] == "result"][0]["output"]
    assert out == str(shoot / "studio_seamless_clean (2).jpg")
    assert taken.read_bytes() == b"someone else's file"
    r = cli("run", "--json", src)
    assert [e for e in events(r.stdout) if e["event"] == "result"][0]["output"].endswith("_clean (3).jpg")


def test_out_folder_and_params(shoot, tmp_path):
    out = tmp_path / "out"
    params = tmp_path / "p.json"
    params.write_text(json.dumps({"lift": 100, "floor": False}))
    r = cli("run", "--json", "--params", str(params), "--out", str(out), str(shoot / "studio_seamless.jpg"))
    assert r.returncode == 0, r.stderr
    res = [e for e in events(r.stdout) if e["event"] == "result"][0]
    assert res["output"] == str(out / "studio_seamless_clean.jpg")
    x = imageio.read_metadata(res["output"])[2].decode()
    assert "&quot;lift&quot;:100" in x and "&quot;texture&quot;:50" in x and "&quot;floor&quot;:false" in x


def test_preview_is_small_and_elsewhere(shoot):
    r = cli("run", "--json", "--preview", str(shoot / "studio_floor.tif"))
    assert r.returncode == 0, r.stderr
    res = [e for e in events(r.stdout) if e["event"] == "result"][0]
    assert res["preview"] is True
    assert os.path.dirname(res["output"]) != str(shoot) and res["output"].endswith(".jpg")
    with Image.open(res["output"]) as im:
        assert max(im.size) <= 1600
    assert sorted(os.listdir(shoot)) == sorted(["studio_seamless.jpg", "studio_floor.tif",
                                                "studio_landscape.png", "not_a_photo.jpg"])


@pytest.mark.parametrize("params,needle", [
    ({"lift": 101}, "between 0 and 100"),
    ({"lift": "high"}, "whole number"),
    ({"floor": 1}, "true or false"),
    ({"sparkle": 3}, "unknown parameter"),
    ([1, 2], "JSON object"),
])
def test_bad_params_exit_2(shoot, tmp_path, params, needle):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(params))
    r = cli("run", "--json", "--params", str(p), str(shoot / "studio_seamless.jpg"))
    assert r.returncode == 2
    ev = events(r.stdout)
    assert ev[-1]["event"] == "error" and ev[-1]["code"] == "bad_params" and needle in ev[-1]["message"]
    assert not (shoot / "studio_seamless_clean.jpg").exists()


def test_bad_arguments_exit_2():
    r = cli("run", "--json")
    assert r.returncode == 2
    assert events(r.stdout)[-1]["code"] == "bad_args"


def test_missing_hardware_exit_3(shoot):
    # Forcing a device this machine doesn't have = can't run here.
    devs = json.loads(cli("describe", "--json").stdout)["hardware"]["available"]
    missing = next(d for d in ("cuda", "coreml", "nonexistent") if d not in devs)
    r = cli("run", "--json", str(shoot / "studio_seamless.jpg"), env={"CLEAN_BACKDROP_DEVICE": missing})
    assert r.returncode == 3
    ev = events(r.stdout)
    assert [e["code"] for e in ev if e["event"] == "error"] == ["no_hardware"]
    assert ev[-1]["event"] == "end"


def _cancel(proc):
    if os.name == "nt":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGTERM)


@pytest.mark.parametrize("how", ["SIGTERM", "SIGINT"] if os.name != "nt" else ["CTRL_BREAK"])
def test_cancel_drops_the_current_file_and_ends(shoot, tmp_path, how):
    many = tmp_path / "many"
    many.mkdir()
    for i in range(6):
        shutil.copy(os.path.join(DATA, "studio_seamless.jpg"), many / f"p{i}.jpg")
    e = dict(os.environ, CLEAN_BACKDROP_TEST_MASK="ellipse:700", CLEAN_BACKDROP_NO_MASK_CACHE="1")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    proc = subprocess.Popen([sys.executable, "-m", "clean_backdrop.cli", "run", "--json",
                             *sorted(str(p) for p in many.iterdir())],
                            cwd=ROOT, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    lines = []
    # wait for the first result, then for the next file to start segmenting, then cancel
    seen_result = False
    while True:
        line = proc.stdout.readline()
        assert line, proc.stderr.read()
        ev = json.loads(line)
        lines.append(ev)
        if ev["event"] == "result":
            seen_result = True
        if seen_result and ev["event"] == "progress" and ev["stage"] == "segmenting":
            break
    if how == "SIGINT":
        proc.send_signal(signal.SIGINT)
    else:
        _cancel(proc)
    rest, err = proc.communicate(timeout=30)
    lines += [json.loads(l) for l in rest.splitlines() if l.strip()]
    assert proc.returncode == 130, err
    assert lines[-1]["event"] == "end" and lines[-1].get("cancelled") is True
    done = [e["output"] for e in lines if e["event"] == "result"]
    outputs = sorted(p for p in os.listdir(many) if "_clean" in p)
    assert outputs == sorted(os.path.basename(p) for p in done)  # finished files only
    assert not [p for p in os.listdir(many) if ".part" in p or p.startswith(".clean-backdrop")]


# ── prepare ──

class _Server:
    def __init__(self, body):
        body_ = body

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body_)))
                self.end_headers()
                for i in range(0, len(body_), 1 << 16):
                    self.wfile.write(body_[i:i + (1 << 16)])

            def log_message(self, *a):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model.onnx"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_prepare_downloads_with_progress(tmp_path):
    body = os.urandom(20 << 20)  # 20 MB stand-in for the model
    srv = _Server(body)
    try:
        home = tmp_path / "rembg"
        r = cli("prepare", "--json", "--no-warm", env={
            "CLEAN_BACKDROP_TEST_MASK": "", "REMBG_HOME": str(home), "U2NET_HOME": "", "XDG_DATA_HOME": "",
            "CLEAN_BACKDROP_MODEL_URL": srv.url,
            "CLEAN_BACKDROP_MODEL_MD5": hashlib.md5(body).hexdigest()})
    finally:
        srv.close()
    assert r.returncode == 0, r.stderr
    ev = events(r.stdout)
    prog = [e for e in ev if e["event"] == "progress" and e["stage"] == "downloading"]
    assert len(prog) >= 3 and prog[-1]["bytes"] == prog[-1]["total_bytes"] == len(body)
    assert all(e["bytes"] <= e["total_bytes"] for e in prog)
    assert ev[-1] == {"event": "end", "ok": 1, "failed": 0}
    model = home / "models" / "birefnet-portrait" / "birefnet-portrait.onnx"
    assert model.read_bytes() == body
    assert not list((home / "models" / "birefnet-portrait").glob("*.part"))
    # describe now says it's there
    d = json.loads(cli("describe", "--json", env={"REMBG_HOME": str(home), "U2NET_HOME": ""}).stdout)
    assert d["models"][0]["present"] is True


def test_prepare_bad_checksum_or_offline_exit_3(tmp_path):
    srv = _Server(b"x" * 1000)
    try:
        for url, md5 in [(srv.url, "0" * 32), ("http://127.0.0.1:9/none.onnx", "0" * 32)]:
            home = tmp_path / ("rembg-" + md5[:3] + str(len(url)))
            r = cli("prepare", "--json", "--no-warm", env={
                "CLEAN_BACKDROP_TEST_MASK": "", "REMBG_HOME": str(home), "U2NET_HOME": "",
                "CLEAN_BACKDROP_MODEL_URL": url, "CLEAN_BACKDROP_MODEL_MD5": md5})
            assert r.returncode == 3, r.stderr
            ev = events(r.stdout)
            assert ev[-2]["event"] == "error" and ev[-2]["code"] == "model_unavailable"
            mdir = home / "models" / "birefnet-portrait"
            assert not mdir.exists() or not list(mdir.iterdir())
    finally:
        srv.close()


# ── XMP stamping ──

def test_stamp_xmp_new_packet_parses():
    import xml.etree.ElementTree as ET
    x = imageio.stamp_xmp(None, "clean-backdrop 9", {"id": "clean-backdrop", "params": {"lift": 1}})
    ET.fromstring(x.decode().split("?>", 1)[1].rsplit("<?xpacket", 1)[0])
    assert b'xmp:CreatorTool="clean-backdrop 9"' in x


def test_stamp_xmp_replaces_creator_tool_and_keeps_the_rest():
    import xml.etree.ElementTree as ET
    src = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description rdf:about="" xmlns:xap="http://ns.adobe.com/xap/1.0/" xap:CreatorTool="Lightroom" '
           b'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.50">'
           b'<xap:Label>Red</xap:Label></rdf:Description></rdf:RDF></x:xmpmeta>')
    x = imageio.stamp_xmp(src, "clean-backdrop 9", {"p": 1}).decode()
    ET.fromstring(x)
    assert 'xap:CreatorTool="clean-backdrop 9"' in x and "Lightroom" not in x
    assert 'crs:Exposure2012="+0.50"' in x and "<xap:Label>Red</xap:Label>" in x
    assert 'xmlns:siftshot="http://siftshot.github.io/ns/1.0/"' in x
