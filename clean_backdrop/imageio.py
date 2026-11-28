"""Reading and writing photos: same decode and encode settings batch.py always used, plus
metadata (EXIF, ICC, XMP with xmp:CreatorTool and siftshot:Tool) and safe output files."""

import json
import os
import re
import tempfile

import cv2
import numpy as np
from PIL import Image

FORMATS = ["jpg", "jpeg", "png", "tif", "tiff"]

NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_SIFT = "http://siftshot.github.io/ns/1.0/"


class Unreadable(Exception):
    pass


def load(path):
    """BGR uint8, decoded as cv2.imread(path) does (np.fromfile so Windows paths with any
    characters work; imdecode is the same decoder, EXIF rotation included)."""
    if os.path.splitext(path)[1].lower().lstrip(".") not in FORMATS:
        raise Unreadable("not a photo this tool can read (JPEG, PNG or TIFF)")
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as e:
        raise Unreadable(f"can't open it: {e.strerror or e}") from e
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise Unreadable("not a photo this tool can read")
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# ── Metadata ──

def read_metadata(path):
    """(icc, exif, xmp) bytes from the input, each None when absent."""
    with Image.open(path) as im:
        info = im.info
        icc = info.get("icc_profile")
        exif = info.get("exif")
        xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
        if xmp is None and hasattr(im, "tag_v2"):
            xmp = im.tag_v2.get(700)
    if isinstance(xmp, str):
        xmp = xmp.encode("utf-8")
    return icc, exif, xmp


def _xml_attr(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def stamp_xmp(xmp, creator_tool, tool_record):
    """The input's XMP (or a new packet) with xmp:CreatorTool and siftshot:Tool set.

    Edits only the first rdf:Description's start tag and any existing CreatorTool/Tool, so
    everything else (Lightroom's settings, keywords) stays byte for byte."""
    tool_json = json.dumps(tool_record, separators=(",", ":"), sort_keys=True)
    if not xmp:
        return (
            '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
            ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
            f'  <rdf:Description rdf:about="" xmlns:xmp="{NS_XMP}" xmlns:siftshot="{NS_SIFT}"\n'
            f'   xmp:CreatorTool="{_xml_attr(creator_tool)}"\n'
            f'   siftshot:Tool="{_xml_attr(tool_json)}"/>\n'
            ' </rdf:RDF>\n'
            '</x:xmpmeta>\n'
            '<?xpacket end="w"?>'
        ).encode("utf-8")

    s = xmp.decode("utf-8", errors="replace")

    def prefix_for(uri, fallback):
        m = re.search(r'xmlns:([A-Za-z_][\w.-]*)\s*=\s*["\']' + re.escape(uri) + r'["\']', s)
        return (m.group(1), True) if m else (fallback, False)

    px, has_x = prefix_for(NS_XMP, "xmp")
    ps, has_s = prefix_for(NS_SIFT, "siftshot")
    for p in (px + ":CreatorTool", ps + ":Tool"):
        q = re.escape(p)
        s = re.sub(r'\s' + q + r'\s*=\s*"[^"]*"', "", s)
        s = re.sub(r"\s" + q + r"\s*=\s*'[^']*'", "", s)
        s = re.sub(r'<' + q + r'\b[^>]*/>', "", s)
        s = re.sub(r'<' + q + r'\b[^>]*>.*?</' + q + r'>', "", s, flags=re.S)

    m = re.search(r'<rdf:Description\b', s)
    if not m:
        return stamp_xmp(None, creator_tool, tool_record)
    end = m.end()
    add = ""
    if not has_x:
        add += f' xmlns:{px}="{NS_XMP}"'
    if not has_s:
        add += f' xmlns:{ps}="{NS_SIFT}"'
    add += f' {px}:CreatorTool="{_xml_attr(creator_tool)}" {ps}:Tool="{_xml_attr(tool_json)}"'
    s = s[:end] + add + s[end:]
    return s.encode("utf-8")


# ── Writing ──

def _pil_format(ext):
    ext = ext.lower()
    return {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "tif": "TIFF", "tiff": "TIFF"}[ext]


def encode_to(path, bgr, ext, icc=None, exif=None, xmp=None, jpeg_quality=98):
    """Write bgr to path in the format for ext, with batch.py's settings: JPEG quality 98, no
    chroma subsampling; TIFF and PNG as Pillow writes them by default."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if exif:
        kw["exif"] = exif
    fmt = _pil_format(ext)
    if fmt == "TIFF":
        if xmp:
            from PIL.TiffImagePlugin import ImageFileDirectory_v2
            ifd = ImageFileDirectory_v2()
            ifd[700] = xmp
            ifd.tagtype[700] = 1  # BYTE
            kw["tiffinfo"] = ifd
        pil.save(path, format=fmt, **kw)
    elif fmt == "PNG":
        if xmp:
            from PIL.PngImagePlugin import PngInfo
            pi = PngInfo()
            pi.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8"), zip=False)
            kw["pnginfo"] = pi
        pil.save(path, format=fmt, **kw)
    else:
        if xmp:
            kw["xmp"] = xmp
        pil.save(path, format=fmt, quality=jpeg_quality, subsampling=0, **kw)


def output_path(inp, suffix, out_dir=None):
    """<stem><suffix>.<ext> next to the input (or in out_dir); ' (2)', ' (3)'… if taken."""
    folder = out_dir or os.path.dirname(os.path.abspath(inp))
    stem, ext = os.path.splitext(os.path.basename(inp))
    cand = os.path.join(folder, f"{stem}{suffix}{ext}")
    n = 2
    while os.path.lexists(cand):
        cand = os.path.join(folder, f"{stem}{suffix} ({n}){ext}")
        n += 1
    return cand


def write_new(final_hint, writer, ext, never=()):
    """Write through a temp file in the destination folder, then move it to a name nobody has
    taken (final_hint, or ' (n)' after it). writer(tmp_path) does the encoding. Returns the
    path written. The temp file is removed on any failure or cancel."""
    folder = os.path.dirname(final_hint)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".clean-backdrop-", suffix=".part." + ext, dir=folder)
    os.close(fd)
    try:
        writer(tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        normal_mode(tmp)
        final = final_hint
        stem, e = os.path.splitext(final_hint)
        n = 2
        while True:
            if not os.path.lexists(final) and os.path.abspath(final) not in never:
                try:
                    # link + unlink never replaces a file that appeared meanwhile
                    os.link(tmp, final)
                    os.remove(tmp)
                    return final
                except FileExistsError:
                    pass
                except OSError:
                    if not os.path.lexists(final):
                        os.replace(tmp, final)
                        return final
            final = f"{stem} ({n}){e}"
            n += 1
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def normal_mode(path):
    """mkstemp makes 0600 files; give the output the mode a plain open() would."""
    um = os.umask(0)
    os.umask(um)
    try:
        os.chmod(path, 0o666 & ~um)
    except OSError:
        pass


def resize_long_edge(bgr, max_edge):
    h, w = bgr.shape[:2]
    s = min(max_edge / max(h, w), 1.0)
    if s < 1.0:
        return cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return bgr
