#!/usr/bin/env python3
"""
Clean Backdrop - Batch Processor
Shadow lift + frequency separation on all images in a folder.

Usage:
    python batch.py /path/to/folder [options]
    clean-backdrop batch /path/to/folder [options]

Examples:
    python batch.py "D:\\Photos\\Export\\My Shoot"
    python batch.py /mnt/d/Photos/shoot --lift 80 --texture 50
    python batch.py "D:\\Photos\\shoot" --output cleaned --lift 100 --texture 70
"""

import argparse
import os
import sys
import re
import glob
import tempfile
import time
import numpy as np
from PIL import Image
from rembg import remove

from . import __version__, core, imageio
from .segment import Segmenter, pick_device


def to_wsl_path(path):
    path = path.strip().strip('"')
    m = re.match(r'^([A-Za-z]):\\', path)
    if m:
        path = '/mnt/' + m.group(1).lower() + path[2:].replace('\\', '/')
    return path


def process_image(fpath, out_path, session, lift_strength=0.7, tex_strength=0.5, no_floor=False):
    try:
        img = imageio.load(fpath)
    except imageio.Unreadable:
        return False, "can't read"

    h, w = img.shape[:2]

    # Segment
    pil_img = Image.open(fpath).convert("RGB")
    sm = np.array(remove(pil_img, session=session, only_mask=True))

    current, _ = core.clean(img, sm, lift=lift_strength, texture=tex_strength, floor=not no_floor)

    # Save with ICC + EXIF (+ XMP naming the tool and settings), through a temp file
    icc, exif, xmp = imageio.read_metadata(fpath)
    params = {"lift": round(lift_strength * 100), "texture": round(tex_strength * 100), "floor": not no_floor}
    xmp = imageio.stamp_xmp(xmp, f"clean-backdrop {__version__}",
                            {"id": "clean-backdrop", "version": __version__, "params": params})
    ext = os.path.splitext(out_path)[1].lower().lstrip(".")
    folder = os.path.dirname(os.path.abspath(out_path))
    fd, tmp = tempfile.mkstemp(prefix=".clean-backdrop-", suffix=".part." + ext, dir=folder)
    os.close(fd)
    try:
        imageio.encode_to(tmp, current, ext, icc=icc, exif=exif, xmp=xmp)
        imageio.normal_mode(tmp)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    return True, f"{w}x{h}"


def main():
    parser = argparse.ArgumentParser(
        description="Batch process studio photos - shadow lift + texture smoothing"
    )
    parser.add_argument("folder", help="Input folder (Windows or WSL path)")
    parser.add_argument("--output", "-o", default="cleaned", help="Output subfolder (default: cleaned)")
    parser.add_argument("--lift", type=int, default=70, help="Shadow lift 0-100 (default: 70)")
    parser.add_argument("--texture", type=int, default=50, help="Texture smoothing 0-100 (default: 50)")
    parser.add_argument("--ext", default="jpg", help="File extension (default: jpg)")
    parser.add_argument("--no-floor", action="store_true", help="Disable floor detection (treat everything as wall)")

    args = parser.parse_args()

    folder = to_wsl_path(args.folder)
    if not os.path.isdir(folder):
        print(f"Error: not found: {folder}")
        sys.exit(1)

    out_dir = os.path.join(folder, args.output)
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(folder, f"*.{args.ext}")))
    if not files:
        files = sorted(glob.glob(os.path.join(folder, f"*.{args.ext.upper()}")))
    if not files:
        print(f"No .{args.ext} files in {folder}")
        sys.exit(1)

    print(f"Clean Backdrop - Batch")
    print(f"  Input:   {folder} ({len(files)} images)")
    print(f"  Output:  {out_dir}")
    print(f"  Shadow:  {args.lift}%")
    print(f"  Texture: {args.texture}%")
    print()

    device = pick_device() or "cpu"
    print(f"Loading birefnet-portrait model ({device})...")
    session = Segmenter(device).session()
    print("Ready.\n")

    t0 = time.time()
    ok = 0

    for i, fpath in enumerate(files):
        fname = os.path.basename(fpath)
        out_path = os.path.join(out_dir, fname)
        print(f"[{i+1}/{len(files)}] {fname} ", end="", flush=True)

        try:
            success, info = process_image(fpath, out_path, session,
                                           lift_strength=args.lift / 100,
                                           tex_strength=args.texture / 100,
                                           no_floor=args.no_floor)
            if success:
                print(f"-> {info}")
                ok += 1
            else:
                print(f"SKIP: {info}")
        except Exception as e:
            print(f"ERROR: {e}")

    elapsed = time.time() - t0
    print(f"\nDone! {ok}/{len(files)} in {elapsed:.0f}s ({elapsed/max(ok,1):.1f}s/img)")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
