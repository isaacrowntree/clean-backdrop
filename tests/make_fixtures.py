#!/usr/bin/env python3
"""Make the synthetic studio test images in tests/data (never real client photos).

The images are committed, so the regression tests don't depend on this script's
output staying byte-identical across numpy/OpenCV/Pillow versions. Rerun only to
add new cases:  python tests/make_fixtures.py

astronaut.png is NASA's public-domain portrait of Eileen Collins, as shipped in
scikit-image's sample data (v0.22.0); it gives birefnet a real person to segment.
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageCms

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

XMP_IN = (
    b'<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
    b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
    b'xmlns:dc="http://purl.org/dc/elements/1.1/" xmp:Rating="4">'
    b"<dc:subject><rdf:Bag><rdf:li>studio</rdf:li></rdf:Bag></dc:subject>"
    b"</rdf:Description></rdf:RDF></x:xmpmeta>"
    b'<?xpacket end="w"?>'
)


def srgb_icc():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def exif(orientation=1):
    e = Image.Exif()
    e[0x010F] = "FixtureCam"  # Make
    e[0x0110] = "Synthetic 1"  # Model
    e[0x0132] = "2026:11:28 10:00:00"  # DateTime
    e[0x0112] = orientation
    return e.tobytes()


def studio(h, w, floor=False, seed=0):
    """A grey backdrop with a vignette, a cast shadow, scuffs, a seam and a figure (BGR)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h * 0.4) / h) ** 2)
    base = 228 - 70 * r ** 1.6
    img = np.stack([base - 4, base, base + 3], axis=2)  # slightly warm grey

    # Paper texture and a vertical seam
    img += rng.normal(0, 2.2, (h, w, 1)).astype(np.float32)
    seam_x = int(w * 0.22)
    img[:, seam_x:seam_x + 2] -= 9

    # Cast shadow to the right of the figure
    shadow = np.zeros((h, w), np.float32)
    cv2.ellipse(shadow, (int(w * 0.66), int(h * 0.5)), (int(w * 0.13), int(h * 0.3)), 8, 0, 360, 1.0, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), w * 0.04)
    img -= (shadow * 55)[:, :, None]

    # Scuffs and dust
    for _ in range(40):
        cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h * 0.95))
        rad = int(rng.uniform(2, 9))
        cv2.circle(img, (cx, cy), rad, tuple(float(v) for v in img[cy, cx] - rng.uniform(12, 35)), -1)

    if floor:
        fy = int(h * 0.78)
        wood = np.zeros((h - fy, w, 3), np.float32)
        wood[:] = (40, 75, 120)  # brown in BGR
        stripes = (np.sin(np.arange(w) / 7.0) * 9).astype(np.float32)
        wood += stripes[None, :, None]
        wood += rng.normal(0, 4, wood.shape).astype(np.float32)
        img[fy:] = wood

    # Figure: hair, head, neck, torso, arms, legs
    skin = (150, 175, 215)
    cloth = (60, 45, 35)
    cx = int(w * 0.48)
    cv2.ellipse(img, (cx, int(h * 0.2)), (int(w * 0.075), int(h * 0.06)), 0, 0, 360, (30, 35, 45), -1)
    cv2.ellipse(img, (cx, int(h * 0.225)), (int(w * 0.06), int(h * 0.055)), 0, 0, 360, skin, -1)
    cv2.rectangle(img, (cx - int(w * 0.025), int(h * 0.27)), (cx + int(w * 0.025), int(h * 0.3)), skin, -1)
    cv2.ellipse(img, (cx, int(h * 0.42)), (int(w * 0.12), int(h * 0.14)), 0, 0, 360, cloth, -1)
    cv2.line(img, (cx - int(w * 0.11), int(h * 0.33)), (cx - int(w * 0.17), int(h * 0.52)), skin, int(w * 0.035))
    cv2.line(img, (cx + int(w * 0.11), int(h * 0.33)), (cx + int(w * 0.16), int(h * 0.53)), skin, int(w * 0.035))
    cv2.line(img, (cx - int(w * 0.05), int(h * 0.54)), (cx - int(w * 0.06), int(h * 0.88)), cloth, int(w * 0.055))
    cv2.line(img, (cx + int(w * 0.05), int(h * 0.54)), (cx + int(w * 0.07), int(h * 0.88)), cloth, int(w * 0.055))
    return np.clip(img, 0, 255).astype(np.uint8)


def save(bgr, name, **kw):
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    path = os.path.join(HERE, name)
    if name.endswith((".jpg", ".jpeg")):
        pil.save(path, quality=92, **kw)
    else:
        pil.save(path, **kw)
    print(path, os.path.getsize(path))


def main():
    os.makedirs(HERE, exist_ok=True)
    icc = srgb_icc()
    save(studio(1500, 1000, seed=1), "studio_seamless.jpg", icc_profile=icc, exif=exif(), xmp=XMP_IN)
    save(studio(1500, 1000, floor=True, seed=2), "studio_floor.jpg", icc_profile=icc, exif=exif())
    save(studio(900, 1200, seed=3), "studio_landscape.png", icc_profile=icc)
    save(studio(1200, 900, floor=True, seed=4), "studio_floor.tif", icc_profile=icc, exif=exif(), compression="tiff_lzw")
    # Stored sideways with an EXIF rotation, as a camera writes a portrait frame.
    sideways = cv2.rotate(studio(1200, 800, seed=5), cv2.ROTATE_90_COUNTERCLOCKWISE)
    save(sideways, "studio_rotated.jpg", icc_profile=icc, exif=exif(orientation=6))
    with open(os.path.join(HERE, "not_a_photo.jpg"), "wb") as f:
        f.write(b"this is not a JPEG\n")
    # The astronaut as a JPEG too (the common case), with metadata.
    astro = cv2.imread(os.path.join(HERE, "astronaut.png"))
    save(astro, "astronaut.jpg", icc_profile=icc, exif=exif())


if __name__ == "__main__":
    main()
