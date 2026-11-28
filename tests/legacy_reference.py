"""The pipeline exactly as it was before the package refactor (commit 8d57bbb), kept verbatim
as the reference the regression tests compare against. Do not edit: if the package's
output ever differs from this, the package changed the owner's results.

detect_floor, _smooth_bg_mask, shadow_lift and freq_separation are app.py lines 69-217;
process_image is batch.py lines 38-91 (the session is passed in).
"""

import os

import cv2
import numpy as np
from PIL import Image
from rembg import remove


def detect_floor(img, bg_mask):
    h, w = img.shape[:2]
    floor_mask = np.zeros((h, w), dtype=np.uint8)
    floor_start = h

    wt, wb = h // 4, h // 2
    ws = bg_mask[wt:wb, :] > 0
    if np.sum(ws) < 100:
        return floor_mask, floor_start
    wall_color = np.median(img[wt:wb][ws], axis=0)

    ft = int(h * 0.85)
    fs = bg_mask[ft:, :] > 0
    if np.sum(fs) < 100:
        return floor_mask, floor_start
    floor_color = np.median(img[ft:][fs], axis=0)

    diff = np.sqrt(np.sum((wall_color.astype(float) - floor_color.astype(float)) ** 2))
    # Needs to be a VERY clear color difference to count as a different floor
    # Gradient darkening on the same wall is typically 30-80, real floor change is 100+
    if diff < 100:
        return floor_mask, floor_start

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bh = gray[h // 2:, :]
    bm = bg_mask[h // 2:, :]
    means = []
    for r in range(bh.shape[0]):
        px = bh[r][bm[r] > 0]
        means.append(np.mean(px) if len(px) > 0 else 0)
    means = np.array(means)
    if len(means) > 20:
        sm = cv2.GaussianBlur(means.reshape(-1, 1), (1, 21), 0).flatten()
        grad = np.diff(sm)
        if len(grad) > 0 and np.min(grad) < -0.5:
            cands = np.where(grad < np.min(grad) * 0.3)[0]
            if len(cands) > 0:
                floor_start = h // 2 + cands[0]
                floor_mask[floor_start:, :] = bg_mask[floor_start:, :]

    # Feather the top edge of the floor mask so cleanup ramps down gradually
    # instead of hard-stopping (which creates a visible seam)
    if np.sum(floor_mask) > 0:
        feather_px = max(int(h * 0.05), 30)  # 5% of height, min 30px
        floor_float = floor_mask.astype(np.float32)
        for r in range(max(floor_start - feather_px, 0), floor_start):
            t = (r - (floor_start - feather_px)) / feather_px
            floor_float[r, :] = bg_mask[r, :].astype(np.float32) * t
        floor_mask = floor_float

    return floor_mask, floor_start


def _smooth_bg_mask(subject_mask, h, w):
    """Smooth float mask: 0 at subject, ramping to 1 in deep background.
    Eliminates hard-edge 'bar' artifacts at the subject boundary."""
    subj = (subject_mask > 128).astype(np.uint8)
    dist = cv2.distanceTransform(1 - subj, cv2.DIST_L2, 5)
    feather_px = max(int(min(h, w) * 0.02), 15)
    return np.clip(dist / feather_px, 0, 1).astype(np.float32)


# ── Technique 1: Shadow lift ──
def shadow_lift(img, bg_mask, floor_mask, subject_mask, strength=0.7):
    """Blend shadows toward clean wall color. Preserves gradient shape."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    floor_f = floor_mask.astype(np.float32) if floor_mask.dtype != np.float32 else floor_mask
    work = bg_mask.astype(np.float32) * (1.0 - np.clip(floor_f, 0, 1))

    if np.sum(work > 0.5) < 100:
        return img.copy()

    # Clean wall color from brightest bg pixels (use binary mask for sampling)
    wall_pixels = img[work > 0.5]
    brightness = np.mean(wall_pixels, axis=1)
    bright_pixels = wall_pixels[brightness > np.percentile(brightness, 80)]
    if len(bright_pixels) < 10:
        return img.copy()
    clean_wall = np.median(bright_pixels, axis=0).astype(np.float32)
    clean_brightness = np.mean(clean_wall)

    # Shadow amount: how much darker vs clean wall
    darkness = clean_brightness - gray
    max_depth = clean_brightness * 0.5
    shadow_amount = np.clip(darkness / max(max_depth, 1), 0, 1) * strength

    shadow_amount = shadow_amount * work

    # Wide blur for smooth transition
    blur_size = max(int(min(h, w) * 0.06), 51)
    blur_size = blur_size + (1 - blur_size % 2)
    shadow_amount = cv2.GaussianBlur(shadow_amount, (blur_size, blur_size), 0)

    # Smooth ramp near subject replaces hard subject composite
    smooth = _smooth_bg_mask(subject_mask, h, w)
    shadow_amount = shadow_amount * smooth

    # Blend toward clean wall
    result = img.astype(np.float32)
    blend = shadow_amount[:, :, np.newaxis]
    clean_bg = np.full_like(result, clean_wall)
    result = result * (1 - blend) + clean_bg * blend

    return np.clip(result, 0, 255).astype(np.uint8)


# ── Technique 2: Frequency separation ──
def freq_separation(img, bg_mask, floor_mask, subject_mask, strength=0.7):
    """
    Remove high-frequency detail (marks, scuffs, wrinkles, texture) from the
    entire background while keeping the low-frequency lighting gradient intact.
    Works on wall AND floor - the gradient/transition between them is preserved.
    strength: 0 = no smoothing, 1 = full texture removal
    """
    h, w = img.shape[:2]
    floor_f = floor_mask.astype(np.float32) if floor_mask.dtype != np.float32 else floor_mask
    work = bg_mask.astype(np.float32) * (1.0 - np.clip(floor_f, 0, 1))

    if np.sum(work > 0.5) < 100:
        return img.copy()

    # Low-freq = heavy Gaussian blur (the gradient/lighting)
    # Sigma scales with image size - larger image = need larger sigma
    sigma = max(min(h, w) // 40, 10)

    # Weighted blur: only average from background pixels so subject doesn't bleed in
    img_f = img.astype(np.float32)
    wm = work.astype(np.float32)

    ksize = int(sigma * 6) | 1  # 6*sigma, make odd
    weighted = img_f * wm[:, :, np.newaxis]
    low_freq = cv2.GaussianBlur(weighted, (ksize, ksize), sigma)
    low_weight = cv2.GaussianBlur(wm, (ksize, ksize), sigma)
    low_weight = np.maximum(low_weight, 1e-6)
    low_freq = low_freq / low_weight[:, :, np.newaxis]

    # High-freq = original - low_freq (the texture/marks/detail)
    # Removing high-freq = just using low_freq on the background

    # Blend: strength controls how much texture is removed
    # Smooth ramp near subject replaces hard subject composite
    smooth = _smooth_bg_mask(subject_mask, h, w)
    smooth = smooth * (1.0 - np.clip(floor_f, 0, 1))  # feathered floor exclusion
    result = img_f.copy()
    blend = (smooth * strength)[:, :, np.newaxis]
    result = result * (1 - blend) + low_freq * blend

    return np.clip(result, 0, 255).astype(np.uint8)


def process_image(fpath, out_path, session, lift_strength=0.7, tex_strength=0.5, no_floor=False):
    img = cv2.imread(fpath)
    if img is None:
        return False, "can't read"
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    h, w = img.shape[:2]

    # Segment
    pil_img = Image.open(fpath).convert("RGB")
    sm = np.array(remove(pil_img, session=session, only_mask=True))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, k, iterations=3)
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    pk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    protected = cv2.dilate(sm, pk, iterations=2)
    bg_mask = (protected < 128).astype(np.uint8)
    if no_floor:
        fm = np.zeros((h, w), dtype=np.uint8)
    else:
        fm, fs = detect_floor(img, bg_mask)

    current = img.copy()

    # Shadow lift
    if lift_strength > 0:
        current = shadow_lift(current, bg_mask, fm, sm, strength=lift_strength)

    # Frequency separation
    if tex_strength > 0:
        current = freq_separation(current, bg_mask, fm, sm, strength=tex_strength)

    # Save with ICC + EXIF
    orig_pil = Image.open(fpath)
    icc = orig_pil.info.get('icc_profile')
    exif = orig_pil.info.get('exif')
    rgb = cv2.cvtColor(current, cv2.COLOR_BGR2RGB)
    pil_out = Image.fromarray(rgb)
    kw = {}
    if icc: kw['icc_profile'] = icc
    if exif: kw['exif'] = exif

    ext = os.path.splitext(out_path)[1].lower()
    if ext in ('.tif', '.tiff'):
        pil_out.save(out_path, **kw)
    else:
        pil_out.save(out_path, quality=98, subsampling=0, **kw)

    return True, f"{w}x{h}"
