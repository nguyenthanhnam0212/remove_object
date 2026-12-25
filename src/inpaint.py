"""Object selection (GrabCut) and removal (LaMa). Images are RGB uint8, masks are bool."""

import hashlib
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

import lama

MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
MODEL_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
MODEL_PATH = Path.home() / ".cache" / "remove-object" / "big-lama.pt"
MIN_CROP = 512  # least context around an object, in pixels
MAX_INPUT = 1024  # longest side fed to LaMa; larger is sharper but slower and uses more RAM


def _download_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    fd, tmp = tempfile.mkstemp(dir=MODEL_PATH.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(MODEL_URL, timeout=30) as r:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("File model tải về bị lỗi (sai checksum), hãy thử lại.")
        os.replace(tmp, MODEL_PATH)
    finally:
        Path(tmp).unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        _download_model()
    return lama.load(MODEL_PATH)


def _dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel)


def select_box(image, x0, y0, x1, y1):
    """Mask of the object inside a box; the whole box if no object is found."""
    h, w = image.shape[:2]
    x0, x1 = sorted((int(np.clip(x0, 0, w)), int(np.clip(x1, 0, w))))
    y0, y1 = sorted((int(np.clip(y0, 0, h)), int(np.clip(y1, 0, h))))
    box = np.zeros((h, w), bool)
    box[y0:y1, x0:x1] = True

    # GrabCut on a small copy: it is slow on full-size photos.
    s = min(1.0, 800 / max(h, w))
    small = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    # Keep a 1px border outside the box: GrabCut needs some certain background.
    bx0, by0 = max(1, int(x0 * s)), max(1, int(y0 * s))
    bx1, by1 = min(sw - 1, int(x1 * s)), min(sh - 1, int(y1 * s))
    if bx1 - bx0 < 5 or by1 - by0 < 5:
        return box
    labels = np.zeros((sh, sw), np.uint8)
    cv2.grabCut(small, labels, (bx0, by0, bx1 - bx0, by1 - by0),
                np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    found = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if found.sum() < 0.02 * (bx1 - bx0) * (by1 - by0):
        return box
    # Grow a little so the object's soft edge does not leave a halo.
    grown = _dilate(found, max(2, round(max(sh, sw) * 0.006)))
    return cv2.resize(grown, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _lama(image, mask):
    """Run LaMa on a crop of any size."""
    h, w = mask.shape
    s = min(1.0, MAX_INPUT / max(h, w))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    img = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    # Any partly covered pixel counts as masked, or the object bleeds into the fill.
    m = (cv2.resize(mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    # The network needs sides divisible by 8, and not tiny.
    pad = (0, max(64, -(-sh // 8) * 8) - sh, 0, max(64, -(-sw // 8) * 8) - sw, cv2.BORDER_REFLECT)
    img, m = cv2.copyMakeBorder(img, *pad), cv2.copyMakeBorder(m, *pad)
    with torch.inference_mode():
        out = _model()(
            torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255,
            torch.from_numpy(m)[None, None].float(),
        )[0].permute(1, 2, 0).numpy()
    out = np.rint(np.clip(out[:sh, :sw], 0, 1) * 255).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def remove(image, mask, on_step=None):
    """Return a copy of image with every masked region filled in.

    on_step(i, n) is called before region i of n is processed.
    """
    result, todo = image.copy(), mask.astype(bool).copy()
    h, w = todo.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(todo.astype(np.uint8), connectivity=8)
    for i in range(1, count):
        if on_step:
            on_step(i - 1, count - 1)
        x, y, bw, bh = (int(v) for v in stats[i][:4])
        # Work on a crop with context around the object, so the rest keeps full resolution.
        # ponytail: crops above MAX_INPUT are upscaled and look soft; tile/refine if that matters.
        side = max(MIN_CROP, 2 * max(bw, bh))
        cw, ch = min(side, w), min(side, h)
        cx = min(max(0, x + bw // 2 - cw // 2), w - cw)
        cy = min(max(0, y + bh // 2 - ch // 2), h - ch)
        crop = np.s_[cy:cy + ch, cx:cx + cw]

        fill = _lama(result[crop], todo[crop])

        part = labels[crop] == i
        alpha = cv2.GaussianBlur(_dilate(part, 3).astype(np.float32), (7, 7), 0)
        alpha[part] = 1
        # Other objects still waiting must not be blended into this one's edge.
        alpha[todo[crop] & ~part] = 0
        alpha = alpha[..., None]
        result[crop] = np.rint(fill * alpha + result[crop] * (1 - alpha)).astype(np.uint8)
        todo[crop][part] = False
    return result
