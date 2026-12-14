from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

KINDS = ("page", "table", "ui_light", "code_dark", "chat", "form_chart")
_FONT_DIRS = (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts"))
_FONT_FILES = (
    "arial.ttf",
    "times.ttf",
    "calibri.ttf",
    "segoeui.ttf",
    "verdana.ttf",
    "georgia.ttf",
    "tahoma.ttf",
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
)
_MONO_FILES = ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf")
_LAT = "abcdefghijklmnopqrstuvwxyz"
_CYR = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"


@lru_cache(maxsize=1)
def _font_paths() -> tuple[list[str], list[str]]:
    def found(names):
        return [str(d / n) for n in names for d in _FONT_DIRS if (d / n).exists()]

    return found(_FONT_FILES), found(_MONO_FILES)


@lru_cache(maxsize=256)
def _font(path: str | None, size: int):
    if path is None:
        return ImageFont.load_default()
    return ImageFont.truetype(path, size)


def _pick_font(rng, size: int, mono: bool = False):
    normal, monos = _font_paths()
    pool = (monos or normal) if mono else normal
    return _font(str(pool[int(rng.integers(len(pool)))]) if pool else None, int(size))


def _word(rng, alpha: str | None = None) -> str:
    if rng.random() < 0.12:
        return str(int(rng.integers(0, 10 ** int(rng.integers(1, 6)))))
    alpha = alpha or (_CYR if rng.random() < 0.5 else _LAT)
    w = "".join(alpha[int(j)] for j in rng.integers(0, len(alpha), int(rng.integers(1, 11))))
    return w.capitalize() if rng.random() < 0.15 else w


def _words(rng, n: int) -> str:
    alpha = _CYR if rng.random() < 0.5 else _LAT
    return " ".join(_word(rng, alpha) for _ in range(n))


def _col(rng, lo: int = 0, hi: int = 256) -> tuple[int, int, int]:
    return tuple(int(v) for v in rng.integers(lo, hi, 3))


def _paper(rng) -> tuple[int, int, int]:
    base = int(rng.integers(232, 256))
    return (base, base - int(rng.integers(0, 10)), base - int(rng.integers(0, 22)))


def _text_block(d, rng, x0, y0, x1, y1, size, color, mono=False) -> int:
    f = _pick_font(rng, size, mono)
    y, lh = y0, int(size * rng.uniform(1.25, 1.6))
    while y + lh <= y1:
        if rng.random() < 0.12:
            y += lh // 2
            continue
        width = int((x1 - x0) * (rng.uniform(0.35, 0.8) if rng.random() < 0.2 else rng.uniform(0.85, 1.0)))
        line = ""
        while d.textlength(line + " x", font=f) < width:
            line = (line + " " + _word(rng)).strip()
        d.text((x0, y), line, fill=color, font=f)
        y += lh
    return y


def _page(rng, w, h):
    img = Image.new("RGB", (w, h), _paper(rng))
    d = ImageDraw.Draw(img)
    m = int(w * rng.uniform(0.06, 0.12))
    ink = _col(rng, 0, 60)
    y = m
    if rng.random() < 0.6:
        d.text((m, y), _words(rng, 3), fill=_col(rng, 0, 160), font=_pick_font(rng, rng.integers(10, 14)))
        y += int(h * 0.04)
        d.line([(m, y), (w - m, y)], fill=ink, width=1)
        y += 12
    d.text((m, y), _words(rng, int(rng.integers(2, 6))), fill=ink, font=_pick_font(rng, rng.integers(20, 34)))
    y += int(h * 0.07)
    _text_block(d, rng, m, y, w - m, h - m - 20, int(rng.integers(11, 17)), ink)
    d.text((w // 2, h - m // 2 - 8), str(int(rng.integers(1, 300))), fill=ink, font=_pick_font(rng, 11))
    return img


def _table(rng, w, h):
    img = Image.new("RGB", (w, h), _paper(rng))
    d = ImageDraw.Draw(img)
    m = int(min(w, h) * rng.uniform(0.03, 0.08))
    nc, nr = int(rng.integers(3, 9)), int(rng.integers(6, 30))
    cw, rh = (w - 2 * m) / nc, (h - 2 * m - 40) / nr
    f = _pick_font(rng, max(9, min(16, int(rh * 0.6))))
    d.text((m, m), _words(rng, int(rng.integers(2, 5))), fill=(20, 20, 20), font=_pick_font(rng, 18))
    top = m + 40
    head, stripe = _col(rng, 60, 220), rng.random() < 0.5
    for r in range(nr):
        y = top + r * rh
        if r == 0:
            d.rectangle([m, y, w - m, y + rh], fill=head)
        elif stripe and r % 2 == 0:
            d.rectangle([m, y, w - m, y + rh], fill=(235, 238, 242))
        for c in range(nc):
            if r == 0 or c == 0 or rng.random() < 0.3:
                txt = _word(rng)
            else:
                txt = f"{rng.uniform(0, 9999):.{int(rng.integers(0, 3))}f}"
            d.text((m + c * cw + 4, y + rh * 0.15), txt[:14], fill=(255, 255, 255) if r == 0 else (25, 25, 25), font=f)
    grid = _col(rng, 120, 200)
    for r in range(nr + 1):
        d.line([(m, top + r * rh), (w - m, top + r * rh)], fill=grid, width=1)
    for c in range(nc + 1):
        d.line([(m + c * cw, top), (m + c * cw, top + nr * rh)], fill=grid, width=1)
    return img


def _button(d, rng, x, y, bw, bh, fill, text_col=(255, 255, 255)):
    d.rounded_rectangle([x, y, x + bw, y + bh], radius=int(bh * rng.uniform(0.1, 0.5)), fill=fill)
    d.text((x + 8, y + bh * 0.2), _words(rng, 1)[:12], fill=text_col, font=_pick_font(rng, max(9, int(bh * 0.5))))


def _ui_light(rng, w, h):
    bg = (int(rng.integers(240, 256)),) * 3
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    accent = _col(rng, 0, 230)
    tb = int(h * rng.uniform(0.05, 0.09))
    d.rectangle([0, 0, w, tb], fill=accent if rng.random() < 0.5 else (225, 225, 228))
    d.text((12, tb * 0.25), _words(rng, 3), fill=(250, 250, 250), font=_pick_font(rng, max(10, tb // 2)))
    sw = int(w * rng.uniform(0.15, 0.28))
    d.rectangle([0, tb, sw, h], fill=_col(rng, 225, 250))
    fs = _pick_font(rng, rng.integers(10, 15))
    for k, y in enumerate(range(tb + 14, h - 20, int(rng.integers(24, 36)))):
        if k == 2:
            d.rectangle([0, y - 4, sw, y + 20], fill=accent)
        d.text((14, y), _words(rng, int(rng.integers(1, 3)))[:18], fill=(40, 40, 40), font=fs)
    x0, y = sw + 20, tb + 20
    while y < h - 80:
        ch = int(rng.integers(60, 160))
        d.rounded_rectangle([x0, y, w - 20, y + ch], radius=8, fill=(255, 255, 255), outline=(215, 215, 220))
        d.text((x0 + 12, y + 10), _words(rng, 4), fill=(30, 30, 30), font=_pick_font(rng, 15))
        _text_block(d, rng, x0 + 12, y + 34, w - 40, y + ch - 30, 11, (90, 90, 90))
        if rng.random() < 0.6:
            _button(d, rng, w - 140, y + ch - 32, 110, 24, accent)
        y += ch + 16
    if rng.random() < 0.6:
        d.rectangle([x0, h - 50, w - 140, h - 20], fill=(255, 255, 255), outline=(180, 180, 190))
        _button(d, rng, w - 125, h - 50, 105, 30, accent)
    return img


def _code_dark(rng, w, h):
    bg = tuple(int(v) for v in rng.integers(18, 45, 3))
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    size = int(rng.integers(11, 16))
    f = _pick_font(rng, size, mono=True)
    gutter = int(size * 3.2)
    d.rectangle([0, 0, w, int(size * 2.2)], fill=tuple(min(255, c + 12) for c in bg))
    palette = [_col(rng, 120, 256) for _ in range(5)] + [(200, 200, 200)]
    y, n, lh = int(size * 3), 1, int(size * 1.45)
    indent = 0
    while y < h - lh:
        d.text((6, y), f"{n:>3}", fill=(110, 110, 120), font=f)
        if rng.random() > 0.1:
            indent = int(np.clip(indent + rng.integers(-1, 2), 0, 5))
            x = gutter + indent * size * 2
            for _ in range(int(rng.integers(1, 7))):
                tok = _word(rng, _LAT) + ("(" if rng.random() < 0.2 else "")
                d.text((x, y), tok, fill=palette[int(rng.integers(len(palette)))], font=f)
                x += d.textlength(tok + " ", font=f)
                if x > w - 40:
                    break
        y, n = y + lh, n + 1
    return img


def _chat(rng, w, h):
    img = Image.new("RGB", (w, h), _col(rng, 215, 256))
    d = ImageDraw.Draw(img)
    mine, other = _col(rng, 60, 230), (255, 255, 255) if rng.random() < 0.7 else _col(rng, 200, 240)
    f = _pick_font(rng, rng.integers(11, 15))
    d.rectangle([0, 0, w, 48], fill=mine)
    d.ellipse([10, 8, 42, 40], fill=_col(rng))
    d.text((52, 14), _words(rng, 2), fill=(255, 255, 255), font=f)
    y = 60
    while y < h - 70:
        bw, nl = int(w * rng.uniform(0.3, 0.7)), int(rng.integers(1, 4))
        bh = nl * 18 + 14
        me = rng.random() < 0.5
        x = w - bw - 12 if me else 12
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=12, fill=mine if me else other)
        for k in range(nl):
            line = ""
            while d.textlength(line + " x", font=f) < bw - 24:
                line = (line + " " + _word(rng)).strip()
            d.text((x + 10, y + 7 + 18 * k), line, fill=(255, 255, 255) if me else (20, 20, 20), font=f)
        y += bh + int(rng.integers(6, 16))
    d.rectangle([0, h - 56, w, h], fill=(245, 245, 245))
    d.rounded_rectangle([12, h - 46, w - 64, h - 10], radius=16, fill=(255, 255, 255), outline=(200, 200, 200))
    d.ellipse([w - 54, h - 48, w - 12, h - 8], fill=mine)
    return img


def _form_chart(rng, w, h):
    img = Image.new("RGB", (w, h), _paper(rng))
    d = ImageDraw.Draw(img)
    m = int(w * 0.06)
    f = _pick_font(rng, rng.integers(11, 15))
    d.text((m, m), _words(rng, int(rng.integers(2, 5))), fill=(15, 15, 15), font=_pick_font(rng, 24))
    y = m + 50
    for _ in range(int(rng.integers(3, 7))):
        d.text((m, y), _words(rng, 2)[:20] + ":", fill=(40, 40, 40), font=f)
        if rng.random() < 0.5:
            d.line([(m + 170, y + 16), (w - m, y + 16)], fill=(80, 80, 80), width=1)
            d.text((m + 175, y), _words(rng, 3), fill=(20, 20, 120), font=f)
        else:
            for k in range(int(rng.integers(2, 5))):
                bx = m + 170 + k * 110
                d.rectangle([bx, y + 2, bx + 14, y + 16], outline=(60, 60, 60), width=1)
                if rng.random() < 0.4:
                    d.line([(bx + 2, y + 9), (bx + 6, y + 14), (bx + 13, y + 3)], fill=(20, 20, 20), width=2)
                d.text((bx + 20, y), _word(rng)[:8], fill=(40, 40, 40), font=f)
        y += 34
    cx0, cy0, cx1, cy1 = m + 30, y + 30, w - m, h - m
    if cy1 - cy0 > 80:
        d.line([(cx0, cy0), (cx0, cy1), (cx1, cy1)], fill=(30, 30, 30), width=2)
        nb = int(rng.integers(3, 12))
        bw = (cx1 - cx0) / nb
        cols = [_col(rng, 30, 230) for _ in range(int(rng.integers(1, 4)))]
        for k in range(nb):
            bh = (cy1 - cy0 - 10) * rng.uniform(0.1, 1.0)
            x0b, x1b = cx0 + k * bw + bw * 0.15, cx0 + (k + 1) * bw - bw * 0.15
            d.rectangle([x0b, cy1 - bh, x1b, cy1], fill=cols[k % len(cols)])
            d.text((cx0 + k * bw + bw * 0.2, cy1 + 4), _word(rng)[:5], fill=(50, 50, 50), font=_pick_font(rng, 10))
    return img


_DRAW = {"page": _page, "table": _table, "ui_light": _ui_light, "code_dark": _code_dark, "chat": _chat}
_DRAW["form_chart"] = _form_chart


def document_image(i: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng([seed, int(i), 11])
    kind = KINDS[int(i) % len(KINDS)]
    if kind in ("page", "form_chart") or (kind == "table" and rng.random() < 0.5):
        w = int(rng.integers(420, 640))
        h = int(w * rng.uniform(1.25, 1.45))
    elif kind == "chat" and rng.random() < 0.6:
        w = int(rng.integers(320, 420))
        h = int(w * rng.uniform(1.7, 2.1))
    else:
        w = int(rng.integers(560, 900))
        h = int(w * rng.uniform(0.55, 0.8))
    return np.asarray(_DRAW[kind](rng, w, h), dtype=np.uint8)
