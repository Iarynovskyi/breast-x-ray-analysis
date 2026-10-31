"""Синтетичні «фото-артефакти»: знімок, сфотографований телефоном з екрана / плівки, пересжатий, обрізаний тощо.

Одні й ті самі функції використовуються:
- у тесті стійкості (`mediscan robustness`, evaluation/robustness.py) — ДЕТЕРМІНОВАНО: рівень сили фіксований,
  випадкові параметри (кут, напрям, зсув кутів) — з генератора, засіяного (індекс знімка, спотворення, рівень),
  тож кожна модель і кожен член ансамблю бачать ідентичний спотворений знімок;
- у train-аугментаціях профілю `data.aug_profile: photo` (PhotoDistort) — рівень випадковий з ПОМІРНОГО
  діапазону (слабший за найсильніші рівні тесту), з імовірністю p кожне.

Усі функції: RGB uint8 [H, W, 3] -> RGB uint8 (розмір може змінитися лише в crop). Спотворення застосовується
ДО eval-препроцесингу (LongestMaxSize + Pad + CLAHE + Normalize), як і в реальному житті: користувач
завантажує вже зіпсоване фото, а застосунок робить свій звичайний препроцесинг.

Це синтетика, а не справжні фото: муар, відблиски екрана, нерівномірне освітлення і кольорові зсуви реальних
камер змодельовані дуже грубо або не змодельовані зовсім (обмеження — docs/experiments.md, «Узагальнення»).
"""

from __future__ import annotations

import zlib

import cv2
import numpy as np

# ---------------------------------------------------------------- окремі спотворення


def perspective(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Кут фотографування: кожен кут зображення зсувається випадково до strength * розміру (0.04 ≈ легкий нахил)."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    jitter = rng.uniform(0, strength, size=(4, 2)) * np.float32([w, h])
    # кути зсуваються всередину кадру (як при фото під кутом: зображення стає трапецією)
    sign = np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    dst = (src + sign * jitter).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def gaussian_blur(img: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Розфокус: sigma у пікселях (для знімка ~256 px по довшій стороні; більші знімки — пропорційно)."""
    s = sigma * max(img.shape[:2]) / 256.0
    return cv2.GaussianBlur(img, (0, 0), sigmaX=s, sigmaY=s)


def motion_blur(img: np.ndarray, length: float, rng: np.random.Generator) -> np.ndarray:
    """Змазування при русі камери: лінійне ядро довжиною length px (на 256 px) під випадковим кутом."""
    k = max(3, round(length * max(img.shape[:2]) / 256.0) | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(float(kernel.sum()), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def jpeg(img: np.ndarray, quality: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Повторне JPEG-стиснення (месенджери, скриншоти) з якістю quality."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def gamma(img: np.ndarray, g: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Гамма: g < 1 — світліше (пересвічене фото), g > 1 — темніше."""
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def brightness_contrast(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Знижений контраст + зсув яскравості (фото з монітора: «вимитий» сірий). strength 0..1."""
    alpha = 1.0 - 0.6 * strength  # контраст
    beta = float(rng.choice([-1.0, 1.0])) * 60.0 * strength  # яскравість ±
    mean = float(img.mean())
    out = (img.astype(np.float32) - mean) * alpha + mean + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Шум сенсора камери: гаусів, однаковий у трьох каналах (знімок лишається сірим), sigma у рівнях 0..255."""
    n = rng.normal(0.0, sigma, size=img.shape[:2]).astype(np.float32)[..., None]
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def rotate(img: np.ndarray, degrees: float, rng: np.random.Generator) -> np.ndarray:
    """Поворот на ±degrees (знак випадковий), чорні кути."""
    h, w = img.shape[:2]
    angle = float(rng.choice([-1.0, 1.0])) * degrees
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def crop(img: np.ndarray, keep: float, rng: np.random.Generator) -> np.ndarray:
    """Обрізані краї: лишається частка keep по кожній осі, зсув вікна випадковий. Розмір зменшується
    (далі LongestMaxSize у препроцесингу масштабує, як і з реальним обрізаним фото)."""
    h, w = img.shape[:2]
    ch, cw = max(1, round(h * keep)), max(1, round(w * keep))
    y0 = int(rng.integers(0, h - ch + 1))
    x0 = int(rng.integers(0, w - cw + 1))
    return np.ascontiguousarray(img[y0 : y0 + ch, x0 : x0 + cw])


def lowres(img: np.ndarray, long_side: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Низька роздільність: зменшення до long_side px по довшій стороні і назад до початкового розміру."""
    h, w = img.shape[:2]
    scale = float(long_side) / max(h, w)
    if scale >= 1.0:
        return img
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def moire(img: np.ndarray, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Муар / сітка пікселів екрана (проста синтетика): дві синусоїдальні решітки під випадковими кутами
    з близькими періодами (2.5–5 px на 256 px), амплітуда amplitude у рівнях 0..255."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    scale = max(h, w) / 256.0
    pattern = np.zeros((h, w), np.float32)
    for _ in range(2):
        theta = float(rng.uniform(0, np.pi))
        period = float(rng.uniform(2.5, 5.0)) * scale
        phase = float(rng.uniform(0, 2 * np.pi))
        pattern += np.sin(2 * np.pi * (xx * np.cos(theta) + yy * np.sin(theta)) / period + phase)
    out = img.astype(np.float32) + (amplitude / 2.0) * pattern[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


DISTORTIONS = {
    "perspective": perspective,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "jpeg": jpeg,
    "gamma": gamma,
    "brightness_contrast": brightness_contrast,
    "noise": noise,
    "rotate": rotate,
    "crop": crop,
    "lowres": lowres,
    "moire": moire,
}

# Рівні для тесту стійкості (слабкий -> сильний). gamma — два напрями (світліше / темніше), а не «сила».
ROBUSTNESS_LEVELS: dict[str, tuple[float, ...]] = {
    "perspective": (0.04, 0.08, 0.12),
    "gaussian_blur": (1.0, 2.0, 3.0),
    "motion_blur": (5.0, 9.0, 13.0),
    "jpeg": (70.0, 50.0, 30.0),
    "gamma": (0.6, 1.6),
    "brightness_contrast": (0.3, 0.6),
    "noise": (5.0, 10.0, 20.0),
    "rotate": (5.0, 10.0, 15.0),
    "crop": (0.9, 0.85, 0.8),
    "lowres": (160.0, 128.0, 96.0),
    "moire": (8.0, 16.0),
}

# Помірні діапазони для train (профіль photo): (min, max, p). Свідомо слабші за найсильніші рівні тесту,
# щоб модель не «вивчила» самі тестові спотворення, а тест лишався чесною перевіркою.
# Увесь блок застосовується з імовірністю PHOTO_BLOCK_P (data.aug_photo_p): інакше з p 0.3–0.5 на кожне з 11
# спотворень майже кожен знімок мав би 3–4 артефакти одночасно і модель втратила б якість на чистих знімках.
PHOTO_BLOCK_P = 0.5
PHOTO_TRAIN: dict[str, tuple[float, float, float]] = {
    "perspective": (0.0, 0.08, 0.3),
    "gaussian_blur": (0.3, 1.5, 0.3),
    "motion_blur": (3.0, 7.0, 0.3),
    "jpeg": (40.0, 90.0, 0.5),
    "gamma": (0.7, 1.4, 0.3),
    "brightness_contrast": (0.0, 0.4, 0.3),
    "noise": (0.0, 10.0, 0.3),
    "rotate": (0.0, 12.0, 0.3),
    "crop": (0.85, 1.0, 0.3),
    "lowres": (128.0, 256.0, 0.3),
    "moire": (0.0, 10.0, 0.3),
}


def seeded_rng(index: int, name: str, level: float, seed: int = 0) -> np.random.Generator:
    """Детермінований генератор для (знімок, спотворення, рівень): та сама картинка для будь-якої моделі."""
    key = zlib.crc32(f"{name}:{level:.4f}".encode())
    return np.random.default_rng([int(seed), int(index), int(key)])


def apply_distortion(img: np.ndarray, name: str, level: float, rng: np.random.Generator) -> np.ndarray:
    if name not in DISTORTIONS:
        raise ValueError(f"невідоме спотворення {name!r}; доступні {sorted(DISTORTIONS)}")
    return DISTORTIONS[name](img, level, rng)


# ---------------------------------------------------------------- train-аугментація (albumentations)

try:
    import albumentations as A

    class PhotoDistort(A.ImageOnlyTransform):
        """Одне спотворення з DISTORTIONS з випадковим рівнем з [lo, hi] (профіль photo)."""

        def __init__(self, name: str, lo: float, hi: float, p: float = 0.5):
            super().__init__(p=p)
            if name not in DISTORTIONS:
                raise ValueError(f"невідоме спотворення {name!r}")
            self.name, self.lo, self.hi = name, float(lo), float(hi)

        def get_params(self):
            return {"seed": int(self.py_random.randint(0, 2**31 - 1))}

        def apply(self, img, seed: int = 0, **params):
            rng = np.random.default_rng(seed)
            level = float(rng.uniform(self.lo, self.hi))
            if self.name == "jpeg":
                level = round(level)
            return apply_distortion(img, self.name, level, rng)

        def get_transform_init_args_names(self):
            return ("name", "lo", "hi")

except ImportError:  # pragma: no cover - albumentations є в робочому середовищі
    PhotoDistort = None  # type: ignore[assignment,misc]


def photo_train_ops(block_p: float = PHOTO_BLOCK_P) -> list:
    """Аугментації профілю photo (до LongestMaxSize, на сирому знімку): блок з імовірністю block_p, усередині
    кожне спотворення зі своєю p."""
    ops = [PhotoDistort(n, lo, hi, p) for n, (lo, hi, p) in PHOTO_TRAIN.items()]
    return [A.Sequential(ops, p=block_p)]
