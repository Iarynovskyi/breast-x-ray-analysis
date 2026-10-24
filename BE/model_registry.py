"""
Реєстр моделей: хто зараз «чемпіон» і звідки брати його ваги/пороги.

weights/champion.json — єдине джерело правди для API, порогів, NLP та оцінок:
    {arch, run, weights, val_auroc, test_auroc, img_size, transforms, thresholds, ...}

Ваги кожного рану лежать у data/experiments/run_XXX/best.pth і ніколи не перезаписуються.
Чемпіон копіюється в weights/champion_<arch>.pth.
"""
import os
import json
import shutil
import hashlib
import subprocess
from datetime import datetime

import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, 'weights')
CHAMPION_JSON = os.path.join(WEIGHTS_DIR, 'champion.json')
SPLIT_CSVS = ['strict_train.csv', 'strict_val.csv', 'strict_test.csv']

# Опис трансформ, якими користуються main.get_transforms (для документації в json)
DEFAULT_IMG_SIZE = 256
DEFAULT_TRANSFORMS = 'main.get_transforms: LongestMaxSize256+Pad, CLAHE, ImageNet Normalize'
XRV_TRANSFORMS = 'main.get_transforms(is_xrv): LongestMaxSize256+Pad, CenterCrop224, uint8'


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def split_hashes():
    """md5 трьох спліт-CSV — щоб бачити, чи рани порівнянні між собою."""
    out = {}
    for name in SPLIT_CSVS:
        p = os.path.join(PROJECT_ROOT, 'data', name)
        out[name] = file_md5(p) if os.path.exists(p) else None
    return out


def git_commit_hash():
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}" if sha else None
    except Exception:
        return None


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _rel(path):
    try:
        return os.path.relpath(path, PROJECT_ROOT).replace('\\', '/')
    except ValueError:
        return path


def load_champion():
    if not os.path.exists(CHAMPION_JSON):
        raise FileNotFoundError(
            f"Немає {CHAMPION_JSON}. Спершу зареєструй чемпіона: "
            f"python promote_champion.py --run run_XXX")
    with open(CHAMPION_JSON, 'r', encoding='utf-8') as f:
        return json.load(f)


def champion_weights_path(info=None):
    info = info or load_champion()
    return _abs(info['weights'])


def champion_thresholds(info=None):
    """Пороги чемпіона (рахуються на val того самого рану). Фолбек — 0.5."""
    info = info or load_champion()
    thr = info.get('thresholds')
    if isinstance(thr, str):
        with open(_abs(thr), 'r', encoding='utf-8') as f:
            thr = json.load(f)
    return thr or {}


def build_model(arch, weights_path, device=None):
    """Створює MIMICModel і вантажить ваги СТРОГО (strict=True)."""
    from cv_model import MIMICModel
    device = device or get_device()
    model = MIMICModel(model_name=arch, num_classes=14, pretrained=False)
    state = torch.load(_abs(weights_path), map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_champion_model(device=None):
    info = load_champion()
    return build_model(info['arch'], info['weights'], device), info


def promote_to_champion(run_dir, arch, val_auroc, test_auroc=None, img_size=DEFAULT_IMG_SIZE,
                        transforms=None, thresholds=None, extra=None):
    """
    Копіює run_dir/best.pth -> weights/champion_<arch>.pth і пише weights/champion.json.
    Оригінал у run_dir залишається, тож нічого не втрачається.
    """
    src = os.path.join(_abs(run_dir), 'best.pth')
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    dst = os.path.join(WEIGHTS_DIR, f'champion_{arch}.pth')
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)

    info = {
        'arch': arch,
        'run': os.path.basename(os.path.normpath(run_dir)),
        'run_dir': _rel(_abs(run_dir)),
        'weights': _rel(dst),
        'weights_md5': file_md5(dst),
        'val_auroc': None if val_auroc is None else round(float(val_auroc), 4),
        'test_auroc': None if test_auroc is None else round(float(test_auroc), 4),
        'img_size': img_size,
        'transforms': transforms or (XRV_TRANSFORMS if arch == 'xrv_densenet121' else DEFAULT_TRANSFORMS),
        'thresholds': thresholds,
        'split_md5': split_hashes(),
        'promoted_at': datetime.now().isoformat(timespec='seconds'),
    }
    if extra:
        info.update(extra)
    with open(CHAMPION_JSON, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    print(f"🏆 Новий чемпіон: {arch} ({info['run']}) val={info['val_auroc']} -> {_rel(dst)}")
    return info


def update_champion(**fields):
    """Оновлює поля в champion.json (напр. перераховані пороги), не чіпаючи ваги."""
    info = load_champion()
    info.update(fields)
    info['updated_at'] = datetime.now().isoformat(timespec='seconds')
    with open(CHAMPION_JSON, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    return info


def run_split_md5(run_dir):
    """md5 сплітів, на яких тренувався ран: з metrics.json (нові рани) або з champion.json."""
    mpath = os.path.join(_abs(run_dir), 'metrics.json')
    if os.path.exists(mpath):
        with open(mpath, 'r', encoding='utf-8') as f:
            md5 = json.load(f).get('split_md5')
        if md5:
            return md5
    try:
        champ = load_champion()
        if os.path.normpath(_abs(champ['run_dir'])) == os.path.normpath(_abs(run_dir)):
            return champ.get('split_md5')
    except FileNotFoundError:
        pass
    return None


def maybe_promote(run_dir, arch, val_auroc, **kwargs):
    """Робить ран чемпіоном, лише якщо його val AUROC кращий (рішення тільки по val)."""
    try:
        current = load_champion()
    except FileNotFoundError:
        current = None
    cur_val = (current or {}).get('val_auroc')
    if current and current.get('split_md5') != split_hashes():
        print("⚠️ Спліт змінився відносно чемпіона — порівняння val некоректне, автопромоушн пропущено. "
              "Якщо цей ран треба зробити чемпіоном: python promote_champion.py --run "
              f"{os.path.basename(os.path.normpath(run_dir))} --force")
        return None
    if cur_val is None or val_auroc > cur_val:
        return promote_to_champion(run_dir, arch, val_auroc, **kwargs)
    print(f"ℹ️ Чемпіон лишається {current['arch']} ({current['run']}): val {cur_val:.4f} >= {val_auroc:.4f}")
    return None
