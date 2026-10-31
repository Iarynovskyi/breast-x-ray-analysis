"""
Реєстр моделей: хто зараз «чемпіон» і звідки брати його ваги/пороги.

weights/champion.json — єдине джерело правди для API, порогів, NLP та оцінок:
    {arch, run, weights, val_auroc, test_auroc, img_size, transforms, thresholds, ...}

Ваги кожного рану лежать у data/experiments/run_XXX/best.pth і ніколи не перезаписуються.
Чемпіон копіюється в weights/champion_<arch>.pth.
"""

import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime

import torch

from mediscan.paths import get_paths

_PATHS = get_paths()
# Шляхи в champion.json зберігаються відносно кореня проєкту (BE/), як і раніше.
PROJECT_ROOT = str(_PATHS.root)
DATA_DIR = str(_PATHS.splits_root)  # strict_*.csv (split_md5)
WEIGHTS_DIR = str(_PATHS.models_root)
CHAMPION_JSON = os.path.join(WEIGHTS_DIR, "champion.json")
SPLIT_CSVS = ["strict_train.csv", "strict_val.csv", "strict_test.csv"]

# Опис трансформ, якими користуються main.get_transforms (для документації в json)
DEFAULT_IMG_SIZE = 256
DEFAULT_TRANSFORMS = "main.get_transforms: LongestMaxSize256+Pad, CLAHE, ImageNet Normalize"
XRV_TRANSFORMS = "main.get_transforms(is_xrv): LongestMaxSize256+Pad, CenterCrop224, uint8"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def split_hashes():
    """md5 трьох спліт-CSV — щоб бачити, чи рани порівнянні між собою."""
    out = {}
    for name in SPLIT_CSVS:
        p = os.path.join(DATA_DIR, name)
        out[name] = file_md5(p) if os.path.exists(p) else None
    return out


def git_commit_hash():
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}" if sha else None
    except Exception:
        return None


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _rel(path):
    try:
        return os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
    except ValueError:
        return path


def load_champion():
    if not os.path.exists(CHAMPION_JSON):
        raise FileNotFoundError(
            f"Немає {CHAMPION_JSON}. Спершу зареєструй чемпіона: python promote_champion.py --run run_XXX"
        )
    with open(CHAMPION_JSON, encoding="utf-8") as f:
        return json.load(f)


def champion_weights_path(info=None):
    """Ваги одиночного чемпіона (для ансамблю — None: ваги в info["members"])."""
    info = info or load_champion()
    return None if is_ensemble(info) else _abs(info["weights"])


def champion_thresholds(info=None):
    """Пороги чемпіона (рахуються на val того самого рану). Фолбек — 0.5."""
    info = info or load_champion()
    thr = info.get("thresholds")
    if isinstance(thr, str):
        with open(_abs(thr), encoding="utf-8") as f:
            thr = json.load(f)
    return thr or {}


def champion_threshold_sets(info=None) -> dict[str, dict[str, float]]:
    """Набори порогів чемпіона {метод: {клас: поріг}} (youden | f1 | spec90; 29.10).

    `thresholds_sets` у champion.json приймається лише якщо `thresholds_sets_run` == поточний ран (захист від
    наборів попереднього чемпіона). `youden` завжди є: це поле `thresholds` (так було й раніше).
    """
    info = info or load_champion()
    sets = {}
    if info.get("thresholds_sets") and info.get("thresholds_sets_run") == info.get("run"):
        sets = {k: dict(v) for k, v in info["thresholds_sets"].items() if v}
    base = champion_thresholds(info)
    if base and "youden" not in sets:
        sets["youden"] = base
    return sets


def run_threshold_sets(run_dir) -> dict:
    """thresholds{,_f1,_spec90}.json рану -> поля champion.json (для promote). Порожньо, якщо немає f1/spec90."""
    sets = {}
    files = {"youden": "thresholds.json", "f1": "thresholds_f1.json", "spec90": "thresholds_spec90.json"}
    for method, fname in files.items():
        path = os.path.join(_abs(run_dir), fname)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                sets[method] = json.load(f)
    if not ({"f1", "spec90"} & set(sets)):
        return {}
    return {"thresholds_sets": sets, "thresholds_sets_run": os.path.basename(os.path.normpath(_abs(run_dir)))}


def champion_calibration(info=None):
    """Калібрування чемпіона {"method", "params"} або None (некалібрований -> sigmoid без змін).

    Читає новий формат (поле `calibration`) і старий (`temperature` + `temperature_method`, до 26.10).
    """
    from mediscan.evaluation.calibration import normalize_spec

    info = info or load_champion()
    if info.get("calibration"):
        return normalize_spec(info["calibration"])
    if info.get("temperature") is not None:
        return normalize_spec(
            {"temperature": info["temperature"], "temperature_method": info.get("temperature_method")}
        )
    return None


def champion_temperature(info=None):
    """Сумісність: вектор T чемпіона (None для Platt або некаліброваного)."""
    from mediscan.evaluation.calibration import temperature_vector

    spec = champion_calibration(info)
    if spec is None or spec["method"] == "platt":
        return None
    return temperature_vector(spec["params"]["temperature"])


def run_calibration_extra(run_dir) -> dict:
    """Поля для champion.json з <run_dir>/temperature.json (порожньо, якщо ран не калібровано)."""
    from mediscan.evaluation.calibration import boundary_warnings, normalize_spec

    p = os.path.join(_abs(run_dir), "temperature.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        t = json.load(f)
    spec = normalize_spec(t)
    if spec is None:
        return {}
    return {
        "calibration": spec,
        "ece_mean_crossfit": round(t["mean"]["ece_after_crossfit"], 4),
        "ece_mean_before": round(t["mean"]["ece_before"], 4),
        "calibration_warnings": boundary_warnings(spec),
    }


run_temperature_extra = run_calibration_extra  # стара назва (пайплайн до 26.10)


def build_model(arch, weights_path, device=None):
    """Створює MIMICModel і вантажить ваги СТРОГО (strict=True)."""
    from mediscan.models.classifier import MIMICModel

    device = device or get_device()
    model = MIMICModel(model_name=arch, num_classes=14, pretrained=False)
    state = torch.load(_abs(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def is_ensemble(info) -> bool:
    return (info or {}).get("kind") == "ensemble"


def load_champion_model(device=None):
    """Модель чемпіона: MIMICModel або (kind=ensemble) EnsembleModel, що усереднює логіти членів."""
    info = load_champion()
    if is_ensemble(info):
        from mediscan.models.ensemble import EnsembleModel

        device = device or get_device()
        members = [build_model(m["arch"], m["weights"], device) for m in info["members"]]
        specs = [member_spec(m) for m in info["members"]]
        return EnsembleModel(members, [m["run"] for m in info["members"]], specs).to(device).eval(), info
    return build_model(info["arch"], info["weights"], device), info


def member_spec(m: dict):
    """PreprocSpec члена ансамблю / чемпіона: поле `preprocess`, інакше config.yaml його рану, інакше дефолт 256."""
    from mediscan.data.preprocess import spec_from_dict, spec_from_run

    if m.get("preprocess"):
        return spec_from_dict(m)
    rd = m.get("run_dir")
    if rd and os.path.isdir(_abs(rd)):
        return spec_from_run(_abs(rd))
    return spec_from_dict(m)


def champion_specs(info=None) -> list:
    """Специфікації входу чемпіона: [spec] для одиночного, по одній на члена для ансамблю."""
    info = info or load_champion()
    if is_ensemble(info):
        return [member_spec(m) for m in info["members"]]
    return [member_spec(info)]


def promote_ensemble(ens_dir, val_auroc, test_auroc=None, thresholds=None, extra=None):
    """Ансамбль -> champion.json (kind=ensemble, members). Ваги членів КОПІЮЮТЬСЯ в models/ensemble/<ens>/
    (нічого не перезаписується; оригінали лишаються в runs/<член>/best.pth)."""
    with open(os.path.join(_abs(ens_dir), "members.json"), encoding="utf-8") as f:
        spec = json.load(f)
    name = os.path.basename(os.path.normpath(ens_dir))
    dst_dir = os.path.join(WEIGHTS_DIR, "ensemble", name)
    os.makedirs(dst_dir, exist_ok=True)
    members = []
    for m in spec["members"]:
        src = _abs(m["weights"]) if m.get("weights") else os.path.join(_abs(m["run_dir"]), "best.pth")
        if not os.path.exists(src):
            raise FileNotFoundError(f"Немає ваг члена {m['run']}: {src}")
        dst = os.path.join(dst_dir, f"{m['run']}.pth")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        md5 = file_md5(dst)
        if m.get("weights_md5") and md5 != m["weights_md5"]:
            raise ValueError(
                f"md5 ваг {m['run']} не збігається з members.json: ваги змінились після створення ансамблю"
            )
        members.append(
            {
                "run": m["run"],
                "run_dir": m["run_dir"],
                "arch": m["arch"],
                "weights": _rel(dst),
                "weights_md5": md5,
                "preprocess": member_spec(m).to_dict(),  # свій img_size / CLAHE для кожного члена
            }
        )
    previous = previous_champion_entry(ens_dir)
    info = {
        "kind": "ensemble",
        "arch": "ensemble",
        "run": name,
        "run_dir": _rel(_abs(ens_dir)),
        "weights": None,
        "members": members,
        "combine": spec.get("combine", "mean_raw_logits"),
        "val_auroc": None if val_auroc is None else round(float(val_auroc), 4),
        "test_auroc": None if test_auroc is None else round(float(test_auroc), 4),
        "img_size": sorted({m["preprocess"]["img_size"] for m in members}),  # довідково; вхід — по членах
        "transforms": "per member: preprocess у members[*]",
        "thresholds": thresholds,
        "split_md5": split_hashes(),
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "previous_champion": previous,
    }
    if extra:
        info.update(extra)
    with open(CHAMPION_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    print(f"🏆 Новий чемпіон — ансамбль {name} ({len(members)} членів) val={info['val_auroc']}")
    return info


def promote_to_champion(
    run_dir, arch, val_auroc, test_auroc=None, img_size=DEFAULT_IMG_SIZE, transforms=None, thresholds=None, extra=None
):
    """
    Копіює run_dir/best.pth -> weights/champion_<arch>.pth і пише weights/champion.json.
    Оригінал у run_dir залишається, тож нічого не втрачається.
    """
    src = os.path.join(_abs(run_dir), "best.pth")
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    previous = previous_champion_entry(run_dir)
    from mediscan.data.preprocess import PreprocSpec, spec_from_run

    # препроцесинг — з config.yaml рану (run_047: 384 px); img_size-аргумент — лише для ранів без config
    spec = spec_from_run(_abs(run_dir))
    if not os.path.exists(os.path.join(_abs(run_dir), "config.yaml")) and img_size:
        spec = PreprocSpec(img_size=int(img_size), is_xrv=arch == "xrv_densenet121")
    dst = os.path.join(WEIGHTS_DIR, f"champion_{arch}.pth")
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)

    info = {
        "arch": arch,
        "run": os.path.basename(os.path.normpath(run_dir)),
        "run_dir": _rel(_abs(run_dir)),
        "weights": _rel(dst),
        "weights_md5": file_md5(dst),
        "val_auroc": None if val_auroc is None else round(float(val_auroc), 4),
        "test_auroc": None if test_auroc is None else round(float(test_auroc), 4),
        "img_size": spec.img_size,
        "preprocess": spec.to_dict(),
        "transforms": transforms
        or (XRV_TRANSFORMS if arch == "xrv_densenet121" else DEFAULT_TRANSFORMS.replace("256", str(spec.img_size))),
        "thresholds": thresholds,
        "split_md5": split_hashes(),
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "previous_champion": previous,
    }
    if extra:
        info.update(extra)
    with open(CHAMPION_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    print(f"🏆 Новий чемпіон: {arch} ({info['run']}) val={info['val_auroc']} -> {_rel(dst)}")
    return info


def previous_champion_entry(new_run_dir) -> dict | None:
    """Хто був чемпіоном до промоушну new_run_dir (для звіту: Δ до попереднього чемпіона).

    Повторний промоушн того самого рану зберігає вже записаного попередника.
    """
    try:
        cur = load_champion()
    except FileNotFoundError:
        return None
    if os.path.normpath(_abs(cur["run_dir"])) == os.path.normpath(_abs(str(new_run_dir))):
        return cur.get("previous_champion")
    return {
        "run": cur.get("run"),
        "run_dir": cur.get("run_dir"),
        "arch": cur.get("arch"),
        "val_auroc": cur.get("val_auroc"),
        "kind": cur.get("kind", "single"),
    }


def update_champion(remove=(), **fields):
    """Оновлює поля в champion.json (напр. перераховані пороги), не чіпаючи ваги. remove — застарілі ключі."""
    info = load_champion()
    for k in remove:
        info.pop(k, None)
    info.update(fields)
    info["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with open(CHAMPION_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    return info


def run_split_md5(run_dir):
    """md5 сплітів, на яких тренувався ран: з metrics.json (нові рани) або з champion.json."""
    mpath = os.path.join(_abs(run_dir), "metrics.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            md5 = json.load(f).get("split_md5")
        if md5:
            return md5
    try:
        champ = load_champion()
        if os.path.normpath(_abs(champ["run_dir"])) == os.path.normpath(_abs(run_dir)):
            return champ.get("split_md5")
    except FileNotFoundError:
        pass
    return None


def maybe_promote(run_dir, arch, val_auroc, **kwargs):
    """Робить ран чемпіоном, лише якщо його val AUROC кращий (рішення тільки по val)."""
    try:
        current = load_champion()
    except FileNotFoundError:
        current = None
    cur_val = (current or {}).get("val_auroc")
    if current and current.get("split_md5") != split_hashes():
        print(
            "⚠️ Спліт змінився відносно чемпіона — порівняння val некоректне, автопромоушн пропущено. "
            "Якщо цей ран треба зробити чемпіоном: mediscan promote "
            f"{os.path.basename(os.path.normpath(run_dir))} --force"
        )
        return None
    if cur_val is None or val_auroc > cur_val:
        return promote_to_champion(run_dir, arch, val_auroc, **kwargs)
    print(f"ℹ️ Чемпіон лишається {current['arch']} ({current['run']}): val {cur_val:.4f} >= {val_auroc:.4f}")
    return None


LEGACY_RUNS = "legacy"  # runs/legacy/: мігровані рани до фази 5 (run_001…037 тощо)


def iter_run_dirs(runs_root=None):
    """Теки ранів: <runs_root>/* і <runs_root>/legacy/* (без службових _smoke, _eval і самої legacy)."""
    runs_root = str(runs_root or get_paths().runs_root)
    for base in (runs_root, os.path.join(runs_root, LEGACY_RUNS)):
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            full = os.path.join(base, d)
            if os.path.isdir(full) and not d.startswith("_") and d != LEGACY_RUNS and not d.startswith("tensorboard"):
                yield full


def max_run_number(runs_root=None) -> int:
    """Найбільший використаний номер run_NNN: runs/, runs/legacy/ і runs/_smoke/ (там лежить старий run_038)."""
    import re

    runs_root = str(runs_root or get_paths().runs_root)
    names = [os.path.basename(d) for d in iter_run_dirs(runs_root)]
    smoke = os.path.join(runs_root, "_smoke")
    if os.path.isdir(smoke):
        names += os.listdir(smoke)
    nums = [int(m.group(1)) for n in names if (m := re.match(r"^run_(\d{3})(?:_|$)", n))]
    return max(nums, default=0)


def find_run_dir(run: str, runs_root=None):
    """`run_037` або `run_039_convnext_small_baseline` або шлях -> абсолютна папка рану (шукає й у runs/legacy)."""
    if os.path.isdir(run):
        return os.path.abspath(run)
    dirs = list(iter_run_dirs(runs_root))
    exact = [d for d in dirs if os.path.basename(d) == run]
    if len(exact) == 1:
        return exact[0]
    matches = [d for d in dirs if os.path.basename(d).startswith(run + "_")]
    if len(matches) == 1:
        return matches[0]
    if not matches and not exact:
        raise FileNotFoundError(f"Немає рану {run!r} у {runs_root or get_paths().runs_root} (і legacy/)")
    raise ValueError(f"Неоднозначне ім'я рану {run!r}: {[os.path.basename(d) for d in exact + matches]}")


def nlp_config_path():
    return os.path.join(WEIGHTS_DIR, "nlp", "nlp_config.json")


def _check_not_worse(val, force):
    try:
        cur = load_champion()
    except FileNotFoundError:
        return
    if not force and cur.get("val_auroc") is not None and val <= cur["val_auroc"]:
        raise ValueError(
            f"Поточний чемпіон {cur['arch']} ({cur['run']}) має val {cur['val_auroc']} >= {val}. "
            "Потрібен force=True, якщо все одно треба."
        )


def promote_run(run, arch=None, from_weights=None, val_auroc=None, test_auroc=None, force=False, runs_root=None):
    """Ручна реєстрація чемпіона з наявного рану (логіка колишнього promote_champion.py).

    from_weights: для старих ранів без run_dir/best.pth — файл КОПІЮЄТЬСЯ в run_dir/best.pth.
    """
    run_dir = find_run_dir(run, runs_root)
    metrics = {}
    mpath = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            metrics = json.load(f)
    if os.path.exists(os.path.join(run_dir, "members.json")):  # ансамбль (mediscan ensemble)
        val = val_auroc if val_auroc is not None else (metrics.get("val_summary") or {}).get("macro_auroc_14")
        if val is None:
            raise ValueError("Немає val AUROC ансамблю в metrics.json")
        _check_not_worse(val, force)
        if (metrics.get("split_md5") or split_hashes()) != split_hashes():
            raise ValueError("Ансамбль пораховано на іншому спліті, ніж поточні strict_*.csv")
        thr = None
        tpath = os.path.join(run_dir, "thresholds.json")
        if os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as f:
                thr = json.load(f)
        extra = {**run_calibration_extra(run_dir), **run_threshold_sets(run_dir)}
        return promote_ensemble(run_dir, val, test_auroc, thresholds=thr, extra=extra or None)
    arch = arch or metrics.get("model_name")
    if not arch:
        raise ValueError("Не вдалося визначити архітектуру: передай arch")

    best = os.path.join(run_dir, "best.pth")
    if from_weights:
        if os.path.exists(best):
            raise FileExistsError(f"{best} уже існує — не перезаписую")
        shutil.copy2(_abs(from_weights), best)

    cv = metrics.get("cv_metrics") or {}
    val = val_auroc if val_auroc is not None else (max(cv["val_auroc"]) if cv.get("val_auroc") else None)
    test = test_auroc if test_auroc is not None else cv.get("final_test_auroc")
    if val is None:
        raise ValueError("Немає val AUROC: передай val_auroc")
    _check_not_worse(val, force)

    thr_path = os.path.join(run_dir, "thresholds.json")
    thresholds = None
    if os.path.exists(thr_path):
        with open(thr_path, encoding="utf-8") as f:
            thresholds = json.load(f)
    img_size = (metrics.get("config") or {}).get("img_size", DEFAULT_IMG_SIZE)
    extra = {**run_calibration_extra(run_dir), **run_threshold_sets(run_dir)}
    return promote_to_champion(run_dir, arch, val, test, img_size=img_size, thresholds=thresholds, extra=extra or None)
