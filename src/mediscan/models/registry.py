import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime

import torch

from mediscan.paths import get_paths

_PATHS = get_paths()
PROJECT_ROOT = str(_PATHS.root)
DATA_DIR = str(_PATHS.splits_root)
WEIGHTS_DIR = str(_PATHS.models_root)
ACTIVE_JSON = os.path.join(WEIGHTS_DIR, "active_model.json")
SPLIT_CSVS = ["strict_train.csv", "strict_val.csv", "strict_test.csv"]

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


def load_active():
    if not os.path.exists(ACTIVE_JSON):
        raise FileNotFoundError(f"Немає {ACTIVE_JSON}. Спершу зареєструй модель: mediscan promote run_XXX")
    with open(ACTIVE_JSON, encoding="utf-8") as f:
        return json.load(f)


def active_weights_path(info=None):
    info = info or load_active()
    return None if is_ensemble(info) else _abs(info["weights"])


def active_thresholds(info=None):
    info = info or load_active()
    thr = info.get("thresholds")
    if isinstance(thr, str):
        with open(_abs(thr), encoding="utf-8") as f:
            thr = json.load(f)
    return thr or {}


def active_threshold_sets(info=None) -> dict[str, dict[str, float]]:
    info = info or load_active()
    sets = {}
    if info.get("thresholds_sets") and info.get("thresholds_sets_run") == info.get("run"):
        sets = {k: dict(v) for k, v in info["thresholds_sets"].items() if v}
    base = active_thresholds(info)
    if base and "youden" not in sets:
        sets["youden"] = base
    return sets


def run_threshold_sets(run_dir) -> dict:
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


def active_calibration(info=None):
    from mediscan.evaluation.calibration import normalize_spec

    info = info or load_active()
    if info.get("calibration"):
        return normalize_spec(info["calibration"])
    if info.get("temperature") is not None:
        return normalize_spec(
            {"temperature": info["temperature"], "temperature_method": info.get("temperature_method")}
        )
    return None


def active_temperature(info=None):
    from mediscan.evaluation.calibration import temperature_vector

    spec = active_calibration(info)
    if spec is None or spec["method"] == "platt":
        return None
    return temperature_vector(spec["params"]["temperature"])


def run_calibration_extra(run_dir) -> dict:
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


run_temperature_extra = run_calibration_extra


def build_model(arch, weights_path, device=None):
    from mediscan.models.classifier import MIMICModel

    device = device or get_device()
    model = MIMICModel(model_name=arch, num_classes=14, pretrained=False)
    state = torch.load(_abs(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def is_ensemble(info) -> bool:
    return (info or {}).get("kind") == "ensemble"


def load_active_model(device=None):
    info = load_active()
    if is_ensemble(info):
        from mediscan.models.ensemble import EnsembleModel

        device = device or get_device()
        members = [build_model(m["arch"], m["weights"], device) for m in info["members"]]
        specs = [member_spec(m) for m in info["members"]]
        return EnsembleModel(members, [m["run"] for m in info["members"]], specs).to(device).eval(), info
    return build_model(info["arch"], info["weights"], device), info


def member_spec(m: dict):
    from mediscan.data.preprocess import spec_from_dict, spec_from_run

    if m.get("preprocess"):
        return spec_from_dict(m)
    rd = m.get("run_dir")
    if rd and os.path.isdir(_abs(rd)):
        return spec_from_run(_abs(rd))
    return spec_from_dict(m)


def active_specs(info=None) -> list:
    info = info or load_active()
    if is_ensemble(info):
        return [member_spec(m) for m in info["members"]]
    return [member_spec(info)]


def promote_ensemble(ens_dir, val_auroc, test_auroc=None, thresholds=None, extra=None):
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
                "preprocess": member_spec(m).to_dict(),
            }
        )
    previous = previous_model_entry(ens_dir)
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
        "img_size": sorted({m["preprocess"]["img_size"] for m in members}),
        "transforms": "per member: preprocess у members[*]",
        "thresholds": thresholds,
        "split_md5": split_hashes(),
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "previous_model": previous,
    }
    if extra:
        info.update(extra)
    with open(ACTIVE_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    print(f"Нова поточна модель: ансамбль {name} ({len(members)} членів) val={info['val_auroc']}")
    return info


def set_active(
    run_dir, arch, val_auroc, test_auroc=None, img_size=DEFAULT_IMG_SIZE, transforms=None, thresholds=None, extra=None
):
    src = os.path.join(_abs(run_dir), "best.pth")
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    previous = previous_model_entry(run_dir)
    from mediscan.data.preprocess import PreprocSpec, spec_from_run

    spec = spec_from_run(_abs(run_dir))
    if not os.path.exists(os.path.join(_abs(run_dir), "config.yaml")) and img_size:
        spec = PreprocSpec(img_size=int(img_size), is_xrv=arch == "xrv_densenet121")
    dst = os.path.join(WEIGHTS_DIR, f"active_{arch}.pth")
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
        "previous_model": previous,
    }
    if extra:
        info.update(extra)
    with open(ACTIVE_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    print(f"Нова поточна модель: {arch} ({info['run']}) val={info['val_auroc']} -> {_rel(dst)}")
    return info


def previous_model_entry(new_run_dir) -> dict | None:
    try:
        cur = load_active()
    except FileNotFoundError:
        return None
    if os.path.normpath(_abs(cur["run_dir"])) == os.path.normpath(_abs(str(new_run_dir))):
        return cur.get("previous_model")
    return {
        "run": cur.get("run"),
        "run_dir": cur.get("run_dir"),
        "arch": cur.get("arch"),
        "val_auroc": cur.get("val_auroc"),
        "kind": cur.get("kind", "single"),
    }


def update_active(remove=(), **fields):
    info = load_active()
    for k in remove:
        info.pop(k, None)
    info.update(fields)
    info["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with open(ACTIVE_JSON, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    return info


def run_split_md5(run_dir):
    mpath = os.path.join(_abs(run_dir), "metrics.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            md5 = json.load(f).get("split_md5")
        if md5:
            return md5
    try:
        active_info = load_active()
        if os.path.normpath(_abs(active_info["run_dir"])) == os.path.normpath(_abs(run_dir)):
            return active_info.get("split_md5")
    except FileNotFoundError:
        pass
    return None


def maybe_promote(run_dir, arch, val_auroc, **kwargs):
    try:
        current = load_active()
    except FileNotFoundError:
        current = None
    cur_val = (current or {}).get("val_auroc")
    if current and current.get("split_md5") != split_hashes():
        print(
            "Спліт змінився відносно поточної моделі, порівняння val некоректне, автопромоушн пропущено. "
            "Якщо цей ран треба зробити поточною моделлю: mediscan promote "
            f"{os.path.basename(os.path.normpath(run_dir))} --force"
        )
        return None
    if cur_val is None or val_auroc > cur_val:
        return set_active(run_dir, arch, val_auroc, **kwargs)
    print(f"Поточна модель лишається {current['arch']} ({current['run']}): val {cur_val:.4f} >= {val_auroc:.4f}")
    return None


LEGACY_RUNS = "legacy"


def iter_run_dirs(runs_root=None):
    runs_root = str(runs_root or get_paths().runs_root)
    for base in (runs_root, os.path.join(runs_root, LEGACY_RUNS)):
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            full = os.path.join(base, d)
            if os.path.isdir(full) and not d.startswith("_") and d != LEGACY_RUNS and not d.startswith("tensorboard"):
                yield full


def max_run_number(runs_root=None) -> int:
    import re

    runs_root = str(runs_root or get_paths().runs_root)
    names = [os.path.basename(d) for d in iter_run_dirs(runs_root)]
    smoke = os.path.join(runs_root, "_smoke")
    if os.path.isdir(smoke):
        names += os.listdir(smoke)
    nums = [int(m.group(1)) for n in names if (m := re.match(r"^run_(\d{3})(?:_|$)", n))]
    return max(nums, default=0)


def find_run_dir(run: str, runs_root=None):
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
        raise FileNotFoundError(f"Немає рану {run!r} у {runs_root or get_paths().runs_root}")
    raise ValueError(f"Неоднозначне ім'я рану {run!r}: {[os.path.basename(d) for d in exact + matches]}")


def nlp_config_path():
    return os.path.join(WEIGHTS_DIR, "nlp", "nlp_config.json")


def _check_not_worse(val, force):
    try:
        cur = load_active()
    except FileNotFoundError:
        return
    if not force and cur.get("val_auroc") is not None and val <= cur["val_auroc"]:
        raise ValueError(
            f"Поточна модель {cur['arch']} ({cur['run']}) має val {cur['val_auroc']} >= {val}. "
            "Потрібен force=True, якщо все одно треба."
        )


def promote_run(run, arch=None, from_weights=None, val_auroc=None, test_auroc=None, force=False, runs_root=None):
    run_dir = find_run_dir(run, runs_root)
    metrics = {}
    mpath = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            metrics = json.load(f)
    if os.path.exists(os.path.join(run_dir, "members.json")):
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
            raise FileExistsError(f"{best} уже існує, не перезаписую")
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
    return set_active(run_dir, arch, val, test, img_size=img_size, thresholds=thresholds, extra=extra or None)
