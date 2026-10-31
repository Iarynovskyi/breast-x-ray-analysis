"""`mediscan doctor`: read-only перевірка проєкту (колишній _audit/audit_v2.py).

Нічого не пише в data/ і weights/. Результат: <logs_root>/doctor/doctor_<час>.json і код виходу
0 (усе гаразд) / 1 (є неочікувані збої або чемпіон не відтворює еталонний val AUROC).

Перевірки: середовище, імпорт усіх скриптів, сумісність ваг, XRV warm-start, дані, NLP,
старт API + запит, переоцінка чемпіона на val (test — лише з final=True, правило 7).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from mediscan.constants import CORE_12, LABELS
from mediscan.paths import ProjectPaths, get_paths
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

# Скрипти, які свідомо не імпортуються (мертвий код, P1-7), щоб doctor не «червонів» через них
TIMM_ARCHS = ("convnext_tiny", "convnextv2_tiny", "convnext_small", "densenet121", "efficientnet_b0", "resnet50")
DEFAULT_TOLERANCE = 0.0005


class Doctor:
    def __init__(
        self,
        paths: ProjectPaths | None = None,
        final: bool = False,
        tolerance: float = DEFAULT_TOLERANCE,
        reference_val_auroc: float | None = None,
        num_workers: int = 2,
        skip: tuple[str, ...] = (),
        device: str | None = None,
        skip_legacy_imports: bool = False,
    ):
        self.paths = paths or get_paths()
        self.device = device  # None = auto; "cpu" — коли GPU зайнята тренуванням
        self.skip_legacy_imports = skip_legacy_imports
        self.final = final
        self.tolerance = tolerance
        self.reference = reference_val_auroc
        self.num_workers = num_workers
        self.skip = set(skip)
        self.results: dict[str, Any] = {}

    # ------------------------------------------------------------------ runner
    def run_check(self, name: str, fn: Callable[[], Any]) -> None:
        if name in self.skip:
            self.results[name] = {"ok": None, "skipped": True}
            log.info("[%s] пропущено", name)
            return
        log.info("[%s] ...", name)
        t0 = time.time()
        try:
            res = fn()
            ok = not (isinstance(res, dict) and res.get("_failed"))
            self.results[name] = {"ok": ok, "result": res, "sec": round(time.time() - t0, 1)}
            log.info("[%s] %s (%.1f c)", name, "OK" if ok else "FAIL", time.time() - t0)
        except Exception as e:
            self.results[name] = {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-2500:],
                "sec": round(time.time() - t0, 1),
            }
            log.error("[%s] FAIL: %s: %s", name, type(e).__name__, e)

    def run(self) -> dict[str, Any]:
        t0 = time.time()
        root = str(self.paths.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        for name, fn in [
            ("env", self.check_env),
            ("imports", self.check_imports),
            ("weights_match", self.check_weights),
            ("xrv_warmstart", self.check_xrv_warmstart),
            ("data", self.check_data),
            ("nlp", self.check_nlp),
            ("api", self.check_api),
            ("champion_eval", self.check_champion),
        ]:
            self.run_check(name, fn)
        failed = [k for k, v in self.results.items() if v.get("ok") is False]
        self.results["_summary"] = {
            "ok": not failed,
            "failed": failed,
            "total_sec": round(time.time() - t0, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        return self.results

    def save(self) -> Path:
        out_dir = self.paths.logs_root / "doctor"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"doctor_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps(self.results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return out

    # ------------------------------------------------------------------ checks
    def check_env(self) -> dict[str, Any]:
        from mediscan.utils.env_capture import capture_env

        env = capture_env(self.paths.root)
        t = env["torch"]
        if t.get("cuda_available") and self.device != "cpu":
            import torch

            try:
                x = torch.randn(256, 256, device="cuda")
                (x @ x).sum().item()
                t["cuda_kernels_ok"] = True
            except Exception as e:  # типова ознака: torch без sm_120
                t["cuda_kernels_ok"] = f"NO: {e}"[:200]
                env["_failed"] = True
        missing = [p for p in ("fastapi", "grad-cam") if env["packages"].get(p) is None]
        env["missing_packages"] = missing
        if missing:
            env["_failed"] = True
        return env

    def check_imports(self) -> dict[str, Any]:
        """Усі модулі пакета mediscan мають імпортуватись (провал = збій). Легасі — лише інформативно."""
        import importlib
        import pkgutil

        import mediscan

        res: dict[str, str] = {}
        unexpected = []
        for m in pkgutil.walk_packages(mediscan.__path__, "mediscan."):
            if m.name in ("mediscan.__main__",):
                continue
            try:
                importlib.import_module(m.name)
                res[m.name] = "OK"
            except Exception as e:
                res[m.name] = f"FAIL: {type(e).__name__}: {e}"[:300]
                unexpected.append(m.name)
        legacy = {}
        root = self.paths.root
        for s in sorted(glob.glob(str(root / "legacy" / "**" / "*.py"), recursive=True)):
            sdir = os.path.dirname(s)
            code = (
                f"import sys,importlib.util; sys.path.insert(0, r'{root / 'legacy'}'); sys.path.insert(0, r'{sdir}'); "
                f"spec=importlib.util.spec_from_file_location('m', r'{s}'); m=importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(m)"
            )
            if self.skip_legacy_imports:
                break
            p = subprocess.run(
                [sys.executable, "-c", code],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            err = (p.stderr.strip().splitlines() or [""])[-1][:200]
            legacy[os.path.relpath(s, root)] = "OK" if p.returncode == 0 else f"FAIL (legacy, не блокує): {err}"
        out: dict[str, Any] = {"package": res, "unexpected_failures": unexpected, "legacy_info": legacy}
        if unexpected:
            out["_failed"] = True
        return out

    def check_weights(self) -> dict[str, Any]:
        import torch

        from mediscan.models.classifier import MIMICModel

        templates = {a: MIMICModel(model_name=a, pretrained=False).state_dict() for a in TIMM_ARCHS}
        out: dict[str, Any] = {}
        for w in sorted([*self.paths.models_root.glob("*.pth"), *self.paths.models_root.glob("legacy/*.pth")]):
            try:
                sd = torch.load(w, map_location="cpu", weights_only=True)
            except Exception as e:
                out[w.relative_to(self.paths.models_root).as_posix()] = f"LOAD FAIL {type(e).__name__}: {e}"[:200]
                continue
            keys = set(sd)
            matches = [
                a for a, t in templates.items() if set(t) == keys and all(t[k].shape == sd[k].shape for k in keys)
            ]
            info: dict[str, Any] = {"n_keys": len(keys), "matches": matches}
            if any(k.startswith("xrv_model") for k in keys):
                info["looks_like"] = "xrv_densenet121"
            out[w.relative_to(self.paths.models_root).as_posix()] = info
        champ = self.paths.models_root / "champion.json"
        if champ.exists():
            c = json.loads(champ.read_text(encoding="utf-8"))
            if c.get("kind") == "ensemble":  # ансамбль: кожен член має відповідати своїй архітектурі
                res = {}
                for m in c["members"]:
                    try:
                        sd = torch.load(self.paths.root / m["weights"], map_location="cpu", weights_only=True)
                        t = templates.get(m["arch"]) or MIMICModel(model_name=m["arch"], pretrained=False).state_dict()
                        res[m["run"]] = set(sd) == set(t) and all(t[k].shape == sd[k].shape for k in t)
                    except Exception as e:
                        res[m["run"]] = f"LOAD FAIL {type(e).__name__}"
                ok = all(v is True for v in res.values())
                out["_champion"] = {"kind": "ensemble", "members": res, "arch_matches_weights": ok}
            else:
                name = Path(c["weights"]).name
                ok = c["arch"] in (out.get(name) or {}).get("matches", [])
                out["_champion"] = {"arch": c["arch"], "weights": c["weights"], "arch_matches_weights": ok}
            if not ok:
                out["_failed"] = True
        return out

    def check_xrv_warmstart(self) -> dict[str, Any]:
        import torch

        from mediscan.models.classifier import MIMICModel

        m = MIMICModel(model_name="xrv_densenet121", pretrained=True)
        i_our, i_x = LABELS.index("Cardiomegaly"), list(m.xrv_model.pathologies).index("Cardiomegaly")
        same = bool(torch.allclose(m.classifier[1].weight[i_our], m.xrv_model.classifier.weight[i_x]))
        return {"warm_start_weights_survive_init": same, **({} if same else {"_failed": True})}

    def check_data(self) -> dict[str, Any]:
        import pandas as pd

        d: dict[str, Any] = {}
        missing_total = 0
        master = self.paths.split("mini_metadata_labels_final.csv")
        if master.exists():
            mdf = pd.read_csv(master, usecols=["jpg_path"])
            found = int(mdf["jpg_path"].map(lambda p: self.paths.image_path(p).exists()).sum())
            d["master_images"] = {"rows": len(mdf), "found": found, "images_root": str(self.paths.images_root)}
            missing_total += len(mdf) - found
        for s in ("strict_train", "strict_val", "strict_test"):
            df = pd.read_csv(self.paths.split(f"{s}.csv"))
            exists = df["jpg_path"].map(lambda p: self.paths.image_path(p).exists())
            n_missing = int((~exists).sum())
            missing_total += n_missing
            d[s] = {
                "rows": len(df),
                "patients": int(df["subject_id"].nunique()),
                "missing_files": n_missing,
                "uncertain_-1": int((df[list(LABELS)] == -1).sum().sum()),
            }
        tr, va, te = (
            set(pd.read_csv(self.paths.split(f"strict_{s}.csv"))["subject_id"]) for s in ("train", "val", "test")
        )
        d["patient_overlap"] = {"train_val": len(tr & va), "train_test": len(tr & te), "val_test": len(va & te)}
        gold = self.paths.raw("mimic-cxr-2.1.0-test-set-labeled.csv")
        if gold.exists():
            off = pd.read_csv(gold)
            tr_studies = set(pd.read_csv(self.paths.split("strict_train.csv"))["study_id"])
            d["official_gold_test"] = {
                "studies": len(off),
                "leaked_into_our_train": int(off.study_id.isin(tr_studies).sum()),
            }
        from mediscan.utils.hashing import files_md5

        d["split_md5"] = files_md5(self.paths.splits_root)
        if missing_total or any(d["patient_overlap"].values()):
            d["_failed"] = True
        return d

    def check_nlp(self) -> dict[str, Any]:
        import torch

        from mediscan.models.captioner import Vocabulary

        nlp_dir = self.paths.models_root / "nlp"
        cfg = json.loads((nlp_dir / "nlp_config.json").read_text(encoding="utf-8"))
        v = Vocabulary.load(nlp_dir / cfg.get("vocab_file", "vocab.json"))
        sd = torch.load(self.paths.root / cfg["weights"], map_location="cpu", weights_only=True)
        out = {
            "vocab_file": cfg.get("vocab_file", "vocab.json"),
            "sos_prefix": cfg.get("sos_prefix", 1),
            "vocab_now": len(v),
            "vocab_in_weights": int(sd["decoder.embed.weight"].shape[0]),
            "encoder_arch": cfg["encoder_arch"],
        }
        if out["vocab_now"] != out["vocab_in_weights"]:
            out["_failed"] = True
        return out

    def check_api(self) -> dict[str, Any]:
        import pandas as pd
        from fastapi.testclient import TestClient

        from mediscan.api.app import create_app, load_settings

        row = pd.read_csv(self.paths.split("strict_val.csv")).iloc[0]
        img = self.paths.image_path(row["jpg_path"]).read_bytes()
        settings = load_settings()
        if self.device:
            settings["device"] = self.device
        with TestClient(create_app(settings=settings)) as c:
            r0 = c.get("/api/health")
            r1 = c.post("/api/analyze", files={"file": ("x.jpg", img, "image/jpeg")})
            r2 = c.post("/api/heatmap", files={"file": ("x.jpg", img, "image/jpeg")}, data={"disease_id": "1"})
        j = r1.json() if r1.status_code == 200 else {}
        # контракт FE: наявні поля без змін; 28.10 додано необов'язкові input_warnings / ood_score / unreliable,
        # 29.10 — level у кожному prediction
        guard_fields = {"input_warnings", "ood_score", "unreliable", "removed_sentences"}
        contract = set(j) - guard_fields == {"global_report", "predictions", "status"} and all(
            sorted(set(p) - {"level"}) == ["id", "is_detected", "name_en", "name_uk", "probability", "threshold"]
            for p in j.get("predictions", [])
        )
        out = {
            "health_status": r0.status_code,
            "health": r0.json() if r0.status_code == 200 else None,
            "analyze_status": r1.status_code,
            "heatmap_status": r2.status_code,
            "heatmap_bytes": len(r2.content),
            "n_predictions": len(j.get("predictions", [])),
            "json_contract_ok": contract,
            "input_warnings": j.get("input_warnings"),
            "ood_score": j.get("ood_score"),
            "unreliable": j.get("unreliable"),
        }
        if (
            r0.status_code != 200
            or r1.status_code != 200
            or r2.status_code != 200
            or not contract
            or out["n_predictions"] != len(LABELS)
        ):
            out["_failed"] = True
        return out

    def check_champion(self) -> dict[str, Any]:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader

        from mediscan.data.labels import load_labels
        from mediscan.evaluation.metrics import masked_macro_weighted_auroc
        from mediscan.models.registry import load_champion_model
        from mediscan.utils.device import get_device

        device = get_device(self.device or "auto")
        model, info = load_champion_model(device)
        reference = self.reference if self.reference is not None else info.get("val_auroc")
        from mediscan.data.preprocess import MultiSpecDataset, to_device
        from mediscan.models.registry import champion_specs

        specs = champion_specs(info)  # свій img_size для кожного члена (run_047 — 384 px)
        out: dict[str, Any] = {
            "arch": info["arch"],
            "run": info["run"],
            "device": str(device),
            "reference_val_auroc": reference,
            "img_size": sorted({s.img_size for s in specs}),
            "tolerance": self.tolerance,
        }
        splits = ["val"] + (["test"] if self.final else [])
        for split in splits:
            df = load_labels(str(self.paths.split(f"strict_{split}.csv")))
            ds = MultiSpecDataset(df, str(self.paths.images_root), specs)
            dl = DataLoader(ds, batch_size=64, num_workers=self.num_workers)
            P, Y = [], []
            with torch.no_grad():
                for x, y in dl:
                    P.append(torch.sigmoid(model(to_device(x, device))).float().cpu().numpy())
                    Y.append(y.numpy())
            P, Y = np.vstack(P), np.vstack(Y)
            macro, weighted, pc = masked_macro_weighted_auroc(Y, P, list(LABELS))
            macro12, _, _ = masked_macro_weighted_auroc(
                Y, P, list(LABELS), exclude=tuple(x for x in LABELS if x not in CORE_12)
            )
            out[split] = {
                "n": len(df),
                "macro_auroc": round(macro, 4),
                "weighted_auroc": round(weighted, 4),
                "macro_12": round(macro12, 4),
                "per_class": {k: round(v, 4) for k, v in pc.items() if v},
            }
        if reference is not None:
            delta = out["val"]["macro_auroc"] - reference
            out["val_delta"] = round(delta, 4)
            out["reproduces_reference"] = abs(delta) <= self.tolerance + 1e-9
            if not out["reproduces_reference"]:
                out["_failed"] = True
        return out


def run_doctor(
    final: bool = False,
    tolerance: float = DEFAULT_TOLERANCE,
    reference: float | None = None,
    num_workers: int = 2,
    skip: tuple[str, ...] = (),
    paths: ProjectPaths | None = None,
    device: str | None = None,
    skip_legacy_imports: bool = False,
):
    doc = Doctor(
        paths=paths,
        final=final,
        tolerance=tolerance,
        reference_val_auroc=reference,
        num_workers=num_workers,
        skip=skip,
        device=device,
        skip_legacy_imports=skip_legacy_imports,
    )
    results = doc.run()
    out = doc.save()
    s = results["_summary"]
    log.info(
        "doctor: %s за %.0f c; невдалі: %s -> %s", "OK" if s["ok"] else "FAIL", s["total_sec"], s["failed"] or "—", out
    )
    return results, out


if __name__ == "__main__":
    from mediscan.utils.logging import setup_logging

    setup_logging()
    res, _ = run_doctor(final="--final" in sys.argv)
    sys.exit(0 if res["_summary"]["ok"] else 1)
