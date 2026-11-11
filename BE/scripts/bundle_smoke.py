"""Smoke-перевірка пакета моделі БЕЗ mediscan: лише numpy, opencv, onnxruntime, torch (+ стандартна бібліотека).

    python scripts/bundle_smoke.py --bundle export/app_bundle [--image x.jpg] [--golden export/golden] [--json out.json]

- без --image і --golden: синтетичний знімок (без даних пацієнтів);
- --golden: прогін усіх еталонних входів і звірка з відповідями поточного API (паритет), код виходу 1 при розбіжності;
- перевіряє md5 файлів пакета (model_card.json) і що модуль mediscan не імпортувався.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

TOL = {"x": 0.0, "logits": 1e-4, "probs": 1e-5, "ood": 1e-4, "cam": 1e-3}


def load_runtime(bundle: Path):
    spec = importlib.util.spec_from_file_location("bundle_runtime", bundle / "bundle_runtime.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bundle_runtime"] = mod
    spec.loader.exec_module(mod)
    return mod


def check_md5(bundle: Path) -> list[str]:
    card = json.loads((bundle / "model_card.json").read_text(encoding="utf-8"))
    bad = []
    for rel, meta in card["files"].items():
        p = bundle / rel
        h = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
        if h != meta["md5"]:
            bad.append(rel)
    return bad


def synthetic_image() -> bytes:
    """Схожий на CXR синтетичний знімок (еліпси «легень» на градієнті) — без даних пацієнтів."""
    img = np.full((320, 300), 40, np.uint8)
    cv2.ellipse(img, (95, 160), (55, 110), 0, 0, 360, 15, -1)
    cv2.ellipse(img, (205, 160), (55, 110), 0, 0, 360, 15, -1)
    cv2.rectangle(img, (140, 40), (160, 300), 200, -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def compare(res: dict, ref: dict, dbg: dict, gdir: Path) -> dict:
    """Розбіжності відповіді пакета й еталона API."""
    out: dict = {}
    x_ref = np.load(gdir / "preprocessed.npy")
    out["x_maxdiff"] = float(np.max(np.abs(dbg["x"] - x_ref)))
    out["logits_maxdiff"] = float(np.max(np.abs(dbg["logits"] - np.load(gdir / "logits.npy"))))
    out["probs_maxdiff"] = float(np.max(np.abs(dbg["probs"] - np.load(gdir / "probs.npy"))))
    by_ref = {p["id"]: p for p in ref["predictions"]}
    by_res = {p["id"]: p for p in res["predictions"]}
    out["prob_api_maxdiff"] = max(abs(by_ref[i]["probability"] - by_res[i]["probability"]) for i in by_ref)
    out["same_order"] = [p["id"] for p in ref["predictions"]] == [p["id"] for p in res["predictions"]]
    out["same_decisions"] = all(
        by_ref[i][k] == by_res[i][k] for i in by_ref for k in ("is_detected", "level", "threshold", "name_uk")
    )
    raw_ref = (gdir / "raw_report.txt").read_text(encoding="utf-8")
    out["same_raw_report"] = dbg["raw_report"] == raw_ref
    out["same_report"] = res["global_report"] == ref["global_report"]
    out["same_removed"] = res["removed_sentences"] == ref["removed_sentences"]
    out["same_warnings"] = res["input_warnings"] == ref["input_warnings"]
    out["same_unreliable"] = res["unreliable"] == ref["unreliable"]
    a, b = res["ood_score"], ref["ood_score"]
    out["ood_diff"] = None if a is None or b is None else abs(a - b)
    out["ok"] = (
        out["x_maxdiff"] <= TOL["x"]
        and out["logits_maxdiff"] <= TOL["logits"]
        and out["probs_maxdiff"] <= TOL["probs"]
        and out["same_order"]
        and out["same_decisions"]
        and out["same_raw_report"]
        and out["same_report"]
        and out["same_removed"]
        and out["same_warnings"]
        and out["same_unreliable"]
        and (out["ood_diff"] is None or out["ood_diff"] <= TOL["ood"])
        and (a is None) == (b is None)
    )
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows-консоль cp1251 не друкує «Δ» і кирилицю без UTF-8
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="export/app_bundle")
    ap.add_argument("--image", default=None)
    ap.add_argument("--golden", default=None)
    ap.add_argument("--backend", default="onnx", choices=("onnx", "torchscript"))
    ap.add_argument("--json", default=None, help="записати результат у файл")
    a = ap.parse_args()
    bundle = Path(a.bundle)
    report: dict = {"bundle": str(bundle), "backend": a.backend}

    bad = check_md5(bundle)
    report["md5_mismatch"] = bad
    rt = load_runtime(bundle)
    t0 = time.perf_counter()
    b = rt.Bundle(bundle, backend=a.backend)
    report["load_s"] = round(time.perf_counter() - t0, 2)

    data = Path(a.image).read_bytes() if a.image else synthetic_image()
    t0 = time.perf_counter()
    res = b.analyze(data, debug=True)
    report["analyze_s"] = round(time.perf_counter() - t0, 2)
    dbg = res.pop("_debug")
    top = res["predictions"][:3]
    print(f"bundle: {bundle} | {b.card['classifier']['run']} | NLP {b.card['nlp'].get('source_run')}")
    print(f"вхід: {a.image or 'синтетичний PNG 300x320'} | analyze {report['analyze_s']} с (CPU, перший виклик)")
    for p in top:
        print(f"  {p['name_en']:<28} p={p['probability']:.4f} thr={p['threshold']:.4f} "
              f"detected={p['is_detected']} level={p['level']}")
    print(f"  ood_score={res['ood_score']} unreliable={res['unreliable']} "
          f"warnings={[w['code'] for w in res['input_warnings']]}")
    print(f"  звіт: {res['global_report'][:200]!r}{'…' if len(res['global_report']) > 200 else ''}")
    print(f"  прибрано речень: {len(res['removed_sentences'])}")
    tri = b.triage_decision(dbg["probs"])
    print(f"  triage: {tri}")
    t0 = time.perf_counter()
    jpg = b.heatmap(data, res["predictions"][0]["id"])
    report["heatmap_s"] = round(time.perf_counter() - t0, 2)
    print(f"  heatmap: {len(jpg)} байт JPEG за {report['heatmap_s']} с")
    report["single"] = {"predictions_top3": top, "ood_score": res["ood_score"], "unreliable": res["unreliable"],
                        "warnings": [w["code"] for w in res["input_warnings"]], "report_chars": len(res["global_report"]),
                        "triage": tri}

    ok = not bad
    if a.golden:
        gd = Path(a.golden)
        man = json.loads((gd / "manifest.json").read_text(encoding="utf-8"))
        rows = []
        for it in man["items"]:
            g = gd / it["id"]
            inp = next(g.glob("input.*"))
            r = b.analyze(inp.read_bytes(), debug=True)
            d = r.pop("_debug")
            ref = json.loads((g / "response.json").read_text(encoding="utf-8"))
            c = compare(r, ref, d, g)
            cam_diffs = []
            for cid in it["cam_classes"]:
                cam = b.gradcam(d["x"], cid)
                cam_diffs.append(float(np.max(np.abs(cam - np.load(g / f"cam_{cid}.npy")))))
                hm = b.heatmap(inp.read_bytes(), cid)
                ref_hm = (g / f"heatmap_{cid}.jpg").read_bytes()
                c.setdefault("heatmap_bytes_equal", True)
                c["heatmap_bytes_equal"] &= hm == ref_hm
            c["cam_maxdiff"] = max(cam_diffs)
            c["ok"] = c["ok"] and c["cam_maxdiff"] <= TOL["cam"]
            rows.append({"id": it["id"], **c})
            ok &= c["ok"]
        report["golden"] = rows
        print("\nпаритет з еталоном API:")
        print(f"{'id':<22}{'Δx':>8}{'Δlogit':>10}{'Δprob':>10}{'Δcam':>10}{'Δood':>10}  рішення звіт фільтр warn  jpg  ok")
        for r in rows:
            ood = "—" if r["ood_diff"] is None else f"{r['ood_diff']:.1e}"
            print(f"{r['id']:<22}{r['x_maxdiff']:>8.1e}{r['logits_maxdiff']:>10.1e}{r['probs_maxdiff']:>10.1e}"
                  f"{r['cam_maxdiff']:>10.1e}{ood:>10}  {r['same_decisions']!s:<7}{r['same_report']!s:<5}"
                  f"{r['same_removed']!s:<7}{r['same_warnings']!s:<5}{r['heatmap_bytes_equal']!s:<5}{r['ok']}")

    report["mediscan_imported"] = any(m == "mediscan" or m.startswith("mediscan.") for m in sys.modules)
    report["modules"] = sorted({m.split(".")[0] for m in sys.modules if m.split(".")[0] in
                                ("numpy", "cv2", "onnxruntime", "torch", "mediscan", "albumentations", "timm")})
    ok &= not report["mediscan_imported"]
    report["ok"] = bool(ok)
    print(f"\nmd5: {'ok' if not bad else 'РОЗБІЖНІСТЬ ' + str(bad)} | mediscan імпортовано: {report['mediscan_imported']} "
          f"| зовнішні модулі: {report['modules']} | {'OK' if ok else 'FAILED'}")
    if a.json:
        Path(a.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
