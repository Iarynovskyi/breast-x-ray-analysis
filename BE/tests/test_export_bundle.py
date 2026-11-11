"""Пакет моделі для застосунку (export-app): автономний рантайм має поводитися як API mediscan.

CPU, синтетика, крихітна ConvNeXt (convnext_atto, без претрейну) — без даних MIMIC і ваг чемпіона.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from mediscan.constants import LABELS
from mediscan.export.standalone import bundle_runtime as rt

RUNTIME = Path(rt.__file__)


def _spec():
    from mediscan.data.preprocess import PreprocSpec
    from mediscan.export.bundle import preprocess_spec

    return preprocess_spec(PreprocSpec())


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_runtime_imports_only_allowed_modules():
    allowed = {"__future__", "importlib", "json", "math", "pathlib", "typing", "cv2", "numpy", "torch", "onnxruntime"}
    assert _imports(RUNTIME) <= allowed


@pytest.mark.parametrize("shape", [(300, 200), (256, 256), (100, 400), (257, 255), (1201, 977), (64, 48), (512, 512)])
def test_preprocess_bitwise_equals_albumentations(shape):
    from mediscan.data.preprocess import PreprocSpec, eval_transform

    rng = np.random.default_rng(sum(shape))
    gray = rng.integers(0, 256, shape, dtype=np.uint8)
    rgb = np.stack([gray] * 3, axis=-1)  # рентген: однакові канали
    ref = eval_transform(PreprocSpec())(image=rgb)["image"].numpy()[None]
    got = rt.preprocess(rgb, _spec())
    assert got.shape == ref.shape == (1, 3, 256, 256)
    assert np.array_equal(got, ref)
    col = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)  # і кольоровий вхід
    assert np.array_equal(rt.preprocess(col, _spec()), eval_transform(PreprocSpec())(image=col)["image"].numpy()[None])


def _rules_module(tmp_path: Path):
    from mediscan.export.rules_gen import generate_report_rules

    src = generate_report_rules("test")
    p = tmp_path / "report_rules.py"
    p.write_text(src, encoding="utf-8")
    assert _imports(p) <= {"__future__", "re", "typing"}
    spec = importlib.util.spec_from_file_location("rr_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TEXTS = [
    "As compared to the previous radiograph, there is a new right pleural effusion. No pneumothorax.",
    "Moderate cardiomegaly. Possible left lower lobe pneumonia. Dr. ___ was notified.",
    "The lungs are clear. There is no focal consolidation, effusion, or pneumothorax.",
    "Right internal jugular line terminates in the SVC; mild pulmonary edema. Small nodule cannot be excluded.",
    "Interval increase in bibasilar atelectasis. Approx. 2 cm mass in the right upper lobe.",
    "",
]


def test_report_rules_match_mediscan(tmp_path):
    from mediscan.evaluation import report_filter, text_metrics
    from mediscan.models import captioner

    rr = _rules_module(tmp_path)
    rng = np.random.default_rng(0)
    names = ("unlikely", "possible", "likely")
    for t in TEXTS:
        assert rr.label_report(t) == text_metrics.label_report(t)
        assert rr.strip_comparisons(t) == captioner.strip_comparisons(t)
        assert rr.split_sentences(t) == captioner.split_sentences(t)
        words = captioner.tokenize(t)
        if words:
            assert rr.detokenize(words) == captioner.detokenize(words)
        for _ in range(5):
            levels = {k: names[int(rng.integers(0, 3))] for k in LABELS}
            for flags in ((True, True), (False, True), (True, False)):
                assert rr.postprocess_report(t, levels, *flags) == report_filter.postprocess_report(t, levels, *flags)


def test_decide_matches_api():
    from mediscan.api.service import decide
    from mediscan.export.bundle import labels_spec

    rng = np.random.default_rng(1)
    sets = {m: {k: float(rng.uniform(0.05, 0.6)) for k in LABELS} for m in ("youden", "f1", "spec90")}
    thr = {
        "sets": sets,
        "active": "f1",
        "default_threshold": 0.5,
        "level_rule": {"sets": ["f1", "spec90"], "names": ["unlikely", "possible", "likely"]},
    }
    lab = labels_spec()
    for _ in range(200):
        p = rng.uniform(0, 1, 14).astype(np.float32) ** rng.uniform(0.5, 4)
        assert rt.decide(p, thr, lab) == decide(p, sets["f1"], sets)


def test_input_guard_matches_api():
    from mediscan.api import input_guard as ig
    from mediscan.export.bundle import input_guard_spec

    guard = input_guard_spec({}, {"weights_md5": "no-such-md5"})
    rng = np.random.default_rng(2)
    imgs = [
        np.full((512, 512, 3), 128, np.uint8),
        np.full((80, 90, 3), 10, np.uint8),
        rng.integers(0, 256, (300, 260, 3), dtype=np.uint8),
        np.stack([rng.integers(200, 256, (220, 180), dtype=np.uint8)] * 3, -1),
    ]
    for img in imgs:
        assert rt.quality_warnings(img, guard) == ig.quality_warnings(img)[0]
    d = 32
    params = {
        "mean": rng.normal(size=d).tolist(),
        "components": rng.normal(size=(8, d)).tolist(),
        "eigvals": rng.uniform(0.5, 2, 8).tolist(),
        "res_scale": 3.0,
        "w": rng.normal(size=d).tolist(),
        "b": -1.0,
        "dist_q50": 1.0,
        "dist_q99": 2.5,
    }
    ours = rt.ViewDetector(params)
    theirs = ig.ViewDetector.from_dict({**params, "encoder_weights_md5": "x"})
    for _ in range(20):
        f = rng.normal(size=d).astype(np.float32) * rng.uniform(0.5, 5)
        a, b = ours.scores(f), {k: float(v[0]) for k, v in theirs.scores(f).items()}
        assert a == b
        w = ig.quality_warnings(imgs[2])[0]
        assert rt.guard_verdict(w, a, guard) == dict(
            zip(("input_warnings", "ood_score", "unreliable"), ig.guard_verdict(w, b), strict=True)
        )


def test_triage_threshold_and_npv():
    from mediscan.export.triage import npv, operating_point, threshold_for_sensitivity, triage_labels

    rng = np.random.default_rng(3)
    abn = rng.uniform(0.2, 1, 997)
    for target in (0.95, 0.98):
        t = threshold_for_sensitivity(abn, target)
        assert (abn >= t).mean() >= target
        assert (abn >= np.nextafter(t, 2)).mean() < target + 2 / len(abn)
    assert npv(1.0, 0.5, 0.3) == 1.0
    assert npv(0.9, 0.9, 0.5) == pytest.approx(0.9)
    lab = np.zeros((4, 14))
    lab[0, LABELS.index("Edema")] = 1
    lab[1, LABELS.index("No Finding")] = 1
    lab[2, LABELS.index("No Finding")] = 1
    lab[2, LABELS.index("Pneumonia")] = -1
    lab[3, LABELS.index("Support Devices")] = 1
    assert triage_labels(lab).tolist() == [1, 0, -1, -1]
    op = operating_point(np.array([1, 0, -1, 1, 0]), np.array([0.9, 0.1, 0.05, 0.2, 0.6]), 0.5)
    assert op["sensitivity"] == 0.5 and op["specificity"] == 0.5 and op["deferred_share_all"] == 0.6


# ---------------------------------------------------------------- крихітна модель: TorchScript, Grad-CAM, декодер
@pytest.fixture(scope="module")
def tiny():
    from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary

    torch.manual_seed(0)
    vocab = Vocabulary()
    for i, w in enumerate(
        [
            "the",
            "lungs",
            "are",
            "clear",
            "no",
            "effusion",
            ".",
            "heart",
            "is",
            "enlarged",
            "mild",
            "edema",
            ",",
            "and",
            "pneumothorax",
        ],
        start=4,
    ):
        vocab.itos[i], vocab.stoi[w] = w, i
    cap = CustomMedicalCaptioner(
        32,
        32,
        len(vocab),
        None,
        model_name="convnext_atto",
        decoder="transformer",
        transformer_cfg={"d_model": 32, "n_layers": 2, "n_heads": 4, "ff_dim": 64, "max_len": 64, "n_spatial": 4},
    )
    return cap.eval(), vocab


def test_classifier_cam_and_gradcam_match_pytorch_grad_cam(tiny, tmp_path):
    pytest.importorskip("pytorch_grad_cam")
    from mediscan.explain.gradcam import CamExplainer
    from mediscan.export.bundle import ClassifierCam

    cap, _ = tiny
    model = cap.encoder.eval()
    x = torch.randn(1, 3, 64, 64)
    wrap = ClassifierCam(model).eval()
    with torch.no_grad():
        _, f, _ = wrap(x)
    traced = torch.jit.trace_module(wrap, {"forward": x, "head": f})
    p = tmp_path / "c.pt"
    torch.jit.save(traced, str(p))
    ts = torch.jit.load(str(p))
    with torch.no_grad():
        lg, _, _ = ts(x)
        assert torch.allclose(lg, model(x), atol=1e-5)
    b = types.SimpleNamespace(torchscript=ts)
    ref = CamExplainer(model)(x, [3])[0]
    got = rt.Bundle.gradcam(b, x.numpy(), 3)
    assert got.shape == ref.shape == (64, 64)
    assert np.max(np.abs(got - ref)) < 1e-4


def test_decoder_step_greedy_matches_captioner(tiny, tmp_path):
    from mediscan.export.bundle import ClassifierCam, DecoderStep

    cap, vocab = tiny
    step = torch.jit.script(DecoderStep(cap.decoder).eval())
    p = tmp_path / "d.pt"
    torch.jit.save(step, str(p))
    step = torch.jit.load(str(p))
    dec = {"max_len": 20, "no_repeat_ngram": 3, "sos_prefix": 1}
    special = {"sos": 1, "eos": 2, "n_special": 4}
    wrap = ClassifierCam(cap.encoder).eval()
    for seed in range(3):
        torch.manual_seed(seed)
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            ref = cap.generate(x, vocab, method="greedy", max_len=20, sos_prefix=1, no_repeat_ngram=3)[0]
            lg, f, pooled = wrap(x)
            g = torch.cat((pooled, torch.sigmoid(lg)), dim=1)
            toks = rt.greedy_decode(step, g, f.flatten(2).transpose(1, 2), dec, special)
        assert [vocab.itos[t] for t in toks if t >= 4] == ref


def test_bundle_runtime_module_is_standalone():
    """Імпорт bundle_runtime у «чистому» інтерпретаторі не тягне mediscan (перевірка через sys.modules)."""
    import subprocess

    code = (
        "import importlib.util, sys; "
        f"s = importlib.util.spec_from_file_location('br', r'{RUNTIME}'); m = importlib.util.module_from_spec(s); "
        "s.loader.exec_module(m); print(any(k.startswith('mediscan') for k in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
