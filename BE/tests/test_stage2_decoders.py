"""Етап 2 (02.11): декодери звітів B1 (transformer), B2 (llm), B3/B4 (vlm), спільне завантаження. CPU, синтетика.

Тести з реальними малими моделями HF (SmolLM2-360M, SmolVLM-256M) — лише якщо вони вже в локальному кеші.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from mediscan.models.captioner import CustomMedicalCaptioner, TransformerDecoder, Vocabulary


def _cached(repo, filename="config.json"):
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo, filename), str)
    except Exception:
        return False


def _vocab():
    v = Vocabulary(1)
    v.build_vocabulary(["no pleural effusion . heart size is normal . lungs are clear ."])
    return v


def test_transformer_decoder_shapes_and_causality():
    torch.manual_seed(0)
    dec = TransformerDecoder(50, 32, 46, d_model=32, n_layers=2, n_heads=4, ff_dim=64, max_len=64, n_spatial=4)
    dec.eval()
    g, sp = torch.randn(2, 46), torch.randn(2, 4, 32)
    caps = torch.randint(4, 50, (2, 7))
    out = dec(g, sp, caps)
    assert out.shape == (2, 7, 50)  # та сама довжина, що й captions (як lstm / attn)
    caps2 = caps.clone()
    caps2[:, 5:] = 4  # зміна майбутніх токенів не впливає на ранні позиції
    out2 = dec(g, sp, caps2)
    assert torch.allclose(out[:, :6], out2[:, :6], atol=1e-5)
    with pytest.raises(ValueError):
        dec(g, sp, torch.randint(4, 50, (2, 70)))


@pytest.fixture(scope="module")
def tcap():
    torch.manual_seed(0)
    v = _vocab()
    m = CustomMedicalCaptioner(
        16,
        32,
        len(v),
        None,
        model_name="resnet18",
        decoder="transformer",
        transformer_cfg={"d_model": 32, "n_layers": 2, "n_heads": 4, "ff_dim": 64, "max_len": 128},
    ).eval()
    return m, v


def test_transformer_batched_greedy_matches_single(tcap):
    m, v = tcap
    x = torch.randn(3, 3, 64, 64)
    batched = m.generate(x, v, method="greedy", max_len=12, no_repeat_ngram=3)
    single = [m._greedy_or_sample(c, v, "greedy", 12, 1, 3, v.stoi["<EOS>"], 0.5, None) for c in m._contexts(x)]
    assert batched == [[v.itos[t] for t in s if t >= 4] for s in single]
    assert m.generate(x[:1], v, method="beam", beam_size=2, max_len=6)  # beam теж працює
    pc = m.param_counts()
    assert pc["total"] == pc["frozen"] + pc["trainable"] and pc["trainable"] > 0


def test_build_report_model_transformer(tmp_path, tcap):
    from mediscan.models.report_models import build_report_model

    m, v = tcap
    v.save(tmp_path / "vocab.json")
    torch.save(m.state_dict(), tmp_path / "nlp.pth")
    cfg = {
        "decoder": "transformer",
        "embed_size": 16,
        "hidden_size": 32,
        "vocab_size": len(v),
        "encoder_arch": "resnet18",
        "transformer": {"d_model": 32, "n_layers": 2, "n_heads": 4, "ff_dim": 64, "max_len": 128},
    }
    m2, v2 = build_report_model(cfg, tmp_path, "cpu")
    x = torch.randn(1, 3, 64, 64)
    assert m2.generate(x, v2, max_len=8) == m.generate(x, v, max_len=8)
    with pytest.raises(ValueError):
        build_report_model({**cfg, "decoder": "gpt9"}, tmp_path, "cpu")


def test_cached_features_subset_from_bigger_cache(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.paths import get_paths
    from mediscan.training.nlp_trainer import _cache_key, cached_features

    paths = get_paths(PathsConfig(interim_root=str(tmp_path)), root=tmp_path)
    big = pd.DataFrame({"jpg_path": [f"p{i}.jpg" for i in range(6)]})
    d = tmp_path / "nlp_features"
    d.mkdir()
    feats = np.arange(6 * 3, dtype=np.float32).reshape(6, 3)
    sp = np.arange(6 * 2 * 2, dtype=np.float16).reshape(6, 2, 2)
    np.savez(
        d / f"{_cache_key('abcdef123456xx', 'train', big)}_attn.npz",
        feats=feats,
        spatial=sp,
        jpg_path=big["jpg_path"].to_numpy(dtype=np.str_),
    )
    sub = big.iloc[[4, 1]]
    g, s = cached_features(None, sub, "train", "abcdef123456xx", paths, "cpu", False, 4, 0, spatial=True)
    assert np.array_equal(g, feats[[4, 1]]) and np.array_equal(s, sp[[4, 1]])


def test_service_passes_raw_rgb_to_vlm():
    from mediscan.api.service import MediScanService, NLPComponents
    from mediscan.models.classifier import MIMICModel

    seen = {}

    class FakeVLM:
        input_kind = "rgb"

        def generate(self, x, vocab, **kw):
            seen["x"] = x
            return [["no", "pleural", "effusion", "."]]

    svc = MediScanService(
        MIMICModel("resnet18", pretrained=False),
        "resnet18",
        {},
        torch.device("cpu"),
        nlp=NLPComponents(FakeVLM(), None),
    )
    rgb = (np.random.default_rng(0).random((300, 260, 3)) * 255).astype(np.uint8)
    text, _ = svc.report_filtered(svc._nlp_input(rgb))
    assert isinstance(seen["x"], list) and seen["x"][0].shape == (300, 260, 3)
    assert text.lower().startswith("no pleural effusion")


def test_zeroshot_run_and_promote_lora(tmp_path):
    from mediscan.config import PathsConfig
    from mediscan.paths import get_paths
    from mediscan.training.lm_trainer import create_zeroshot_run
    from mediscan.training.nlp_trainer import promote_nlp

    paths = get_paths(
        PathsConfig(runs_root=str(tmp_path / "runs"), models_root=str(tmp_path / "models")), root=tmp_path
    )
    (tmp_path / "runs").mkdir()
    d = create_zeroshot_run("org/vlm", "demo", paths=paths)
    cfg = json.loads((d / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["decoder"] == "vlm-zs" and cfg["quant"] == "4bit" and "FINDINGS" in cfg["prompt"]
    run = tmp_path / "runs" / "nlp_llm"
    (run / "lora").mkdir(parents=True)
    (run / "lora" / "adapter_model.safetensors").write_bytes(b"x")
    (run / "prefix.pth").write_bytes(b"y")
    (run / "nlp_config.json").write_text(json.dumps({"decoder": "llm", "base_model": "m"}), encoding="utf-8")
    dst = promote_nlp(run, paths)
    assert (dst / "lora" / "adapter_model.safetensors").exists() and (dst / "prefix.pth").exists()
    assert json.loads((dst / "nlp_config.json").read_text(encoding="utf-8"))["source_run"] == "nlp_llm"


def test_image_helpers(tmp_path):
    import cv2

    from mediscan.models.report_models import load_image, to_pil

    img = (np.random.default_rng(0).random((1200, 900, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    im = load_image(tmp_path / "a.jpg", 512)
    assert max(im.size) == 512 and im.mode == "RGB"
    assert to_pil(img[:100, :80], 512).size == (80, 100)  # малі не збільшуються


@pytest.mark.skipif(not _cached("HuggingFaceTB/SmolLM2-360M-Instruct"), reason="SmolLM2 немає в кеші HF")
def test_llm_report_model_prefix_and_loss():
    from mediscan.models.report_models import LLMReportModel

    torch.manual_seed(0)
    m = LLMReportModel("HuggingFaceTB/SmolLM2-360M-Instruct", with_encoder=False, lora={"r": 4}, dtype=torch.float32)
    g, sp = torch.randn(2, 782), torch.randn(2, 64, 768)
    pre = m.prefix(g, sp)
    assert pre.shape[:2] == (2, 1 + 64 + len(m.prompt_ids))
    ids, mask = m.encode_targets(["Lungs are clear.", "Small left pleural effusion."], 32, "cpu")
    loss = m.loss(g, sp, ids, mask)
    loss.backward()
    assert torch.isfinite(loss) and m.proj[1].weight.grad is not None
    sd = m.prefix_state()
    m.load_prefix_state(sd)
    words = m.generate_from_features(g[:1], sp[:1], max_len=5)
    assert isinstance(words[0], list)


@pytest.mark.skipif(not _cached("HuggingFaceTB/SmolVLM-256M-Instruct"), reason="SmolVLM-256M немає в кеші HF")
def test_vlm_report_model_loss_masks_prompt():
    from mediscan.models.report_models import VLMReportModel, to_pil

    m = VLMReportModel("HuggingFaceTB/SmolVLM-256M-Instruct", lora={"r": 4}, dtype=torch.float32)
    img = to_pil((np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8))
    loss = m.loss([img, img], ["Lungs are clear.", "No effusion."])
    assert torch.isfinite(loss)
    out = m.generate([np.asarray(img)], max_len=4)
    assert isinstance(out[0], list)


def test_extract_section_for_zero_shot_vlm():
    from mediscan.models.report_models import extract_section as ex

    s = "**Findings:** The lungs are clear. The heart is enlarged.\n\n**Impression:** 1. Cardiomegaly."
    assert ex(s, "findings") == "The lungs are clear. The heart is enlarged."
    assert ex(s, "impression") == "1. Cardiomegaly."
    assert ex(s, "both") == "The lungs are clear. The heart is enlarged. 1. Cardiomegaly."
    assert ex("Lungs are clear.\nIMPRESSION: normal", "findings") == "Lungs are clear."
    assert ex("FINDINGS:\nThe lungs are clear.", "findings") == "The lungs are clear."
    plain = "No findings of pneumothorax. Impression of the heart is normal."
    assert ex(plain, "findings") == plain  # без двокрапки — не заголовок
