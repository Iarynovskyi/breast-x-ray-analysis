"""Збірка кожної архітектури на CPU і строге завантаження наявних ваг."""

import json

import pytest
import torch

from mediscan.constants import NUM_CLASSES
from mediscan.models.classifier import MIMICModel

TIMM_ARCHS = ["convnext_tiny", "convnextv2_tiny", "convnext_small", "densenet121", "efficientnet_b0", "resnet50"]


@pytest.mark.parametrize("arch", TIMM_ARCHS)
def test_build_and_forward_on_cpu(arch):
    model = MIMICModel(model_name=arch, num_classes=NUM_CLASSES, pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
        pooled = model.get_pooled_features(x)
    assert logits.shape == (2, NUM_CLASSES)
    assert pooled.shape == (2, model.backbone.num_features)
    assert torch.isfinite(logits).all()


def test_convnext_uses_drop_path():
    model = MIMICModel(model_name="convnext_tiny", pretrained=False)
    rates = [m.drop_prob for m in model.modules() if type(m).__name__ == "DropPath"]
    assert rates and max(rates) == pytest.approx(0.25)


def test_xrv_builds_with_warm_start():
    pytest.importorskip("torchxrayvision")
    try:
        model = MIMICModel(model_name="xrv_densenet121", pretrained=True).eval()
    except Exception as e:  # ваги XRV качаються при першому запуску
        pytest.skip(f"XRV-ваги недоступні: {e}")
    x = torch.randint(0, 255, (1, 3, 224, 224), dtype=torch.uint8)
    with torch.no_grad():
        assert model(x).shape == (1, NUM_CLASSES)


def test_champion_loads_strict(be_root):
    champ_json = be_root / "models" / "champion.json"
    if not champ_json.exists():
        pytest.skip("немає models/champion.json")
    from mediscan.models.registry import load_champion_model

    model, info = load_champion_model(torch.device("cpu"))
    assert info["arch"] == json.loads(champ_json.read_text(encoding="utf-8"))["arch"]
    assert not model.training


def test_nlp_weights_load_strict(be_root):
    cfg_path = be_root / "models" / "nlp" / "nlp_config.json"
    if not cfg_path.exists():
        pytest.skip("немає models/nlp/nlp_config.json")
    from mediscan.models.captioner import CustomMedicalCaptioner

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = CustomMedicalCaptioner(
        cfg["embed_size"],
        cfg["hidden_size"],
        cfg["vocab_size"],
        encoder_weights_path=None,
        model_name=cfg["encoder_arch"],
        decoder=cfg.get("decoder", "lstm"),  # з 29.10 у models/nlp/ — attn
    )
    state = torch.load(be_root / cfg["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)


def test_vocabulary_numericalize():
    from mediscan.models.captioner import Vocabulary

    v = Vocabulary(freq_threshold=2)
    v.build_vocabulary(["Heart size is normal.", "heart is normal ."])
    seq = v.numericalize("heart is enlarged")
    assert seq[0] == v.stoi["<SOS>"] and seq[-1] == v.stoi["<EOS>"]
    assert seq[3] == v.stoi["<UNK>"]  # "enlarged" зустрілось < 2 разів
