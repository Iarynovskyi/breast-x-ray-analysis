"""Реєстр чемпіона на тимчасових теках (справжній weights/champion.json не чіпається)."""

import json

import pytest

import mediscan.models.registry as reg


@pytest.fixture
def tmp_registry(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    data = tmp_path / "data"
    weights.mkdir()
    data.mkdir()
    for name in reg.SPLIT_CSVS:
        (data / name).write_text(f"{name}\n", encoding="utf-8")
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(reg, "DATA_DIR", str(data))
    monkeypatch.setattr(reg, "WEIGHTS_DIR", str(weights))
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(weights / "champion.json"))
    return tmp_path


def _run(root, name, content=b"weights"):
    d = root / "data" / "experiments" / name
    d.mkdir(parents=True)
    (d / "best.pth").write_bytes(content)
    return d


def test_load_champion_missing(tmp_registry):
    with pytest.raises(FileNotFoundError):
        reg.load_champion()


def test_promote_first_worse_better(tmp_registry):
    run = _run(tmp_registry, "run_001")
    assert reg.maybe_promote(str(run), "convnext_small", 0.70)
    assert reg.maybe_promote(str(run), "convnext_small", 0.69) is None
    info = reg.maybe_promote(str(run), "convnext_small", 0.71, thresholds={"Edema": 0.5})
    assert info["val_auroc"] == 0.71
    saved = json.loads((tmp_registry / "weights" / "champion.json").read_text(encoding="utf-8"))
    assert saved["weights"] == "weights/champion_convnext_small.pth"
    assert saved["split_md5"] == reg.split_hashes()
    assert reg.champion_thresholds() == {"Edema": 0.5}
    assert (run / "best.pth").exists()  # оригінал рану лишається


def test_promote_skipped_when_split_changed(tmp_registry):
    run = _run(tmp_registry, "run_001")
    reg.maybe_promote(str(run), "convnext_small", 0.70)
    (tmp_registry / "data" / "strict_val.csv").write_text("changed\n", encoding="utf-8")
    assert reg.maybe_promote(str(run), "convnext_small", 0.99) is None


def test_update_champion_and_run_split_md5(tmp_registry):
    run = _run(tmp_registry, "run_002")
    reg.promote_to_champion(str(run), "convnextv2_tiny", 0.78)
    reg.update_champion(note="x")
    assert reg.load_champion()["note"] == "x"
    # для чемпіона без metrics.json md5 береться з champion.json
    assert reg.run_split_md5(str(run)) == reg.split_hashes()
    other = _run(tmp_registry, "run_003")
    (other / "metrics.json").write_text(json.dumps({"split_md5": {"a": "b"}}), encoding="utf-8")
    assert reg.run_split_md5(str(other)) == {"a": "b"}


def test_max_run_number_counts_legacy_and_smoke(tmp_path):
    runs = tmp_path / "runs"
    for d in (
        "legacy/run_037",
        "legacy/resnet50_run_005",
        "_smoke/run_038_legacy_smoke",
        "_smoke/20261024_x",
        "run_012_convnext_small_t",
    ):
        (runs / d).mkdir(parents=True)
    assert reg.max_run_number(runs) == 38
    assert reg.find_run_dir("run_037", runs).endswith("run_037")
    assert reg.find_run_dir("run_012", runs).endswith("run_012_convnext_small_t")


def test_promote_records_previous_champion(tmp_registry):
    a, b = _run(tmp_registry, "run_a"), _run(tmp_registry, "run_b", b"other")
    first = reg.promote_to_champion(str(a), "convnext_small", 0.79)
    assert first["previous_champion"] is None
    second = reg.promote_to_champion(str(b), "convnext_small", 0.80)
    prev = second["previous_champion"]
    assert prev["run"] == "run_a" and prev["val_auroc"] == 0.79 and prev["run_dir"].endswith("run_a")
    # повторний промоушн того самого рану зберігає попередника
    again = reg.promote_to_champion(str(b), "convnext_small", 0.80)
    assert again["previous_champion"]["run"] == "run_a"


def test_update_champion_removes_legacy_keys(tmp_registry):
    reg.promote_to_champion(str(_run(tmp_registry, "run_a")), "convnext_small", 0.79)
    reg.update_champion(temperature={"Edema": 2.0}, temperature_method="per_class")
    info = reg.update_champion(remove=("temperature", "temperature_method"), calibration={"method": "platt"})
    assert "temperature" not in info and info["calibration"]["method"] == "platt"
