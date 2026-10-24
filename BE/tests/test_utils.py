import hashlib
import logging

import numpy as np
import pytest
import torch

from mediscan.utils.device import get_device
from mediscan.utils.env_capture import capture_env
from mediscan.utils.hashing import SPLIT_FILES, file_md5, files_md5
from mediscan.utils.logging import get_logger, setup_logging
from mediscan.utils.seed import make_generator, seed_everything


def test_file_md5_known_value(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes(b"a,b\n1,2\n")
    assert file_md5(p) == hashlib.md5(b"a,b\n1,2\n").hexdigest()


def test_files_md5_matches_registry_format(tmp_path):
    (tmp_path / "strict_train.csv").write_bytes(b"x")
    out = files_md5(tmp_path)
    assert list(out) == list(SPLIT_FILES)
    assert out["strict_train.csv"] == hashlib.md5(b"x").hexdigest()
    assert out["strict_val.csv"] is None


def test_files_md5_equals_legacy_registry(be_root):
    """Новий хеш збігається з model_registry.split_hashes() на реальних сплітах (лише md5, без читання міток)."""
    splits = be_root / "data" / "processed" / "splits" / "strict_v2"
    if not (splits / "strict_val.csv").exists():
        pytest.skip("немає локальних сплітів")
    from mediscan.models import registry as model_registry

    assert files_md5(splits) == model_registry.split_hashes()


def test_seed_everything_reproducible():
    seed_everything(123)
    a = (np.random.rand(3), torch.rand(3))
    seed_everything(123)
    b = (np.random.rand(3), torch.rand(3))
    assert np.allclose(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_generator_reproducible_shuffle():
    perm1 = torch.randperm(10, generator=make_generator(7))
    perm2 = torch.randperm(10, generator=make_generator(7))
    assert torch.equal(perm1, perm2)


def test_get_device():
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in {"cuda", "mps", "cpu"}
    with pytest.raises(ValueError):
        get_device("tpu")


def test_logging_writes_utf8_file_and_no_duplicate_handlers(tmp_path):
    log_file = tmp_path / "logs" / "train.log"
    setup_logging("INFO", log_file=log_file, console=False)
    logger = setup_logging("INFO", log_file=log_file, console=False)  # повторний виклик
    assert len([h for h in logger.handlers if getattr(h, "_mediscan_handler", False)]) == 1
    get_logger("tests").info("Кардіомегалія ✅ AUROC=0.78")
    for h in logger.handlers:
        h.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "Кардіомегалія ✅ AUROC=0.78" in text
    assert "mediscan.tests" in text
    setup_logging("INFO", console=False)  # закриваємо файл
    assert get_logger("mediscan.x").name == "mediscan.x"
    assert get_logger().name == "mediscan"
    assert logging.getLogger("mediscan").propagate is False


def test_capture_env_has_core_fields(be_root):
    env = capture_env(be_root)
    assert env["python"].startswith("3.")
    assert env["packages"]["torch"] is not None
    assert "commit" in env["git"]
    assert env["torch"]["version"] == torch.__version__
