import numpy as np
import pytest
import torch

from mediscan.data.transforms import get_transforms


@pytest.fixture
def image():
    # «рентген» не квадратний, щоб перевірити LongestMaxSize + Pad
    return (np.random.default_rng(0).random((400, 300, 3)) * 255).astype(np.uint8)


@pytest.mark.parametrize("is_train", [True, False])
def test_standard_mode_shape_dtype(image, is_train):
    out = get_transforms(is_train=is_train, is_xrv=False)(image=image)["image"]
    assert out.shape == (3, 256, 256)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("is_train", [True, False])
def test_xrv_mode_shape_dtype(image, is_train):
    out = get_transforms(is_train=is_train, is_xrv=True)(image=image)["image"]
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.uint8


def test_eval_is_deterministic(image):
    """P1-0: eval/API мають давати однаковий тензор при повторних викликах (раніше CLAHE був випадковим)."""
    t = get_transforms(is_train=False)
    first = t(image=image)["image"]
    for _ in range(5):
        assert torch.equal(first, t(image=image)["image"])
    # і незалежно від глобального seed
    np.random.seed(123)
    assert torch.equal(first, get_transforms(is_train=False)(image=image)["image"])


def test_clahe_limits():
    """train: діапазон (1, 2.5) як аугментація (так тренувався чемпіон); eval: фіксований 2.0."""
    names_train = {type(t).__name__: t for t in get_transforms(True).transforms}
    names_eval = {type(t).__name__: t for t in get_transforms(False).transforms}
    assert names_train["CLAHE"].clip_limit == (1, 2.5)
    assert names_eval["CLAHE"].clip_limit == (2.0, 2.0)
    assert "Affine" not in names_eval and "HorizontalFlip" not in names_train


def test_eval_clip_limit_from_config():
    names_eval = {type(t).__name__: t for t in get_transforms(False, clahe_clip_eval=3.0).transforms}
    assert names_eval["CLAHE"].clip_limit == (3.0, 3.0)
