"""Характеризація AsymmetricLossOptimized (`mediscan.training.losses`, колишній train_asl.py).

Параметри як у тренуванні: gamma_neg=3, gamma_pos=0, clip=0.05.
"""

import math

import pytest
import torch


@pytest.fixture
def asl():
    from mediscan.training.losses import AsymmetricLossOptimized

    return AsymmetricLossOptimized(gamma_neg=3, gamma_pos=0, clip=0.05)


def test_positive_at_zero_logit_is_plain_bce(asl):
    # p = 0.5, gamma_pos = 0 -> -log(0.5)
    loss = asl(torch.zeros(1, 1), torch.ones(1, 1))
    assert loss.item() == pytest.approx(math.log(2), rel=1e-6)


def test_negative_at_zero_logit_uses_clip_and_focusing(asl):
    # xs_neg = 0.5 + 0.05 = 0.55, pt = 0.55 -> -(1 - 0.55)^3 * log(0.55)
    expected = -((1 - 0.55) ** 3) * math.log(0.55)
    loss = asl(torch.zeros(1, 1), torch.zeros(1, 1))
    assert loss.item() == pytest.approx(expected, rel=1e-6)
    assert expected == pytest.approx(0.0544784, rel=1e-5)


def test_easy_negative_is_clipped_to_zero(asl):
    # p = sigmoid(-5) ≈ 0.0067 < clip -> xs_neg clamp до 1 -> log(1) = 0
    loss = asl(torch.tensor([[-5.0]]), torch.zeros(1, 1))
    assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_elementwise_shape_and_masking(asl):
    """Лосс повертається поелементно; маска -1 у train_asl обнуляє невизначені позиції."""
    logits = torch.tensor([[0.0, 2.0, -1.0]])
    labels = torch.tensor([[1.0, -1.0, 0.0]])
    mask = (labels != -1).float()
    clean = torch.where(labels == -1, torch.zeros_like(labels), labels)
    per_elem = asl(logits, clean)
    assert per_elem.shape == logits.shape
    masked_mean = (per_elem * mask).sum() / mask.sum()
    expected = (asl(logits[:, [0]], clean[:, [0]]) + asl(logits[:, [2]], clean[:, [2]])).sum() / 2
    assert masked_mean.item() == pytest.approx(expected.item(), rel=1e-6)


def test_hard_negative_penalised_more_than_easy(asl):
    easy = asl(torch.tensor([[-2.0]]), torch.zeros(1, 1)).item()
    hard = asl(torch.tensor([[2.0]]), torch.zeros(1, 1)).item()
    assert hard > easy > 0
