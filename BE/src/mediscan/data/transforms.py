"""Аугментації train/eval (колишній main.get_transforms).

Звичайний режим (timm-бекбони): LongestMaxSize 256 + Pad, CLAHE, ImageNet Normalize.
XRV-режим: без CLAHE і нормалізації, CenterCrop 224, uint8 (нормалізацію робить MIMICModel).

Профіль train-аугментацій (data.aug_profile, 28.10): default — як було (старі рани відтворюються бітово),
photo — додатково синтетичні «фото-артефакти» (data/photo_aug.py) на сирому знімку ДО ресайзу. Eval не змінюється.

CLAHE (P1-0, виправлено 24.10.2026): у albumentations `clip_limit=X` означає ВИПАДКОВЕ значення з (1, X).
- eval/API: фіксований clip_limit=(X, X), тож оцінка й відповіді API детерміновані;
- train: лишається діапазон (1, X) — як аугментація, саме так тренувався чемпіон run_037.
"""

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

from mediscan.constants import IMAGENET_MEAN, IMAGENET_STD

AUG_PROFILES = ("default", "photo")


def get_transforms(
    is_train=True,
    is_xrv=False,
    img_size=256,
    clahe_clip_train=2.5,
    clahe_clip_eval=2.0,
    aug_profile="default",
    aug_photo_p=None,
):
    """Повертає аугментації для тренування або валідації. Дефолти = як тренувався чемпіон.

    img_size: довша сторона + pad до квадрата (XRV: потім CenterCrop img_size - 32).
    clahe_clip_train: верхня межа випадкового clip_limit у train, тобто діапазон (1, X).
    clahe_clip_eval: фіксований clip_limit у eval (X, X).
    aug_profile: default | photo (лише train; photo — блок data/photo_aug.photo_train_ops з імовірністю aug_photo_p).
    """
    if aug_profile not in AUG_PROFILES:
        raise ValueError(f"aug_profile: {AUG_PROFILES}, отримано {aug_profile!r}")
    photo = []
    if is_train and aug_profile == "photo":
        from mediscan.data.photo_aug import PHOTO_BLOCK_P, photo_train_ops

        photo = photo_train_ops(PHOTO_BLOCK_P if aug_photo_p is None else float(aug_photo_p))
    crop = img_size - 32
    if is_xrv:
        if is_train:
            return A.Compose(
                [
                    *photo,
                    A.LongestMaxSize(max_size=img_size),
                    A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
                    A.Affine(
                        translate_percent=(-0.05, 0.05),
                        scale=(0.90, 1.10),
                        rotate=(-10, 10),
                        fill=0,
                        border_mode=cv2.BORDER_CONSTANT,
                        p=0.7,
                    ),
                    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                    A.CenterCrop(crop, crop),
                    ToTensorV2(),
                ]
            )
        return A.Compose(
            [
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.CenterCrop(crop, crop),
                ToTensorV2(),
            ]
        )

    # Для ImageNet-моделей (ConvNeXt, DenseNet, ResNet) з CLAHE
    if is_train:
        return A.Compose(
            [
                *photo,
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.CLAHE(clip_limit=clahe_clip_train, tile_grid_size=(8, 8), p=1.0),
                A.Affine(scale=(0.95, 1.05), translate_percent=(-0.04, 0.04), rotate=(-10, 10), p=0.6),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
            A.CLAHE(clip_limit=(clahe_clip_eval, clahe_clip_eval), tile_grid_size=(8, 8), p=1.0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
