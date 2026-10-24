"""Мітки CheXpert і їхні групи. Єдине джерело правди замість копій ALL_LABELS у скриптах.

Порядок LABELS збігається з порядком виходів моделі та колонок у strict_*.csv — не змінювати.
"""

from typing import Final

LABELS: Final[tuple[str, ...]] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)
NUM_CLASSES: Final[int] = len(LABELS)
LABEL_TO_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(LABELS)}

UKR_LABELS: Final[dict[str, str]] = {
    "Atelectasis": "Ателектаз",
    "Cardiomegaly": "Кардіомегалія",
    "Consolidation": "Консолідація",
    "Edema": "Набряк легень",
    "Enlarged Cardiomediastinum": "Розширення середостіння",
    "Fracture": "Перелом",
    "Lung Lesion": "Ураження легень",
    "Lung Opacity": "Затемнення в легенях",
    "No Finding": "Без патологій",
    "Pleural Effusion": "Плевральний випіт",
    "Pleural Other": "Інші плевральні патології",
    "Pneumonia": "Пневмонія",
    "Pneumothorax": "Пневмоторакс",
    "Support Devices": "Медичні пристрої",
}

# Значення міток у CSV CheXpert: 1 = є, 0 = немає, -1 = невизначено (маскується), NaN -> 0.
POSITIVE: Final[float] = 1.0
NEGATIVE: Final[float] = 0.0
UNCERTAIN: Final[float] = -1.0

NO_FINDING: Final[str] = "No Finding"
DEVICES: Final[tuple[str, ...]] = ("Support Devices",)
# «core-12»: лише патології (без No Finding і Support Devices), як у багатьох статтях
NON_PATHOLOGY: Final[tuple[str, ...]] = (NO_FINDING, *DEVICES)
CORE_12: Final[tuple[str, ...]] = tuple(name for name in LABELS if name not in NON_PATHOLOGY)

LABEL_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "all_14": LABELS,
    "core_12": CORE_12,
    "devices": DEVICES,
    "no_finding": (NO_FINDING,),
}

# ImageNet-нормалізація, якою користуються timm-бекбони
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
