"""Мітки CheXpert: NaN -> 0, -1 (невизначено) лишається -1 і маскується в лосі та метриках.

Політики U-Ones / U-Zeros / hybrid (P1-2) додаються сюди окремо; стара `preprocess_labels`
(U-Ones, -1 -> 1) живе лише в legacy/main_legacy.py.
"""

import pandas as pd

from mediscan.constants import LABELS


def load_labels(csv_path):
    """
    Уніфікована обробка міток для ВСІХ скриптів (train/val/test/thresholds/eval).
    Приймає шлях до CSV або DataFrame (DataFrame змінюється на місці, як і раніше).
    """
    df = pd.read_csv(csv_path) if isinstance(csv_path, str) else csv_path
    df[list(LABELS)] = df[list(LABELS)].fillna(0.0)
    return df


load_and_clean_labels = load_labels  # стара назва з main.py
