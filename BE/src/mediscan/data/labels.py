"""Мітки CheXpert: NaN -> 0, -1 (невизначено) лишається -1 і маскується в лосі та метриках.

Політики невизначених для TRAIN (P1-2, `data.uncertain_policy`); оцінка (val/test) — завжди U-Ignore:
- ignore    — -1 маскується (як було);
- ones      — -1 -> 1 (U-Ones);
- zeros     — -1 -> 0 (U-Zeros);
- per_class — правило з `data.uncertain_map` для кожного класу (ones | zeros | ignore | soft), решта — ignore;
              дефолтна мапа — CheXpert (Irvin et al., 2019): U-Ones для Atelectasis, Edema; U-Zeros для
              Cardiomegaly, Consolidation, Pleural Effusion;
- soft      — -1 -> SOFT_TARGET (-2): лос на кожному кроці підставляє випадкову ціль з `data.uncertain_soft_range`
              (дефолт [0.55, 0.85], label smoothing for uncertain). -2 існує лише в train-мітках у пам'яті.
Стара `preprocess_labels` (U-Ones для ВСІХ, з перезаписом CSV) живе лише в legacy/main_legacy.py.
"""

import pandas as pd

from mediscan.constants import LABELS

UNCERTAIN = -1.0
SOFT_TARGET = -2.0  # службове значення: «невизначено, ціль — випадкова з soft-діапазону»
_RULE_VALUE = {"ones": 1.0, "zeros": 0.0, "ignore": UNCERTAIN, "soft": SOFT_TARGET}


def load_labels(csv_path):
    """
    Уніфікована обробка міток для ВСІХ скриптів (train/val/test/thresholds/eval).
    Приймає шлях до CSV або DataFrame (DataFrame змінюється на місці, як і раніше).
    """
    df = pd.read_csv(csv_path) if isinstance(csv_path, str) else csv_path
    df[list(LABELS)] = df[list(LABELS)].fillna(0.0)
    return df


load_and_clean_labels = load_labels  # стара назва з main.py


def uncertain_rules(policy: str, mapping: dict | None = None) -> dict[str, str]:
    """Політика -> правило для кожного класу."""
    if policy == "per_class":
        mapping = mapping or {}
        return {k: mapping.get(k, "ignore") for k in LABELS}
    if policy not in _RULE_VALUE:
        raise ValueError(f"uncertain_policy: {policy!r}")
    return dict.fromkeys(LABELS, policy)


def apply_uncertain_policy(df: pd.DataFrame, policy: str, mapping: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Копія df, де -1 замінено за політикою (лише для train). Повертає (df, {клас: [правило, скільки -1]})."""
    if policy == "ignore":
        return df, {}
    df = df.copy()
    stats = {}
    for k, rule in uncertain_rules(policy, mapping).items():
        m = df[k] == UNCERTAIN
        if rule != "ignore":
            df.loc[m, k] = _RULE_VALUE[rule]
        stats[k] = [rule, int(m.sum())]
    return df, stats
