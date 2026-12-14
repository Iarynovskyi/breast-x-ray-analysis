import pandas as pd

from mediscan.constants import LABELS

UNCERTAIN = -1.0
SOFT_TARGET = -2.0
_RULE_VALUE = {"ones": 1.0, "zeros": 0.0, "ignore": UNCERTAIN, "soft": SOFT_TARGET}


def load_labels(csv_path):
    df = pd.read_csv(csv_path) if isinstance(csv_path, str) else csv_path
    df[list(LABELS)] = df[list(LABELS)].fillna(0.0)
    return df


load_and_clean_labels = load_labels


def uncertain_rules(policy: str, mapping: dict | None = None) -> dict[str, str]:
    if policy == "per_class":
        mapping = mapping or {}
        return {k: mapping.get(k, "ignore") for k in LABELS}
    if policy not in _RULE_VALUE:
        raise ValueError(f"uncertain_policy: {policy!r}")
    return dict.fromkeys(LABELS, policy)


def apply_uncertain_policy(df: pd.DataFrame, policy: str, mapping: dict | None = None) -> tuple[pd.DataFrame, dict]:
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
