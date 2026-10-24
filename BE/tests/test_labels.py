"""Характеризація `mediscan.data.labels.load_labels` (колишній main.load_and_clean_labels).

Контракт: NaN -> 0, -1 (невизначено) ЛИШАЄТЬСЯ -1, 0/1 не змінюються, інші колонки не чіпаються.
"""

import numpy as np
import pandas as pd
import pytest

from mediscan.constants import LABELS


@pytest.fixture
def raw_df():
    rows = 6
    data = {name: [np.nan, 1.0, 0.0, -1.0, np.nan, 1.0] for name in LABELS}
    data["jpg_path"] = [f"p10/p1000000{i}/s5000000{i}/img{i}.jpg" for i in range(rows)]
    data["subject_id"] = list(range(rows))
    return pd.DataFrame(data)


def test_nan_becomes_zero_and_uncertain_is_kept(raw_df):
    from mediscan.data.labels import load_and_clean_labels

    out = load_and_clean_labels(raw_df.copy())
    for name in LABELS:
        assert out[name].tolist() == [0.0, 1.0, 0.0, -1.0, 0.0, 1.0]
    assert not out[list(LABELS)].isna().any().any()


def test_only_label_values_allowed(raw_df):
    from mediscan.data.labels import load_and_clean_labels

    out = load_and_clean_labels(raw_df.copy())
    assert set(np.unique(out[list(LABELS)].values)) <= {-1.0, 0.0, 1.0}


def test_other_columns_untouched(raw_df):
    from mediscan.data.labels import load_and_clean_labels

    out = load_and_clean_labels(raw_df.copy())
    assert out["jpg_path"].tolist() == raw_df["jpg_path"].tolist()
    assert out["subject_id"].tolist() == raw_df["subject_id"].tolist()


def test_reads_csv_path(raw_df, tmp_path):
    from mediscan.data.labels import load_and_clean_labels

    p = tmp_path / "split.csv"
    raw_df.to_csv(p, index=False)
    out = load_and_clean_labels(str(p))
    assert out[LABELS[0]].tolist() == [0.0, 1.0, 0.0, -1.0, 0.0, 1.0]
