from mediscan import constants as C


def test_fourteen_labels_unique_and_ordered():
    assert C.NUM_CLASSES == 14
    assert len(set(C.LABELS)) == 14
    assert C.LABELS[0] == "Atelectasis"
    assert C.LABELS[8] == "No Finding"
    assert C.LABELS[-1] == "Support Devices"
    assert all(C.LABEL_TO_INDEX[name] == i for i, name in enumerate(C.LABELS))


def test_labels_match_legacy_code():
    """Порядок має збігатися з виходами вже натренованих ваг (classifier / dataset)."""
    import pandas as pd

    from mediscan.data.dataset import MIMICDataset
    from mediscan.models import classifier

    assert tuple(classifier.ALL_LABELS) == C.LABELS
    ds = MIMICDataset(pd.DataFrame(), image_dir=".")
    assert tuple(ds.labels) == C.LABELS


def test_ukr_labels_cover_all():
    assert set(C.UKR_LABELS) == set(C.LABELS)
    assert all(v.strip() for v in C.UKR_LABELS.values())


def test_core_12_excludes_non_pathology():
    assert len(C.CORE_12) == 12
    assert "No Finding" not in C.CORE_12
    assert "Support Devices" not in C.CORE_12
    assert list(C.CORE_12) == [x for x in C.LABELS if x in C.CORE_12]  # той самий порядок
    assert C.LABEL_GROUPS["all_14"] == C.LABELS
