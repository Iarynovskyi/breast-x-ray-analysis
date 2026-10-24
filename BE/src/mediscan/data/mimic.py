"""Сирі метадані MIMIC-CXR-JPG: metadata + chexpert -> фронтальні знімки з `jpg_path`."""

import os

import pandas as pd

from mediscan.paths import get_paths

METADATA_CSV = "mimic-cxr-2.0.0-metadata.csv.gz"
CHEXPERT_CSV = "mimic-cxr-2.0.0-chexpert.csv.gz"
FRONTAL_VIEWS = ("PA", "AP")


def jpg_path_for(subject_id, study_id, dicom_id) -> str:
    """Відносний шлях у структурі PhysioNet: p10/p10000032/s50414267/<dicom>.jpg."""
    sub = str(subject_id)
    return f"p{sub[:2]}/p{sub}/s{study_id}/{dicom_id}.jpg"


def get_master_dataframe(data_dir=None):
    """
    Зчитує оригінальні CSV, об'єднує їх і генерує шляхи до зображень.
    Повертає лише фронтальні знімки (PA/AP). Мітки — СИРІ (-1/0/1/NaN).
    """
    data_dir = str(data_dir) if data_dir is not None else str(get_paths().raw_root)
    metadata_df = pd.read_csv(os.path.join(data_dir, METADATA_CSV))
    chexpert_df = pd.read_csv(os.path.join(data_dir, CHEXPERT_CSV))

    merged_df = pd.merge(metadata_df, chexpert_df, on=["subject_id", "study_id"], how="inner")
    filtered_df = merged_df[merged_df["ViewPosition"].isin(list(FRONTAL_VIEWS))].copy()
    filtered_df["jpg_path"] = [
        jpg_path_for(s, st, d)
        for s, st, d in zip(filtered_df["subject_id"], filtered_df["study_id"], filtered_df["dicom_id"], strict=True)
    ]
    return filtered_df
