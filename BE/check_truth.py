import pandas as pd
import os


def check_ground_truth():
    target_dicom = "bf144982-b6cf15ac-2f1426e3-86d41d0f-bccf15b3"

    print(f"\n{'=' * 80}")
    print(f"DETECTOR OF TRUTH FOR IMAGE: {target_dicom}.jpg")
    print(f"{'=' * 80}")

    train_csv_path = os.path.join('data', 'mini_metadata_labels_final.csv')
    if os.path.exists(train_csv_path):
        train_df = pd.read_csv(train_csv_path)
        if target_dicom in train_df['dicom_id'].values:
            print("⚠️ TRAINING STATUS: Model SAW this image during training (Possible memorization).")
        else:
            print("✅ TRAINING STATUS: This is a completely NEW image. Model has never seen it!")

    meta_path = os.path.join('data', 'mimic-cxr-2.0.0-metadata.csv.gz')
    meta_df = pd.read_csv(meta_path)

    patient_meta = meta_df[meta_df['dicom_id'] == target_dicom]
    if patient_meta.empty:
        print("❌ Error: This dicom_id does not exist in the official MIT metadata.")
        return

    target_study_id = patient_meta.iloc[0]['study_id']
    print(f"📌 Found Study ID (Visit Number): {target_study_id}")

    new_labels_path = os.path.join('data', 'mimic-cxr-2.0.0-chexpert.csv.gz')
    labels_df = pd.read_csv(new_labels_path)
    patient_labels = labels_df[labels_df['study_id'] == target_study_id]

    print("\nOFFICIAL DOCTORS' DIAGNOSES (CheXpert Labels):")
    print("-" * 50)

    if patient_labels.empty:
        print("❌ No labels for this visit in the database.")
    else:
        row = patient_labels.iloc[0].fillna(0.0).replace(-1.0, 1.0)

        diseases = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
            'Lung Opacity', 'No Finding', 'Pleural Effusion',
            'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
        ]

        for disease in diseases:
            col_name = disease
            if disease not in row.index and disease == 'Lung Opacity' and 'Airspace Opacity' in row.index:
                col_name = 'Airspace Opacity'

            if col_name in row.index:
                is_sick = row[col_name] == 1.0
                status = "✅ HAS DISEASE" if is_sick else "❌ NO"
                print(f" {disease:<28}: {status}")

    reports_path = os.path.join('data', 'reports_clean.csv')
    if os.path.exists(reports_path):
        reports_df = pd.read_csv(reports_path)
        patient_report = reports_df[reports_df['study_id'] == target_study_id]

        print("\nDOCTOR'S ACTUAL REPORT (Text):")
        print("-" * 50)
        if not patient_report.empty:
            print(patient_report.iloc[0]['full_report'].replace('. ', '.\n'))
        else:
            print("Doctor's report for this patient has not been uploaded yet.")

    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    check_ground_truth()
