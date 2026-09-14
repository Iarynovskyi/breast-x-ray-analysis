import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir


def build_strict_curriculum():
    print("Dataset (80% Train / 10% Val / 10% Test)")

    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df = pd.read_csv(csv_path)
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()

    print(f"All unic photos: {len(df)}")

    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

    print(f"• Train:          {len(train_df)} (80%)")
    print(f"• Validation:     {len(val_df)}   (10%)")
    print(f"• Hold-out Test:  {len(test_df)}  (10%)")

    data_dir = os.path.join(project_root, 'data')
    train_df.to_csv(os.path.join(data_dir, 'strict_train.csv'), index=False)
    val_df.to_csv(os.path.join(data_dir, 'strict_val.csv'), index=False)
    test_df.to_csv(os.path.join(data_dir, 'strict_test.csv'), index=False)
    print("Files strict_train.csv, strict_val.csv та strict_test.csv saved")

    diseases = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
        'Lung Opacity', 'Pleural Effusion', 'Pleural Other',
        'Pneumonia', 'Pneumothorax', 'Support Devices'
    ]

    healthy_df = train_df[train_df['No Finding'] == 1.0].copy()
    disease_counts = train_df[diseases].sum().sort_values(ascending=False)
    sorted_diseases = disease_counts.index.tolist()

    phases = [
        sorted_diseases[:1],
        sorted_diseases[:3],
        sorted_diseases[:7],
        sorted_diseases
    ]

    for phase_idx, active_diseases in enumerate(phases):
        phase_dataframes = [healthy_df]
        target_count = len(healthy_df)

        for disease in active_diseases:
            disease_df = train_df[train_df[disease] == 1.0].copy()
            current_count = len(disease_df)

            if current_count == 0: continue

            if current_count < target_count:
                multiplier = target_count // current_count
                remainder = target_count % current_count
                oversampled_df = pd.concat([disease_df] * multiplier + [disease_df.sample(remainder, replace=True)])
            else:
                oversampled_df = disease_df.sample(target_count)

            phase_dataframes.append(oversampled_df)

        phase_final_df = pd.concat(phase_dataframes).sample(frac=1.0, random_state=42).reset_index(drop=True)
        filename = os.path.join(data_dir, f'strict_phase_{phase_idx + 1}.csv')
        phase_final_df.to_csv(filename, index=False)


if __name__ == "__main__":
    build_strict_curriculum()