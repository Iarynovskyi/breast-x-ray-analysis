# restore_true_labels.py — запускається один раз у папці BE/
import os
import pandas as pd

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def restore_labels():
    print("🔄 Відновлення справжніх міток (-1.0, 0.0, 1.0) з офіційного архіву MIT...")
    chex = pd.read_csv('data/mimic-cxr-2.0.0-chexpert.csv.gz')
    chex[ALL_LABELS] = chex[ALL_LABELS].fillna(0.0)  # NaN -> 0.0, але -1.0 ЗАЛИШАЄМО!

    for split_file in ['mini_metadata_labels_final.csv', 'strict_train.csv', 'strict_val.csv', 'strict_test.csv']:
        path = os.path.join('data', split_file)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        # Видаляємо зіпсовані колонки міток і підтягуємо оригінальні по subject_id + study_id
        df_meta = df.drop(columns=ALL_LABELS, errors='ignore')
        df_restored = pd.merge(df_meta, chex[['subject_id', 'study_id'] + ALL_LABELS],
                               on=['subject_id', 'study_id'], how='inner')

        neg_ones = (df_restored[ALL_LABELS] == -1.0).sum().sum()
        df_restored.to_csv(path, index=False)
        print(f"✅ {split_file:<32} | Відновлено {neg_ones:>6} міток '-1.0' (Uncertain)")


if __name__ == "__main__":
    restore_labels()