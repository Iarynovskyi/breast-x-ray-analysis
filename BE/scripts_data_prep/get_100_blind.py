import pandas as pd
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


def generate_blind_test():
    print("Finding 100 new patient not from training")

    meta_path = os.path.join(project_root, 'data', 'mimic-cxr-2.0.0-metadata.csv.gz')
    chex_path = os.path.join(project_root, 'data', 'mimic-cxr-2.0.0-chexpert.csv.gz')

    meta = pd.read_csv(meta_path)
    chex = pd.read_csv(chex_path)
    df_all = pd.merge(meta, chex, on=['subject_id', 'study_id'], how='inner')
    df_all = df_all[df_all['ViewPosition'].isin(['PA', 'AP'])].copy()

    train_pool_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df_train = pd.read_csv(train_pool_path)
    train_subjects = df_train['subject_id'].unique()

    df_unseen = df_all[~df_all['subject_id'].isin(train_subjects)].copy()

    print(f"Full count of patient: {len(df_all)}")
    print(f"Count of patient after clearning': {len(df_unseen)}")

    df_100 = df_unseen.sample(100, random_state=99).copy()

    def construct_jpg_path(row):
        sid = str(row['subject_id'])
        return f"p{sid[:2]}/p{sid}/s{row['study_id']}/{row['dicom_id']}.jpg"

    df_100['jpg_path'] = df_100.apply(construct_jpg_path, axis=1)

    out_csv = os.path.join(project_root, 'data', 'blind_100_labels.csv')
    df_100.to_csv(out_csv, index=False)

    base_url = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/"
    df_100['url'] = base_url + df_100['jpg_path']
    out_txt = os.path.join(project_root, 'data', 'blind_100_urls.txt')
    df_100['url'].to_csv(out_txt, index=False, header=False)

    print(f"Saved in data/blind_100_urls.txt")


if __name__ == "__main__":
    generate_blind_test()