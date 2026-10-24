import os
import sys
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir


def generate_targeted_txt_links():
    data_dir = os.path.join(project_root, 'data')
    harvest_csv = os.path.join(data_dir, 'targeted_new_metadata.csv')

    if not os.path.exists(harvest_csv):
        print(f"❌ Не знайдено {harvest_csv}. Спочатку запусти harvest_targeted_images.py!")
        return

    df = pd.read_csv(harvest_csv)

    # Звіт прив'язаний до study_id, а не до dicom_id — кілька знімків можуть ділити один звіт
    unique_studies = df[['subject_id', 'study_id']].drop_duplicates()

    base_url = "https://physionet.org/files/mimic-cxr/2.1.0/files/"

    def construct_txt_url(row):
        sub_id_str = str(row['subject_id'])
        return f"{base_url}p{sub_id_str[:2]}/p{sub_id_str}/s{row['study_id']}.txt"

    unique_studies['txt_url'] = unique_studies.apply(construct_txt_url, axis=1)

    out_path = os.path.join(data_dir, 'targeted_report_urls.txt')
    unique_studies['txt_url'].to_csv(out_path, index=False, header=False)

    print(f"✅ Знайдено {len(unique_studies)} унікальних звітів для {len(df)} знімків")
    print(f"✅ Збережено у: {out_path}")


if __name__ == "__main__":
    generate_targeted_txt_links()