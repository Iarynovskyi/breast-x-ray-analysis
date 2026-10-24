import pandas as pd


def generate_txt_links():
    print("Reading local files...")
    df = pd.read_csv('../data/mini_metadata_labels_final.csv')

    unique_studies = df[['subject_id', 'study_id']].drop_duplicates()

    base_url = "https://physionet.org/files/mimic-cxr/2.1.0/files/"

    def construct_txt_url(row):
        sub_id_str = str(row['subject_id'])
        return f"{base_url}p{sub_id_str[:2]}/p{sub_id_str}/s{row['study_id']}.txt"

    unique_studies['txt_url'] = unique_studies.apply(construct_txt_url, axis=1)

    unique_studies['txt_url'].to_csv('urls_reports.txt', index=False, header=False)

    print("Saved to 'urls_reports.txt'")


if __name__ == "__main__":
    generate_txt_links()