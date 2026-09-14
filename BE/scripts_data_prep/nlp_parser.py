import os
import re
import pandas as pd
from tqdm import tqdm


def extract_section(text, section_name):
    pattern = rf"{section_name}:\s*(.*?)(?=(?:^[A-Z][A-Z \t]+:)|\Z)"
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)

    if match:
        clean_text = match.group(1).replace('\n', ' ').strip()
        clean_text = re.sub(r'\s+', ' ', clean_text)
        return clean_text
    return ""


def parse_mimic_reports(base_dir="."):
    print("Finding conclusions of test patients")
    txt_files = []

    for root, dirs, files in os.walk(base_dir):
        if '.venv' in root or '.git' in root:
            continue

        for file in files:
            if file.endswith('.txt') and file.startswith('s'):
                txt_files.append(os.path.join(root, file))

    print(f"Find {len(txt_files)} conclusions")

    reports_data = []

    for file_path in tqdm(txt_files, desc="Parsing reports"):
        filename = os.path.basename(file_path)
        study_id_str = filename.replace('s', '').replace('.txt', '')

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()

            findings = extract_section(text, "FINDINGS")
            impression = extract_section(text, "IMPRESSION")

            if findings or impression:
                reports_data.append({
                    'study_id': int(study_id_str),
                    'findings': findings,
                    'impression': impression,
                    'full_report': f"{findings} {impression}".strip()
                })
        except Exception as e:
            print(f"Error {file_path}: {e}")

    df = pd.DataFrame(reports_data)

    output_file = '../data/reports_clean.csv'
    df.to_csv(output_file, index=False)
    print(f"Saved in: {output_file}")

    if not df.empty:
        print("\n--- Example ---")
        sample = df.iloc[0]
        print(f"Study ID:   {sample['study_id']}")
        print(f"Findings:   {sample['findings']}")
        print(f"Impression: {sample['impression']}")


if __name__ == "__main__":
    parse_mimic_reports()