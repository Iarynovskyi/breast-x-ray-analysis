import os
import sys
import pandas as pd
from PIL import Image

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir


def find_broken_in_df(df, root):
    bad = []
    for p in df['jpg_path']:
        full = os.path.join(root, p)
        try:
            with open(full, 'rb') as f:
                data = f.read()
            if len(data) < 100 or data[-2:] != b'\xff\xd9':
                bad.append(p)
                continue
            im = Image.open(full)
            im.load()
            if min(im.size) < 100:
                bad.append(p)
        except Exception:
            bad.append(p)
    return bad


def audit_jpegs(csv_path, root):
    df = pd.read_csv(csv_path)
    return find_broken_in_df(df, root)


if __name__ == "__main__":
    data_dir = os.path.join(project_root, 'data')
    for split in ['strict_train', 'strict_val', 'strict_test']:
        csv_path = os.path.join(data_dir, f'{split}.csv')
        if not os.path.exists(csv_path):
            continue
        bad = audit_jpegs(csv_path, project_root)
        print(f"{split}: {len(bad)} пошкоджених файлів")
        if bad:
            out_path = os.path.join(data_dir, f'broken_{split}.txt')
            pd.Series(bad).to_csv(out_path, index=False, header=False)
            print(f"  → список збережено у {out_path}")