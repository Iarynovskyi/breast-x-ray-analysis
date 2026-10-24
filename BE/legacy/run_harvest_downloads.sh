#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== [1/2] Завантаження + стиснення зображень ==="
python scripts_data_prep/download_and_resize.py --csv data/targeted_new_metadata.csv

echo "=== [2/2] Завантаження звітів ==="
wget -i data/targeted_report_urls.txt --force-directories -nH --cut-dirs=4 -c

echo "=== ГОТОВО ==="
