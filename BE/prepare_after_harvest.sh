#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
python scripts_data_prep/merge_harvested_data.py
python scripts_data_prep/build_curriculum_strict.py
python scripts_data_prep/check_split_distribution.py
