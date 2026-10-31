"""Спільні фікстури. Тести не торкаються даних MIMIC: усе синтетичне.

BE/ додається в sys.path, щоб характеризаційні тести могли імпортувати старі модулі
(після фази 6 тести імпортують лише `mediscan.*`; BE/ лишено в sys.path для модулів tests.*).
"""

import os
import sys
from pathlib import Path

# Тести — лише CPU: паралельно на GPU часто йде тренування, а частина коду бере device "auto".
# "-1" (не порожній рядок: у Git Bash на Windows порожня змінна просто зникає і GPU лишається видимою).
# Свідомо на GPU: MEDISCAN_TEST_GPU=1 pytest
if os.environ.get("MEDISCAN_TEST_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest

BE_ROOT = Path(__file__).resolve().parents[1]
if str(BE_ROOT) not in sys.path:
    sys.path.insert(0, str(BE_ROOT))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def be_root() -> Path:
    return BE_ROOT
