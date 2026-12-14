import os
import sys
from pathlib import Path

if os.environ.get("MEDISCAN_TEST_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def project_root_dir() -> Path:
    return PROJECT_ROOT
