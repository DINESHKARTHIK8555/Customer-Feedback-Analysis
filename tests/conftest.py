import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.predict import load_model  # noqa: E402
from src.train import SAMPLE_PATH, run_training  # noqa: E402


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    """Train a small model on the sample data into a temp dir (does not touch models/)."""
    d = tmp_path_factory.mktemp("trained")
    run_training(SAMPLE_PATH, d / "m.pkl", d / "results", tune=False, verbose=False)
    return load_model(d / "m.pkl")


@pytest.fixture
def csv_file():
    def make(content, name="upload.csv"):
        f = io.BytesIO(content.encode("utf-8"))
        f.name = name
        return f
    return make
