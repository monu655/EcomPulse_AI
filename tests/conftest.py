import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecompulse import db, generate_data, pipeline  # noqa: E402


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Small synthetic dataset -> pipeline -> SQLite, shared by all tests."""
    d = tmp_path_factory.mktemp("ecp")
    raw = d / "raw"
    info = generate_data.generate(raw, seed=7, scale=0.35)
    frames = pipeline.read_raw_dir(raw)
    dbp = d / "t.db"
    res = pipeline.run_pipeline(frames, db_path=dbp, write_files=False)
    return dict(raw=raw, db=dbp, res=res, injected=info["injected"], frames=frames)


@pytest.fixture(scope="session")
def fact(built):
    return db.load_fact(built["db"])


@pytest.fixture(scope="session")
def dims(built):
    return db.load_dims(built["db"])
