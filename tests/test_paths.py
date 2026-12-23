import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_default_data_folder_is_in_the_repo(monkeypatch):
    monkeypatch.delenv("O2_DATA", raising=False)
    assert runpy.run_path(str(ROOT / "paths.py"))["DATA"] == ROOT / "data"
