from pathlib import Path

from src.config import ROOT, load_config


def test_config_loads_with_absolute_paths(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    cfg = load_config()
    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["evaluation"]["collar"] == 0.0
    assert all(p.is_absolute() and str(p).startswith(str(ROOT)) for p in cfg["paths"].values())


def test_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    paths = load_config()["paths"]
    assert paths["metadata"] == tmp_path / "metadata.csv"
    assert paths["audio"] == tmp_path / "audio"
    assert paths["results"] == ROOT / "results"  # fuera de data/ no cambia


def test_results_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "res"))
    assert load_config()["paths"]["results"] == tmp_path / "res"
