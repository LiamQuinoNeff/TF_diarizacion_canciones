from src.config import ROOT, load_config


def test_config_loads_with_absolute_paths():
    cfg = load_config()
    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["evaluation"]["collar"] == 0.0
    assert all(p.is_absolute() and str(p).startswith(str(ROOT)) for p in cfg["paths"].values())
