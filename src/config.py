"""Carga de configuración y credenciales."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _resolve(key: str, value: str) -> Path:
    """Ruta absoluta. En Colab, DATA_DIR redirige las rutas `data/...` y RESULTS_DIR la de resultados (Drive)."""
    if key == "results" and os.environ.get("RESULTS_DIR"):
        return Path(os.environ["RESULTS_DIR"])
    rel = Path(value)
    data_dir = os.environ.get("DATA_DIR")
    if data_dir and rel.parts and rel.parts[0] == "data":
        return Path(data_dir).joinpath(*rel.parts[1:])
    return ROOT / rel


def load_config(path: str | Path | None = None) -> dict:
    """Lee config.yaml y convierte las rutas de `paths` en absolutas."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: _resolve(k, v) for k, v in cfg["paths"].items()}
    return cfg


def hf_token(required: bool = True) -> str | None:
    """Devuelve HF_TOKEN desde el entorno (o .env). Si `required`, falla cuando no existe."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    token = os.environ.get("HF_TOKEN")
    if not token and required:
        raise RuntimeError(
            "Falta HF_TOKEN. Defínelo como variable de entorno, en .env o en los Secrets de Colab."
        )
    return token
