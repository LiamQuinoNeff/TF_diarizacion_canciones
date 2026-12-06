"""Carga de configuración y credenciales."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """Lee config.yaml y convierte las rutas de `paths` en absolutas."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def hf_token() -> str:
    """Devuelve HF_TOKEN desde el entorno (o .env). Falla si no existe."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Falta HF_TOKEN. Defínelo como variable de entorno, en .env o en los Secrets de Colab."
        )
    return token
