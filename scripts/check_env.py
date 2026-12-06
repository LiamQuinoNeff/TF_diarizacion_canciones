"""Verifica el entorno: versiones, GPU, token y carga del pipeline de pyannote.

Uso: python scripts/check_env.py [--skip-model]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import hf_token, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-model", action="store_true", help="no descarga el pipeline")
    args = parser.parse_args()

    import pyannote.audio
    import pyannote.metrics
    import torch

    cfg = load_config()
    print(f"python          {sys.version.split()[0]}")
    print(f"torch           {torch.__version__}  (CUDA: {torch.cuda.is_available()})")
    print(f"pyannote.audio  {pyannote.audio.__version__}")
    print(f"pyannote.metrics {pyannote.metrics.__version__}")

    missing = [k for k, p in cfg["paths"].items() if not p.exists()]
    print("rutas faltantes:", missing or "ninguna")

    token = hf_token()
    print("HF_TOKEN        definido")

    if args.skip_model:
        return 0

    from pyannote.audio import Pipeline

    model = cfg["diarization"]["model"]
    pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        print(f"No se pudo cargar {model}: ¿aceptaste sus condiciones en Hugging Face?")
        return 1
    print(f"pipeline        {model} cargado")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
