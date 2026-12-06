"""Verifica el entorno: versiones, GPU, token, carga del pipeline y una inferencia de prueba.

Escribe el reporte en results/env_check.json (sirve para la sección 4.2 del avance).

Uso: python scripts/check_env.py [--skip-model]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import hf_token, load_config  # noqa: E402


def smoke_test(pipeline, device, sample_rate: int) -> dict:
    """Diariza 10 s de audio sintético en memoria para probar la inferencia de punta a punta."""
    import torch

    torch.manual_seed(0)
    t = torch.arange(10 * sample_rate) / sample_rate
    waveform = (0.1 * torch.sin(2 * torch.pi * 220 * t) + 0.01 * torch.randn_like(t)).unsqueeze(0)
    start = time.perf_counter()
    output = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    elapsed = time.perf_counter() - start
    annotation = getattr(output, "speaker_diarization", output)  # pyannote 4 devuelve DiarizeOutput
    return {
        "device": str(device),
        "seconds": round(elapsed, 2),
        "segments": len(list(annotation.itertracks())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-model", action="store_true", help="no descarga ni ejecuta el pipeline")
    args = parser.parse_args()

    import pyannote.audio
    import pyannote.metrics
    import torch

    cfg = load_config()
    report: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "pyannote.audio": pyannote.audio.__version__,
        "pyannote.metrics": pyannote.metrics.__version__,
        "missing_paths": [k for k, p in cfg["paths"].items() if not p.exists()],
        "hf_token": hf_token(required=not args.skip_model) is not None,
        "model": cfg["diarization"]["model"],
        "model_loaded": False,
        "smoke_test": None,
        "ok": False,
    }

    if not args.skip_model:
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(report["model"], token=hf_token())
        except Exception as e:  # repos con acceso restringido lanzan error HTTP
            pipeline = None
            report["error"] = f"{type(e).__name__}: {e}"
        if pipeline is None:
            print(
                f"ERROR: no se pudo cargar {report['model']}. Revisa que el token sea válido y que "
                "hayas aceptado las condiciones del modelo en huggingface.co con la misma cuenta."
            )
        else:
            report["model_loaded"] = True
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pipeline.to(device)
            try:
                report["smoke_test"] = smoke_test(pipeline, device, cfg["audio"]["sample_rate"])
            except Exception as e:
                report["error"] = f"{type(e).__name__}: {e}"
                print(f"ERROR en la inferencia de prueba: {report['error']}")

    report["ok"] = args.skip_model or (report["model_loaded"] and report["smoke_test"] is not None)

    out = cfg["paths"]["results"] / "env_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReporte guardado en {out}")
    if not report["cuda"]:
        print("AVISO: sin GPU. En Colab: Entorno de ejecución > Cambiar tipo de entorno > T4 GPU.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
