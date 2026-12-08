"""Separación de voz con RoFormer (BS o Mel-Band) mediante audio-separator.

Los stems se guardan en caché, una carpeta por candidato de config.yaml:
  data/stems/<tag>/<song_id>.wav
  data/stems/<tag>/references/<singer_id>/<archivo>.wav
  data/stems/<tag>/manifest.json   checkpoint, versión y segundos por archivo
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

MANIFEST = "manifest.json"


def checkpoint_for(cfg: dict, tag: str) -> str:
    """Nombre del checkpoint del candidato `tag` (sección separation.candidates)."""
    candidates = cfg["separation"]["candidates"]
    if tag not in candidates:
        raise KeyError(f"Candidato de separación '{tag}' no está en config.yaml (hay: {list(candidates)})")
    return candidates[tag]


def stems_dir(cfg: dict, tag: str) -> Path:
    return Path(cfg["paths"]["stems"]) / tag


def song_stem(cfg: dict, tag: str, song_id: str) -> Path:
    return stems_dir(cfg, tag) / f"{song_id}.wav"


def reference_stem(cfg: dict, tag: str, singer_id: str, source: Path) -> Path:
    return stems_dir(cfg, tag) / "references" / singer_id / f"{Path(source).stem}.wav"


def read_manifest(directory: Path) -> dict:
    path = Path(directory) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_manifest(directory: Path, data: dict) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / MANIFEST).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


class VocalSeparator:
    """Carga un checkpoint una vez y extrae solo el stem vocal de cada archivo."""

    def __init__(self, checkpoint: str, model_dir: str | Path, work_dir: str | Path):
        from audio_separator.separator import Separator  # import diferido: solo hace falta en este paso

        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.separator = Separator(model_file_dir=str(model_dir), output_dir=str(self.work_dir),
                                   output_format="WAV", output_single_stem="Vocals")
        self.separator.load_model(model_filename=checkpoint)
        self.checkpoint = checkpoint

    def separate(self, source: Path, target: Path) -> float:
        """Escribe la voz de `source` en `target`. Devuelve los segundos empleados."""
        start = time.perf_counter()
        outputs = self.separator.separate(str(source), custom_output_names={"Vocals": "_vocals"})
        if not outputs:
            raise RuntimeError(f"audio-separator no devolvió el stem vocal de {source}")
        out = Path(outputs[0])
        if not out.is_absolute():
            out = self.work_dir / out
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(target))
        return time.perf_counter() - start
