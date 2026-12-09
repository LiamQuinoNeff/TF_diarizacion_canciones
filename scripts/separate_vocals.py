"""Paso previo de B1/B2: extrae la voz con un candidato RoFormer y la guarda en caché.

Requiere requirements-separation.txt. Los stems ya existentes se omiten (usa --force para rehacerlos).

Uso:
  python scripts/separate_vocals.py --model bsrof melrof --only-annotated
  python scripts/separate_vocals.py --model bsrof --references       # también los temas de referencia (B2)
  python scripts/separate_vocals.py --list                           # checkpoints RoFormer de voz disponibles
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT, load_config  # noqa: E402
from src.data.audio import AUDIO_EXTENSIONS, find_audio  # noqa: E402
from src.data.metadata import load_metadata  # noqa: E402
from src.separation.roformer import (  # noqa: E402
    VocalSeparator, checkpoint_for, read_manifest, reference_stem, song_stem, stems_dir, write_manifest)



def ensure_ffmpeg() -> bool:
    """audio-separator llama a `ffmpeg`. Si no está en el PATH, usa FFMPEG_DIR (variable de entorno o .env)."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if os.environ.get("FFMPEG_DIR"):
        os.environ["PATH"] = os.environ["FFMPEG_DIR"] + os.pathsep + os.environ["PATH"]
    if shutil.which("ffmpeg"):
        return True
    print("ERROR: no se encuentra ffmpeg. Instálalo (Windows: winget install Gyan.FFmpeg) y, si no queda en el "
          "PATH, escribe en .env la carpeta que contiene ffmpeg.exe: FFMPEG_DIR=C:\\...\\bin")
    return False


def default_model_dir() -> str:
    return os.environ.get("SEPARATOR_MODEL_DIR", str(ROOT / "models" / "audio-separator"))


def list_models() -> None:
    from audio_separator.separator import Separator

    models = Separator(info_only=True).list_supported_model_files()
    for group in models.values():
        for name, data in sorted(group.items()):
            filename = str(data.get("filename", "")) if isinstance(data, dict) else ""
            if "roformer" in (name + filename).lower():
                sdr = ((data.get("scores") or {}).get("vocals") or {}).get("SDR", "-")
                print(f"{filename:60s} SDR voz {sdr}  ({name})")


def jobs(cfg: dict, tag: str, songs: list[str], references: bool) -> list[tuple[Path, Path, str]]:
    """(origen, destino, clave del manifiesto) de todo lo que hay que separar."""
    out = []
    for sid in songs:
        src = find_audio(cfg["paths"]["audio"], sid)
        if src is None:
            print(f"AVISO: sin audio para {sid}")
            continue
        out.append((src, song_stem(cfg, tag, sid), sid))
    if references:
        ref_root = Path(cfg["paths"]["references"])
        for singer_dir in sorted(p for p in ref_root.iterdir() if p.is_dir()):
            for src in sorted(singer_dir.iterdir()):
                if src.suffix.lower() in AUDIO_EXTENSIONS:
                    out.append((src, reference_stem(cfg, tag, singer_dir.name, src),
                                f"references/{singer_dir.name}/{src.name}"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", help="candidatos de config.yaml (separation.candidates)")
    parser.add_argument("--songs", nargs="*", help="song_id a separar (por defecto, todas las de metadata)")
    parser.add_argument("--only-annotated", action="store_true", help="solo canciones con RTTM de referencia")
    parser.add_argument("--references", action="store_true", help="separa también data/references (B2)")
    parser.add_argument("--model-dir", default=None,
                        help="dónde se descargan los checkpoints (SEPARATOR_MODEL_DIR o models/audio-separator)")
    parser.add_argument("--force", action="store_true", help="rehace stems ya existentes")
    parser.add_argument("--list", action="store_true", help="lista los checkpoints RoFormer de voz y termina")
    args = parser.parse_args()

    if args.list:
        list_models()
        return 0
    if not args.model:
        parser.error("indica --model o --list")
    if not ensure_ffmpeg():
        return 1
    args.model_dir = args.model_dir or default_model_dir()

    import torch

    cfg = load_config()
    meta = load_metadata(cfg["paths"]["metadata"])
    songs = args.songs or list(meta.index)
    if args.only_annotated:
        songs = [s for s in songs if (cfg["paths"]["annotations"] / f"{s}.rttm").exists()]

    failures = 0
    for tag in args.model:
        checkpoint = checkpoint_for(cfg, tag)
        out_dir = stems_dir(cfg, tag)
        manifest = read_manifest(out_dir)
        if manifest.get("checkpoint") not in (None, checkpoint):
            print(f"ERROR: {out_dir} tiene stems de {manifest['checkpoint']}, no de {checkpoint}. "
                  "Bórralos o usa otro tag.")
            failures += 1
            continue
        # Un stem cuenta como hecho solo si está en el manifiesto: el manifiesto se escribe después de
        # mover el archivo completo, así que un corte de sesión a mitad de canción no deja un stem "válido".
        done = manifest.get("files", {})
        pending = [j for j in jobs(cfg, tag, songs, args.references)
                   if args.force or j[2] not in done or not j[1].exists()]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[{tag}] {checkpoint}: {len(pending)} archivos por separar ({len(done)} ya hechos) en {device}")
        if device == "cpu":
            print("AVISO: sin GPU la separación tarda decenas de minutos por canción. "
                  "Revisa Entorno de ejecución > Cambiar tipo de entorno > T4 GPU.")
        if not pending:
            continue

        separator = VocalSeparator(checkpoint, args.model_dir, out_dir / "_tmp")
        manifest.update({
            "tag": tag,
            "checkpoint": checkpoint,
            "updated": datetime.now().isoformat(timespec="seconds"),
            "device": device,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "audio-separator": version("audio-separator")},
        })
        manifest.setdefault("files", {})
        for src, dst, key in pending:
            print(f"  {key} ...", end=" ", flush=True)
            try:
                seconds = separator.separate(src, dst)
            except Exception as e:
                failures += 1
                print(f"ERROR {type(e).__name__}: {e}")
                continue
            manifest["files"][key] = {"seconds": round(seconds, 2)}
            write_manifest(out_dir, manifest)  # se guarda tras cada archivo por si se corta la sesión
            print(f"{seconds:.1f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
