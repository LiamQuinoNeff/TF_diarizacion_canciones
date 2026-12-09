"""Ejecuta una variante sobre la muestra y la evalúa.

Crea results/<YYYYMMDD-HHMM>_<variante>[_<tag>]/ con:
  rttm/<song_id>.rttm   predicciones
  config.yaml           copia de la configuración usada
  run.json              versiones, semilla, parámetros y tiempos por canción
  metrics.csv           métricas por canción (si hay referencias)

Uso:
  python scripts/run_variant.py --variant B0
  python scripts/run_variant.py --variant B0 --free-speakers --tag libre   # sin fijar nº de cantantes
  python scripts/run_variant.py --variant B0 --songs see_you_again
  python scripts/run_variant.py --variant B1 --stems bsrof     # requiere separate_vocals.py --model bsrof
  python scripts/run_variant.py --variant B2                   # requiere build_profiles.py
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT, hf_token, load_config  # noqa: E402
from src.data.audio import audio_duration, find_audio  # noqa: E402
from src.data.metadata import load_metadata  # noqa: E402
from src.data.rttm import write_rttm  # noqa: E402
from src.evaluation.run_eval import evaluate_run  # noqa: E402
from src.pipeline import VARIANTS, run_song  # noqa: E402
from src.assignment.profiles import load_profiles, profiles_dir  # noqa: E402
from src.separation.roformer import checkpoint_for, read_manifest, song_stem, stems_dir  # noqa: E402


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def new_run_dir(results: Path, variant: str, tag: str) -> Path:
    """Carpeta nueva con fecha; nunca sobrescribe una corrida anterior."""
    name = f"{datetime.now():%Y%m%d-%H%M}_{variant}" + (f"_{tag}" if tag else "")
    run_dir, i = results / name, 2
    while run_dir.exists():
        run_dir, i = results / f"{name}-{i}", i + 1
    (run_dir / "rttm").mkdir(parents=True)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--songs", nargs="*", help="song_id a procesar (por defecto, todas las de metadata)")
    parser.add_argument("--only-annotated", action="store_true", help="solo canciones con RTTM de referencia")
    parser.add_argument("--free-speakers", action="store_true", help="no fija num_speakers = nº de intérpretes")
    parser.add_argument("--tag", default="", help="sufijo para el nombre de la corrida")
    parser.add_argument("--device", default=None, help="cuda o cpu (por defecto, cuda si existe)")
    parser.add_argument("--stems", default=None,
                        help="B1/B2: candidato de separación (config separation.candidates); por defecto separation.model")
    args = parser.parse_args()

    import pyannote.audio
    import torch

    from src.diarization.pyannote_diarizer import load_pipeline

    cfg = load_config()
    set_seed(cfg["seed"])
    paths = cfg["paths"]
    meta = load_metadata(paths["metadata"])
    songs = args.songs or list(meta.index)
    if args.only_annotated:
        songs = [s for s in songs if (paths["annotations"] / f"{s}.rttm").exists()]
    unknown = [s for s in songs if s not in meta.index]
    if unknown:
        print(f"ERROR: song_id fuera de metadata.csv: {unknown}")
        return 1
    if not songs:
        print("No hay canciones que procesar.")
        return 1

    stems, profiles = None, None
    if args.variant in ("B1", "B2"):
        stems = args.stems or cfg["separation"]["model"]
        if stems not in cfg["separation"]["candidates"]:
            print(f"ERROR: indica --stems con uno de {list(cfg['separation']['candidates'])}")
            return 1
        args.tag = args.tag or stems
        missing = [s for s in songs if not song_stem(cfg, stems, s).exists()]
        if missing:
            print(f"ERROR: faltan stems de '{stems}' para {missing}. "
                  f"Ejecuta: python scripts/separate_vocals.py --model {stems}")
            return 1
    if args.variant == "B2":
        try:
            profiles = load_profiles(profiles_dir(cfg, stems))
        except FileNotFoundError as e:
            print(f"ERROR: {e} --stems {stems}")
            return 1
        lacking = sorted({s for sid in songs for s in meta.loc[sid, "singers"]} - set(profiles))
        if lacking:
            print(f"ERROR: faltan perfiles de {lacking}. Ejecuta: python scripts/build_profiles.py")
            return 1

    model = cfg["diarization"]["model"]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = load_pipeline(model, hf_token(), device)
    run_dir = new_run_dir(paths["results"], args.variant, args.tag)
    shutil.copy(ROOT / "config.yaml", run_dir / "config.yaml")
    fix = cfg["diarization"]["num_speakers_from_metadata"] and not args.free_speakers

    info = {
        "variant": args.variant,
        "tag": args.tag,
        "started": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "num_speakers": "metadata" if fix else "libre",
        "seed": cfg["seed"],
        "device": device,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pyannote.audio": pyannote.audio.__version__},
        "songs": {},
    }
    if stems:
        manifest = read_manifest(stems_dir(cfg, stems))
        info["separation"] = {"tag": stems, "checkpoint": checkpoint_for(cfg, stems),
                              "audio-separator": manifest.get("versions", {}).get("audio-separator")}
    if profiles is not None:
        info["profiles"] = {"dir": str(profiles_dir(cfg, stems)), "singers": len(profiles),
                            "embedding": cfg["embedding"]["model"]}
    failures = 0
    for sid in songs:
        print(f"[{args.variant}] {sid} ...", end=" ", flush=True)
        start = time.perf_counter()
        try:
            ann, extra = run_song(args.variant, sid, meta.loc[sid, "singers"], cfg, pipeline, fix, stems, profiles)
        except Exception as e:
            failures += 1
            info["songs"][sid] = {"error": f"{type(e).__name__}: {e}"}
            print(f"ERROR {e}")
            continue
        elapsed = time.perf_counter() - start
        write_rttm(ann, run_dir / "rttm" / f"{sid}.rttm")
        duration = audio_duration(find_audio(paths["audio"], sid))
        info["songs"][sid] = {"seconds": round(elapsed, 2), "rtf": round(elapsed / duration, 4),
                              "clusters": len(ann.labels()), **extra}
        line = f"{elapsed:.1f} s, {len(ann.labels())} clusters"
        if "assignment" in extra:
            a = extra["assignment"]
            line += f" | {a['mapping']} (margen {a['margin']:.3f})"
        print(line)

    info["finished"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCorrida guardada en {run_dir}")

    summary = evaluate_run(run_dir, cfg)
    if summary:
        print(f"DER {summary['der']:.3f} | JER {summary['jer']:.3f} | accuracy {summary['accuracy']:.3f} "
              f"| {summary['songs']} canciones con referencia (detalle en metrics.csv)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
