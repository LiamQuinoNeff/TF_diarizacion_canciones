"""Construye un perfil (embedding) por cantante a partir de sus temas de referencia separados (B2).

Requiere: scripts/separate_vocals.py --model <tag> --references
Escribe data/profiles/<tag>/profiles.npz (singer_id -> vector) y profiles.json con diagnósticos:
  - por tema: segundos de voz del hablante dominante, qué fracción de la voz representa, nº de clusters
  - consistencia: coseno medio entre los temas del mismo cantante
  - separabilidad: cantante más parecido entre los demás perfiles (y su coseno)

Uso:
  python scripts/build_profiles.py                 # separador de config (separation.model)
  python scripts/build_profiles.py --stems bsrof
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assignment.profiles import (  # noqa: E402
    build_profile, dominant_speaker, normalize, profiles_dir, save_profiles)
from src.config import hf_token, load_config  # noqa: E402
from src.data.audio import load_audio, to_pyannote_input  # noqa: E402
from src.data.metadata import load_metadata  # noqa: E402
from src.separation.roformer import checkpoint_for, stems_dir  # noqa: E402

MIN_SPEECH = 30.0  # segundos de voz dominante por cantante por debajo de los cuales se avisa


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stems", default=None, help="candidato de separación (por defecto, separation.model)")
    parser.add_argument("--device", default=None, help="cuda o cpu (por defecto, cuda si existe)")
    args = parser.parse_args()

    import torch

    from src.diarization.pyannote_diarizer import diarize_full, load_pipeline

    cfg = load_config()
    stems = args.stems or cfg["separation"]["model"]
    checkpoint_for(cfg, stems)  # valida el tag
    ref_root = stems_dir(cfg, stems) / "references"
    meta = load_metadata(cfg["paths"]["metadata"])
    singers = sorted({s for row in meta["singers"] for s in row})
    missing = [s for s in singers if not any((ref_root / s).glob("*.wav"))]
    if missing:
        print(f"ERROR: sin referencias separadas para {missing} en {ref_root}. "
              f"Ejecuta: python scripts/separate_vocals.py --model {stems} --references")
        return 1

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = load_pipeline(cfg["diarization"]["model"], hf_token(), device)
    sr = cfg["audio"]["sample_rate"]

    profiles, info = {}, {"stems": stems, "checkpoint": checkpoint_for(cfg, stems),
                          "model": cfg["diarization"]["model"], "embedding": cfg["embedding"]["model"],
                          "device": device, "created": datetime.now().isoformat(timespec="seconds"),
                          "singers": {}}
    warnings = 0
    for singer in singers:
        items = []
        for path in sorted((ref_root / singer).glob("*.wav")):
            start = time.perf_counter()
            ann, emb = diarize_full(pipeline, to_pyannote_input(load_audio(path, sr), sr), uri=path.stem)
            try:
                item = dominant_speaker(ann, emb)
            except ValueError as e:
                print(f"AVISO {singer}/{path.name}: {e}")
                warnings += 1
                continue
            item["file"] = path.name
            item["seconds"] = round(time.perf_counter() - start, 2)
            items.append(item)
        if not items:
            print(f"ERROR {singer}: ningún tema utilizable")
            return 1
        profiles[singer] = build_profile(items)
        vecs = [normalize(it["embedding"]) for it in items]
        consistency = float(np.mean([a @ b for a, b in combinations(vecs, 2)])) if len(vecs) > 1 else float("nan")
        speech = sum(it["speech"] for it in items)
        info["singers"][singer] = {
            "files": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in it.items() if k != "embedding"}
                      for it in items],
            "speech_seconds": round(speech, 1),
            "consistency": round(consistency, 4),
        }
        flag = "  AVISO: poca voz" if speech < MIN_SPEECH else ""
        warnings += bool(flag)
        print(f"{singer:22s} {len(items)} temas, {speech:6.1f} s de voz dominante, "
              f"coseno entre temas {consistency:.3f}{flag}")

    # separabilidad: el perfil más parecido de otro cantante
    names = sorted(profiles)
    P = np.stack([profiles[s] for s in names])
    sim = P @ P.T
    np.fill_diagonal(sim, -np.inf)
    for i, s in enumerate(names):
        j = int(np.argmax(sim[i]))
        info["singers"][s]["nearest"] = {"singer": names[j], "cosine": round(float(sim[i, j]), 4)}

    out = profiles_dir(cfg, stems)
    save_profiles(out, profiles, info)
    print(f"\n{len(profiles)} perfiles guardados en {out} ({warnings} avisos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
