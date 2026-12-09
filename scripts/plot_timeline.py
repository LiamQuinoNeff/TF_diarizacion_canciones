"""Línea de tiempo referencia vs. predicciones (B0, B1, B2) para una o varias canciones.

Por defecto usa la última corrida completa de B0, B1_<sep> y B2_<sep> (sep = separation.model) y
guarda results/figures/<song_id>.png.

Uso:
  python scripts/plot_timeline.py --song see_you_again
  python scripts/plot_timeline.py                                   # todas las canciones anotadas
  python scripts/plot_timeline.py --song palette --runs results/<b0> results/<b2>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.audio import audio_duration, find_audio  # noqa: E402
from src.data.metadata import load_metadata  # noqa: E402
from src.data.rttm import read_rttm  # noqa: E402
from src.evaluation.timeline import plot_timeline  # noqa: E402


def last_run(results: Path, suffix: str) -> Path | None:
    done = [p for p in sorted(results.glob(f"*_{suffix}")) if (p / "run.json").exists()]
    return done[-1] if done else None


def run_name(run_dir: Path) -> str:
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return info["variant"] + (f" ({info['tag']})" if info.get("tag") else "")


def score_text(run_dir: Path, song_id: str) -> str:
    path = run_dir / "metrics.csv"
    if not path.exists():
        return ""
    row = pd.read_csv(path).set_index("song_id").loc[song_id]
    text = f"DER {100 * row['der']:.1f} %"
    if pd.notna(row.get("ier")):
        text += f" · IER {100 * row['ier']:.1f} %"
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--song", nargs="*", help="song_id (por defecto, todas las anotadas)")
    parser.add_argument("--runs", nargs="*", type=Path, help="carpetas de corrida (por defecto, últimas B0/B1/B2)")
    parser.add_argument("--out", type=Path, default=None, help="carpeta de salida (por defecto, results/figures)")
    args = parser.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    meta = load_metadata(paths["metadata"])
    sep = cfg["separation"]["model"]
    runs = args.runs or [r for r in (last_run(paths["results"], s) for s in ("B0", f"B1_{sep}", f"B2_{sep}")) if r]
    if not runs:
        print("No hay corridas completas en results/.")
        return 1
    songs = args.song or [p.stem for p in sorted(paths["annotations"].glob("*.rttm"))]
    out_dir = args.out or paths["results"] / "figures"

    for sid in songs:
        ref_path = paths["annotations"] / f"{sid}.rttm"
        if sid not in meta.index or not ref_path.exists():
            print(f"AVISO: {sid} sin referencia; se omite")
            continue
        systems, scores = {}, {}
        for run in runs:
            hyp = run / "rttm" / f"{sid}.rttm"
            if hyp.exists():
                name = run_name(run)
                systems[name] = read_rttm(hyp)
                scores[name] = score_text(run, sid)
        duration = audio_duration(find_audio(paths["audio"], sid))
        title = f"{meta.loc[sid, 'title']} · referencia frente a predicción"
        out = plot_timeline(read_rttm(ref_path), systems, meta.loc[sid, "singers"], duration,
                            out_dir / f"{sid}.png", title, scores)
        print(f"{sid}: {out}")
    print("Corridas: " + ", ".join(r.name for r in runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
