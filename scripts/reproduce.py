"""Reproduce de punta a punta los resultados del avance (etapa 7).

Pasos (cada uno reutiliza la caché: stems, checkpoints y perfiles ya hechos no se recalculan):
  1. prepare_data      valida datos y genera los RTTM de referencia
  2. separate_vocals   voz de canciones y referencias con separation.model
  3. build_profiles    perfiles de B2 (solo si faltan, o con --rebuild-profiles)
  4. run_variant       B0, B1 y B2 sobre las canciones anotadas (corridas nuevas)
  5. evaluate          results/summary.md con esas tres corridas
  6. plot_timeline     results/figures/<song_id>.png

Uso:
  python scripts/reproduce.py                       # todo; figuras de todas las canciones
  python scripts/reproduce.py --song see_you_again  # figura de una canción
  python scripts/reproduce.py --skip-runs           # solo tabla y figuras con las últimas corridas
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def step(title: str, *args: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def last_run(results: Path, suffix: str) -> Path:
    done = [p for p in sorted(results.glob(f"*_{suffix}")) if (p / "run.json").exists()]
    if not done:
        raise SystemExit(f"ERROR: no hay corrida completa *_{suffix} en {results}")
    return done[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--song", nargs="*", help="song_id para las figuras (por defecto, todas las anotadas)")
    parser.add_argument("--skip-runs", action="store_true", help="no ejecuta los pasos 1-4")
    parser.add_argument("--rebuild-profiles", action="store_true", help="recalcula los perfiles de B2")
    args = parser.parse_args()

    cfg = load_config()
    sep = cfg["separation"]["model"]
    if not args.skip_runs:
        step("1/6 Datos", "scripts/prepare_data.py")
        step("2/6 Separación", "scripts/separate_vocals.py", "--model", sep, "--references", "--only-annotated")
        if args.rebuild_profiles or not (cfg["paths"]["profiles"] / sep / "profiles.npz").exists():
            step("3/6 Perfiles", "scripts/build_profiles.py", "--stems", sep)
        else:
            print("\n=== 3/6 Perfiles === ya existen (usa --rebuild-profiles para recalcularlos)")
        step("4/6 B0", "scripts/run_variant.py", "--variant", "B0", "--only-annotated")
        step("4/6 B1", "scripts/run_variant.py", "--variant", "B1", "--stems", sep, "--only-annotated")
        step("4/6 B2", "scripts/run_variant.py", "--variant", "B2", "--stems", sep, "--only-annotated")

    results = cfg["paths"]["results"]
    runs = [str(last_run(results, s)) for s in ("B0", f"B1_{sep}", f"B2_{sep}")]
    step("5/6 Tabla", "scripts/evaluate.py", *runs)
    step("6/6 Línea de tiempo", "scripts/plot_timeline.py", "--runs", *runs, *(["--song", *args.song] if args.song else []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
