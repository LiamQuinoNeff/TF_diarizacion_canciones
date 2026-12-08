"""Valida la muestra y convierte las etiquetas de Audacity a RTTM de referencia.

Para cada canción de metadata.csv: comprueba el audio y su duración, valida
annotations/raw/<song_id>.txt y, si no tiene errores, escribe annotations/<song_id>.rttm.
Al final imprime la tabla de la muestra (sección 3.4 del avance) y la guarda en results/sample_table.md.

Uso: python scripts/prepare_data.py [--strict]
  --strict  trata las canciones sin anotar como error (para la evaluación final)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.audio import audio_duration, find_audio  # noqa: E402
from src.data.metadata import load_metadata  # noqa: E402
from src.data.rttm import read_audacity_labels, rows_to_annotation, write_rttm  # noqa: E402
from src.data.validate import (  # noqa: E402
    check_duration,
    reference_leaks,
    validate_labels,
    validate_metadata,
)


def fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    paths = load_config()["paths"]
    df = load_metadata(paths["metadata"])
    errors: list[str] = [f"metadata: {e}" for e in validate_metadata(df)]
    warnings: list[str] = []
    table = []

    for sid, row in df.iterrows():
        audio = find_audio(paths["audio"], sid)
        if audio is None:
            errors.append(f"{sid}: no hay audio en {paths['audio']}")
            continue
        duration = audio_duration(audio)
        if msg := check_duration(row["duration"], duration):
            warnings.append(f"{sid}: {msg}")

        raw = paths["annotations_raw"] / f"{sid}.txt"
        stats = {"segments": "—", "overlap": "—", "voiced": "—"}
        if not raw.exists():
            (errors if args.strict else warnings).append(f"{sid}: sin anotación ({raw.name})")
        else:
            try:
                rows = read_audacity_labels(raw)
                song_errors = validate_labels(rows, row["singers"], duration)
            except ValueError as e:
                rows, song_errors = [], [str(e)]
            if song_errors:
                errors += [f"{sid}: {e}" for e in song_errors]
            else:
                ann = rows_to_annotation(rows, uri=sid)
                write_rttm(ann, paths["annotations"] / f"{sid}.rttm")
                voiced = ann.get_timeline().support().duration()
                overlap = ann.get_overlap().duration()
                stats = {
                    "segments": str(len(rows)),
                    "overlap": f"{100 * overlap / voiced:.1f} %" if voiced else "0 %",
                    "voiced": f"{100 * voiced / duration:.0f} %",
                }
        table.append(
            f"| {row['title']} | {', '.join(row['singers'])} | {fmt_time(duration)} | "
            f"{', '.join(row['genre'])} | {stats['segments']} | {stats['voiced']} | {stats['overlap']} |"
        )

    for leak in reference_leaks(paths["references"], list(df.index)):
        errors.append(f"posible fuga: la referencia {leak} parece una canción de la muestra")

    header = (
        "| Canción | Intérpretes | Duración | Género | Segmentos anotados | Con voz | Solapamiento |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    md = header + "\n" + "\n".join(table) + "\n"
    out = paths["results"] / "sample_table.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print("Solapamiento = % del tiempo con voz en que cantan dos o más; Con voz = % de la canción anotado.")

    for w in warnings:
        print(f"AVISO  {w}")
    for e in errors:
        print(f"ERROR  {e}")
    n_rttm = len(list(paths["annotations"].glob("*.rttm")))
    print(f"\n{len(df)} canciones, {n_rttm} RTTM de referencia, {len(errors)} errores, {len(warnings)} avisos.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
