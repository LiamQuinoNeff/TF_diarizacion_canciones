"""Reglas de validación de metadatos y anotaciones (spec 02)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.metadata import ID_PATTERN
from src.data.rttm import LabelRow

DURATION_TOLERANCE = 0.5  # segundos


def validate_metadata(df: pd.DataFrame) -> list[str]:
    """Errores de formato en metadata.csv."""
    errors = []
    for song_id, dup in df["song_id"].value_counts().items():
        if dup > 1:
            errors.append(f"song_id duplicado: {song_id}")
    for _, row in df.iterrows():
        sid = row["song_id"]
        if not ID_PATTERN.match(sid):
            errors.append(f"{sid}: song_id inválido (solo minúsculas, dígitos y _)")
        if len(row["singers"]) < 2:
            errors.append(f"{sid}: se esperan al menos 2 cantantes, hay {row['singers']}")
        for singer in row["singers"]:
            if not ID_PATTERN.match(singer):
                errors.append(f"{sid}: singer_id inválido {singer!r} (solo minúsculas, dígitos y _)")
        if len(set(row["singers"])) != len(row["singers"]):
            errors.append(f"{sid}: cantantes repetidos {row['singers']}")
    return errors


def validate_labels(rows: list[LabelRow], singers: list[str], duration: float | None) -> list[str]:
    """Errores en las etiquetas de una canción: tiempos, cantantes desconocidos y duplicados."""
    errors = []
    seen = set()
    for r in rows:
        where = f"línea {r.line}"
        if r.start < 0:
            errors.append(f"{where}: inicio negativo ({r.start})")
        if r.start >= r.end:
            errors.append(f"{where}: inicio {r.start} >= fin {r.end}")
        if duration is not None and r.end > duration + DURATION_TOLERANCE:
            errors.append(f"{where}: fin {r.end:.2f} > duración {duration:.2f}")
        if not r.singers:
            errors.append(f"{where}: etiqueta vacía")
        unknown = [s for s in r.singers if s not in singers]
        if unknown:
            errors.append(f"{where}: cantante(s) {unknown} no están en metadata {singers}")
        key = (round(r.start, 3), round(r.end, 3), tuple(sorted(r.singers)))
        if key in seen:
            errors.append(f"{where}: segmento duplicado")
        seen.add(key)
    return errors


def check_duration(declared: float, actual: float) -> str | None:
    """Aviso si la duración del CSV no coincide con la del audio (¿otra versión de la canción?)."""
    if pd.notna(declared) and abs(declared - actual) > DURATION_TOLERANCE:
        return f"duración en CSV {declared:.2f} s, en el audio {actual:.2f} s"
    return None


def reference_leaks(references_dir: Path, song_ids: list[str]) -> list[str]:
    """Archivos de referencia cuyo nombre contiene un song_id de la muestra (posible fuga de datos)."""
    if not Path(references_dir).exists():
        return []
    return [
        str(f.relative_to(references_dir))
        for f in Path(references_dir).rglob("*")
        if f.is_file() and any(sid in f.stem.lower() for sid in song_ids)
    ]
