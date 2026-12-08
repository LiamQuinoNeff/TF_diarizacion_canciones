"""Lectura y escritura de RTTM y conversión desde etiquetas de Audacity."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pyannote.core import Annotation, Segment

OVERLAP_SEPARATOR = "+"


@dataclass
class LabelRow:
    """Una línea de etiquetas de Audacity: inicio, fin y cantantes (varios si hay solapamiento)."""

    line: int
    start: float
    end: float
    singers: list[str]


def read_audacity_labels(path: Path) -> list[LabelRow]:
    """Lee `inicio<TAB>fin<TAB>etiqueta`. Ignora líneas vacías y las de rango de frecuencia (empiezan con '\\')."""
    rows = []
    for i, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("\\"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"{path}:{i}: se esperaban 3 columnas separadas por TAB: {raw!r}")
        try:
            start, end = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"{path}:{i}: tiempos no numéricos: {raw!r}") from None
        singers = [s.strip() for s in parts[2].split(OVERLAP_SEPARATOR) if s.strip()]
        rows.append(LabelRow(i, start, end, singers))
    return rows


def rows_to_annotation(rows: list[LabelRow], uri: str) -> Annotation:
    """Una pista por cantante y segmento: un tramo `a+b` produce dos segmentos solapados."""
    annotation = Annotation(uri=uri)
    for row in rows:
        segment = Segment(row.start, row.end)
        for singer in row.singers:
            annotation[segment, annotation.new_track(segment)] = singer
    return annotation


def read_rttm(path: Path) -> Annotation:
    """Lee un RTTM de una sola canción (columnas SPEAKER uri canal inicio duración ... etiqueta ...)."""
    path = Path(path)
    annotation = Annotation(uri=path.stem)
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw.split()
        if not parts or parts[0] != "SPEAKER":
            continue
        if len(parts) < 8:
            raise ValueError(f"{path}:{i}: línea RTTM incompleta: {raw!r}")
        start, duration, label = float(parts[3]), float(parts[4]), parts[7]
        segment = Segment(start, start + duration)
        annotation[segment, annotation.new_track(segment)] = label
    return annotation


def write_rttm(annotation: Annotation, path: Path) -> None:
    """Escribe el RTTM creando la carpeta si hace falta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        annotation.write_rttm(f)
