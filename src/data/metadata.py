"""Lectura de data/metadata.csv."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

COLUMNS = ["song_id", "title", "singers", "duration", "genre"]
ID_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _split(value) -> list[str]:
    return [v.strip() for v in str(value).split(";") if v.strip()] if pd.notna(value) else []


def load_metadata(path: Path) -> pd.DataFrame:
    """Devuelve un DataFrame indexado por song_id; `singers` y `genre` como listas, `duration` float (NaN si falta)."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: faltan columnas {missing}. Esperadas: {COLUMNS}")
    df = df[COLUMNS].copy()
    df["song_id"] = df["song_id"].str.strip()
    df["singers"] = df["singers"].map(_split)
    df["genre"] = df["genre"].map(_split)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    return df.set_index("song_id", drop=False)
