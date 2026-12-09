"""Perfiles por cantante (B2): un embedding por cantante a partir de sus temas de referencia.

Cada tema de referencia (ya separado) pasa por el mismo pipeline de diarización que las canciones.
Del resultado se toma el centroide del hablante dominante (más tiempo de voz), lo que descarta coros
o voces invitadas que se cuelen. El perfil es el promedio ponderado por tiempo de voz de los
centroides normalizados de cada tema. Así perfiles y clusters de la canción viven en el mismo
espacio (embedding WeSpeaker del pipeline) y se calculan del mismo modo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyannote.core import Annotation


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def dominant_speaker(annotation: Annotation, embeddings: dict[str, np.ndarray]) -> dict:
    """Centroide del hablante con más tiempo de voz y qué fracción de la voz representa."""
    durations = {label: annotation.label_duration(label) for label in annotation.labels()}
    total = sum(durations.values())
    if not durations or total == 0:
        raise ValueError("el pipeline no encontró voz en el tema de referencia")
    label = max(durations, key=durations.get)
    return {"embedding": np.asarray(embeddings[label], dtype=np.float64), "speech": durations[label],
            "share": durations[label] / total, "clusters": len(durations)}


def build_profile(items: list[dict]) -> np.ndarray:
    """Promedio de centroides normalizados, ponderado por segundos de voz del hablante dominante."""
    weights = np.array([it["speech"] for it in items], dtype=np.float64)
    vectors = np.stack([normalize(it["embedding"]) for it in items])
    return normalize((weights[:, None] * vectors).sum(axis=0) / weights.sum())


def profiles_dir(cfg: dict, stems_tag: str) -> Path:
    return Path(cfg["paths"]["profiles"]) / stems_tag


def save_profiles(directory: Path, profiles: dict[str, np.ndarray], info: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "profiles.npz", **profiles)
    (directory / "profiles.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def load_profiles(directory: Path) -> dict[str, np.ndarray]:
    path = Path(directory) / "profiles.npz"
    if not path.exists():
        raise FileNotFoundError(f"No hay perfiles en {path}: ejecuta scripts/build_profiles.py")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
