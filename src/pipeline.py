"""Une las etapas según la variante.

B0: pyannote sobre la mezcla.
B1: pyannote sobre el stem vocal en caché (scripts/separate_vocals.py).
B2: B1 + asignación de cada cluster a un cantante con los perfiles (scripts/build_profiles.py).
"""
from __future__ import annotations

import numpy as np
from pyannote.core import Annotation

from src.assignment.assign import assign_clusters
from src.data.audio import find_audio, load_audio, to_pyannote_input
from src.diarization.pyannote_diarizer import diarize_full
from src.separation.roformer import song_stem

VARIANTS = ("B0", "B1", "B2")


def input_path(variant: str, song_id: str, cfg: dict, stems: str | None):
    if variant in ("B1", "B2"):
        if not stems:
            raise ValueError(f"{variant} necesita el candidato de separación (stems)")
        path = song_stem(cfg, stems, song_id)
        if not path.exists():
            raise FileNotFoundError(f"Falta el stem {path}: ejecuta scripts/separate_vocals.py --model {stems}")
        return path
    path = find_audio(cfg["paths"]["audio"], song_id)
    if path is None:
        raise FileNotFoundError(f"No hay audio para {song_id} en {cfg['paths']['audio']}")
    return path


def run_song(variant: str, song_id: str, singers: list[str], cfg: dict, pipeline,
             fix_num_speakers: bool = True, stems: str | None = None,
             profiles: dict[str, np.ndarray] | None = None) -> tuple[Annotation, dict]:
    """Procesa una canción. Devuelve la anotación predicha y datos extra para run.json.

    B0/B1 devuelven etiquetas anónimas; B2 devuelve singer_id y, en el extra, la asignación
    (similitudes cluster x cantante y margen de confianza).
    """
    if variant not in VARIANTS:
        raise NotImplementedError(f"Variante {variant} no implementada (disponibles: {VARIANTS})")
    if variant == "B2" and not profiles:
        raise ValueError("B2 necesita los perfiles de cantante")
    sr = cfg["audio"]["sample_rate"]
    waveform = load_audio(input_path(variant, song_id, cfg, stems), sr)
    num_speakers = len(singers) if fix_num_speakers else None
    annotation, embeddings = diarize_full(pipeline, to_pyannote_input(waveform, sr), uri=song_id,
                                          num_speakers=num_speakers)
    if variant != "B2":
        return annotation, {}
    if not embeddings:
        raise RuntimeError(f"pyannote no devolvió embeddings para {song_id}")
    result = assign_clusters(embeddings, singers, profiles)
    renamed = annotation.rename_labels(mapping=result["mapping"])
    renamed.uri = song_id
    return renamed, {"assignment": result}
