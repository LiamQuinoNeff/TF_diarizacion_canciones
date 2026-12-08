"""Une las etapas según la variante (B0, B1, B2)."""
from __future__ import annotations

from pyannote.core import Annotation

from src.data.audio import find_audio, load_audio, to_pyannote_input
from src.diarization.pyannote_diarizer import diarize

VARIANTS = ("B0",)  # B1 y B2 se agregan en las etapas 5 y 6


def run_song(variant: str, song_id: str, singers: list[str], cfg: dict, pipeline,
             fix_num_speakers: bool = True) -> Annotation:
    """Procesa una canción y devuelve su anotación predicha."""
    if variant not in VARIANTS:
        raise NotImplementedError(f"Variante {variant} aún no implementada (disponibles: {VARIANTS})")
    sr = cfg["audio"]["sample_rate"]
    path = find_audio(cfg["paths"]["audio"], song_id)
    if path is None:
        raise FileNotFoundError(f"No hay audio para {song_id} en {cfg['paths']['audio']}")
    # B0: la mezcla completa, sin separación
    waveform = load_audio(path, sr)
    num_speakers = len(singers) if fix_num_speakers else None
    return diarize(pipeline, to_pyannote_input(waveform, sr), uri=song_id, num_speakers=num_speakers)
