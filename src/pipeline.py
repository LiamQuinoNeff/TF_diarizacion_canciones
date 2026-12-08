"""Une las etapas según la variante (B0, B1, B2)."""
from __future__ import annotations

from pyannote.core import Annotation

from src.data.audio import find_audio, load_audio, to_pyannote_input
from src.diarization.pyannote_diarizer import diarize
from src.separation.roformer import song_stem

VARIANTS = ("B0", "B1")  # B2 se agrega en la etapa 6


def run_song(variant: str, song_id: str, singers: list[str], cfg: dict, pipeline,
             fix_num_speakers: bool = True, stems: str | None = None) -> Annotation:
    """Procesa una canción y devuelve su anotación predicha.

    B0 usa la mezcla; B1 usa el stem vocal en caché del candidato `stems` (scripts/separate_vocals.py).
    """
    if variant not in VARIANTS:
        raise NotImplementedError(f"Variante {variant} aún no implementada (disponibles: {VARIANTS})")
    sr = cfg["audio"]["sample_rate"]
    if variant == "B1":
        if not stems:
            raise ValueError("B1 necesita el candidato de separación (stems)")
        path = song_stem(cfg, stems, song_id)
        if not path.exists():
            raise FileNotFoundError(f"Falta el stem {path}: ejecuta scripts/separate_vocals.py --model {stems}")
    else:
        path = find_audio(cfg["paths"]["audio"], song_id)
        if path is None:
            raise FileNotFoundError(f"No hay audio para {song_id} en {cfg['paths']['audio']}")
    waveform = load_audio(path, sr)
    num_speakers = len(singers) if fix_num_speakers else None
    return diarize(pipeline, to_pyannote_input(waveform, sr), uri=song_id, num_speakers=num_speakers)
