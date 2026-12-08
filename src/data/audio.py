"""Carga de audio uniforme: mono, float32, a la frecuencia de config.yaml."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def find_audio(audio_dir: Path, song_id: str) -> Path | None:
    """Devuelve el archivo `<song_id>.<ext>` de la carpeta, o None si no existe."""
    for ext in AUDIO_EXTENSIONS:
        path = Path(audio_dir) / f"{song_id}{ext}"
        if path.exists():
            return path
    return None


def audio_duration(path: Path) -> float:
    """Duración en segundos leyendo solo la cabecera."""
    return float(sf.info(str(path)).duration)


def load_audio(path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Lee el audio, lo pasa a mono y lo remuestrea. Devuelve un array float32 de forma (T,).

    Se usa soundfile + scipy (y no torchaudio) para no depender de la versión de torchaudio de Colab.
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != sample_rate:
        g = gcd(sr, sample_rate)
        mono = resample_poly(mono, sample_rate // g, sr // g).astype(np.float32)
    return mono


def to_pyannote_input(waveform: np.ndarray, sample_rate: int) -> dict:
    """Formato en memoria que acepta un Pipeline de pyannote (evita decodificar con torchcodec)."""
    import torch

    return {"waveform": torch.from_numpy(waveform).unsqueeze(0), "sample_rate": sample_rate}
