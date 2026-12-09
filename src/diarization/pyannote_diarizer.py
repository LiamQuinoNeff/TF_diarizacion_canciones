"""Diarización con un pipeline preentrenado de pyannote (B0, B1 y B2)."""
from __future__ import annotations

import numpy as np
from pyannote.core import Annotation


def load_pipeline(model: str, token: str, device: str | None = None):
    """Carga el pipeline de Hugging Face y lo mueve a GPU si está disponible."""
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        raise RuntimeError(f"No se pudo cargar {model}: revisa HF_TOKEN y las condiciones del modelo.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(torch.device(device))
    return pipeline


def diarize_full(pipeline, audio: dict, uri: str, num_speakers: int | None = None
                 ) -> tuple[Annotation, dict[str, np.ndarray]]:
    """Como `diarize`, y además el centroide de embedding de cada etiqueta (para B2).

    pyannote 4 entrega `speaker_embeddings` ordenados como `speaker_diarization.labels()`, en el
    espacio del modelo de embedding del pipeline (no en el espacio PLDA del clustering).
    """
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    output = pipeline(audio, **kwargs)
    annotation = getattr(output, "speaker_diarization", output)  # pyannote 4 devuelve DiarizeOutput
    annotation.uri = uri
    vectors = getattr(output, "speaker_embeddings", None)
    embeddings = {} if vectors is None else dict(zip(annotation.labels(), np.asarray(vectors)))
    return annotation, embeddings


def diarize(pipeline, audio: dict, uri: str, num_speakers: int | None = None) -> Annotation:
    """Diariza audio en memoria ({'waveform', 'sample_rate'}). Devuelve etiquetas anónimas.

    Se usa `speaker_diarization` (con solapamiento) y no la versión exclusiva, porque la
    evaluación incluye los tramos donde cantan ambos.
    """
    return diarize_full(pipeline, audio, uri, num_speakers)[0]
