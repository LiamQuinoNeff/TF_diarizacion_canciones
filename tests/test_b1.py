"""B1 lee el stem vocal en caché, no la mezcla. No necesita audio-separator ni pyannote reales."""
import numpy as np
import pytest
import soundfile as sf
from pyannote.core import Annotation, Segment

from src.pipeline import run_song
from src.separation.roformer import checkpoint_for, read_manifest, song_stem, write_manifest

SR = 16000


class FakePipeline:
    """Devuelve un segmento y recuerda qué audio recibió."""

    def __call__(self, audio, num_speakers=None):
        self.waveform = audio["waveform"]
        ann = Annotation()
        ann[Segment(0, 1)] = "SPEAKER_00"
        return ann


def make_cfg(tmp_path):
    for d in ("audio", "stems"):
        (tmp_path / d).mkdir()
    return {"audio": {"sample_rate": SR},
            "paths": {"audio": tmp_path / "audio", "stems": tmp_path / "stems"},
            "separation": {"model": "[POR DEFINIR]", "candidates": {"bsrof": "x.ckpt"}}}


def test_b1_uses_stem_not_mix(tmp_path):
    cfg = make_cfg(tmp_path)
    sf.write(tmp_path / "audio" / "song.wav", np.zeros(SR, dtype=np.float32), SR)        # mezcla: silencio
    stem = song_stem(cfg, "bsrof", "song")
    stem.parent.mkdir(parents=True)
    sf.write(stem, np.full(SR, 0.5, dtype=np.float32), SR)                                 # stem: constante

    pipe = FakePipeline()
    run_song("B1", "song", ["a", "b"], cfg, pipe, stems="bsrof")
    assert float(pipe.waveform.abs().mean()) == pytest.approx(0.5, abs=1e-3)
    run_song("B0", "song", ["a", "b"], cfg, pipe)
    assert float(pipe.waveform.abs().mean()) == pytest.approx(0.0, abs=1e-6)


def test_b1_missing_stem_explains_fix(tmp_path):
    cfg = make_cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="separate_vocals.py --model bsrof"):
        run_song("B1", "song", ["a", "b"], cfg, FakePipeline(), stems="bsrof")


def test_candidates_and_manifest(tmp_path):
    cfg = make_cfg(tmp_path)
    assert checkpoint_for(cfg, "bsrof") == "x.ckpt"
    with pytest.raises(KeyError):
        checkpoint_for(cfg, "otro")
    assert read_manifest(tmp_path / "nada") == {}
    write_manifest(tmp_path / "m", {"checkpoint": "x.ckpt"})
    assert read_manifest(tmp_path / "m")["checkpoint"] == "x.ckpt"
