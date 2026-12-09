import numpy as np
from pyannote.core import Annotation, Segment

from src.evaluation.timeline import plot_timeline, runs


def test_runs_to_segments():
    mask = np.array([0, 1, 1, 0, 0, 1], dtype=bool)
    assert runs(mask) == [(0.01, 0.02), (0.05, 0.01)]
    assert runs(np.zeros(3, dtype=bool)) == []


def test_plot_writes_png(tmp_path):
    ref = Annotation(uri="s")
    ref[Segment(0, 5)] = "a"
    ref[Segment(4, 9)] = "b"
    hyp = Annotation(uri="s")
    hyp[Segment(0, 4)] = "SPEAKER_00"
    hyp[Segment(5, 9)] = "SPEAKER_01"
    out = plot_timeline(ref, {"B1": hyp}, ["a", "b"], 10.0, tmp_path / "s.png", "prueba", {"B1": "DER x"})
    assert out.exists() and out.stat().st_size > 1000
