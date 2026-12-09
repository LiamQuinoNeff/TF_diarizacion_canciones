"""B2: perfiles, asignación cluster -> cantante y métrica de asignación. Sin modelos reales."""
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from pyannote.core import Annotation, Segment

from src.assignment.assign import assign_clusters
from src.assignment.profiles import build_profile, dominant_speaker, load_profiles, save_profiles
from src.evaluation.metrics import Evaluator
from src.pipeline import run_song
from src.separation.roformer import song_stem

SR = 16000
A, B = "ana", "beto"
PROFILES = {A: np.array([1.0, 0.0, 0.0]), B: np.array([0.0, 1.0, 0.0])}


def annotation(turns):
    ann = Annotation(uri="song")
    for start, end, label in turns:
        ann[Segment(start, end), ann.new_track(Segment(start, end))] = label
    return ann


def test_assignment_follows_similarity():
    clusters = {"SPEAKER_00": np.array([0.1, 0.9, 0.0]), "SPEAKER_01": np.array([0.8, 0.2, 0.1])}
    result = assign_clusters(clusters, [A, B], PROFILES)
    assert result["mapping"] == {"SPEAKER_00": B, "SPEAKER_01": A}
    assert result["margin"] > 0


def test_extra_clusters_go_to_nearest_singer():
    clusters = {"S0": np.array([1.0, 0.0, 0.0]), "S1": np.array([0.0, 1.0, 0.0]), "S2": np.array([0.9, 0.1, 0.0])}
    assert assign_clusters(clusters, [A, B], PROFILES)["mapping"] == {"S0": A, "S1": B, "S2": A}


def test_missing_profile_is_an_error():
    with pytest.raises(KeyError):
        assign_clusters({"S0": np.ones(3)}, [A, "nadie"], PROFILES)


def test_dominant_speaker_and_weighted_profile(tmp_path):
    ann = annotation([(0, 30, "S0"), (30, 40, "S1")])
    d = dominant_speaker(ann, {"S0": np.array([2.0, 0, 0]), "S1": np.array([0, 5.0, 0])})
    assert d["speech"] == 30 and d["share"] == pytest.approx(0.75) and d["clusters"] == 2
    profile = build_profile([{"embedding": np.array([1.0, 0, 0]), "speech": 3.0},
                             {"embedding": np.array([0, 1.0, 0]), "speech": 1.0}])
    assert np.linalg.norm(profile) == pytest.approx(1.0) and profile[0] > profile[1]
    save_profiles(tmp_path, {A: profile}, {"x": 1})
    assert np.allclose(load_profiles(tmp_path)[A], profile)


class FakePipeline:
    """Imita DiarizeOutput de pyannote 4: dos clusters y sus centroides en orden de labels()."""

    def __call__(self, audio, num_speakers=None):
        ann = annotation([(0, 1, "SPEAKER_00"), (1, 2, "SPEAKER_01")])
        return SimpleNamespace(speaker_diarization=ann,
                               speaker_embeddings=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))


def test_b2_renames_clusters_with_profiles(tmp_path):
    cfg = {"audio": {"sample_rate": SR}, "paths": {"audio": tmp_path, "stems": tmp_path / "stems"}}
    stem = song_stem(cfg, "melrof", "song")
    stem.parent.mkdir(parents=True)
    sf.write(stem, np.zeros(2 * SR, dtype=np.float32), SR)
    ann, extra = run_song("B2", "song", [A, B], cfg, FakePipeline(), stems="melrof", profiles=PROFILES)
    assert sorted(ann.labels()) == [A, B]
    assert extra["assignment"]["mapping"] == {"SPEAKER_00": B, "SPEAKER_01": A}
    assert list(ann.label_timeline(B))[0] == Segment(0, 1)


def test_assignment_metric():
    ref = annotation([(0, 10, A), (10, 20, B)])
    ev = Evaluator([0.0])
    good = ev.add(ref, annotation([(0, 10, A), (10, 20, B)]), [A, B], 20)
    bad = ev.add(ref, annotation([(0, 10, B), (10, 20, A)]), [A, B], 20)
    anon = Evaluator([0.0]).add(ref, annotation([(0, 10, "S0"), (10, 20, "S1")]), [A, B], 20)
    assert good["assignment_ok"] == 1.0 and good["ier"] == 0
    assert bad["assignment_ok"] == 0.0 and bad["ier"] == 1.0
    assert np.isnan(anon["assignment_ok"])
    assert ev.summary()["assignment_ok"] == 0.5
