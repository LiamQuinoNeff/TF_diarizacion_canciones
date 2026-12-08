import numpy as np
import pandas as pd
import soundfile as sf

from src.data.audio import load_audio
from src.data.metadata import load_metadata
from src.data.rttm import read_audacity_labels, read_rttm, rows_to_annotation, write_rttm
from src.data.validate import check_duration, validate_labels, validate_metadata

SINGERS = ["charlie_puth", "wiz_khalifa"]


def write_labels(tmp_path, text):
    path = tmp_path / "song.txt"
    path.write_bytes(text.encode("utf-8"))
    return path


def test_audacity_crlf_and_overlap(tmp_path):
    path = write_labels(tmp_path, "10.5\t20.0\tcharlie_puth\r\n20.0\t30.0\tcharlie_puth+wiz_khalifa\r\n\r\n")
    rows = read_audacity_labels(path)
    assert [r.singers for r in rows] == [["charlie_puth"], ["charlie_puth", "wiz_khalifa"]]
    ann = rows_to_annotation(rows, uri="song")
    assert len(list(ann.itertracks())) == 3
    assert ann.get_overlap().duration() == 10.0
    assert ann.label_duration("charlie_puth") == 19.5


def test_rttm_roundtrip(tmp_path):
    rows = read_audacity_labels(write_labels(tmp_path, "0\t5\tcharlie_puth\n4\t8\tcharlie_puth+wiz_khalifa\n"))
    ann = rows_to_annotation(rows, uri="song")
    write_rttm(ann, tmp_path / "out" / "song.rttm")
    back = read_rttm(tmp_path / "out" / "song.rttm")
    assert back.uri == "song"
    assert sorted(back.labels()) == SINGERS
    assert back.label_duration("charlie_puth") == ann.label_duration("charlie_puth")


def test_validator_catches_errors(tmp_path):
    text = "5\t3\tcharlie_puth\n0\t2\tbruno_mars\n0\t250\twiz_khalifa\n0\t2\tbruno_mars\n"
    errors = validate_labels(read_audacity_labels(write_labels(tmp_path, text)), SINGERS, duration=200.0)
    joined = " ".join(errors)
    assert "inicio 5.0 >= fin 3.0" in joined
    assert "bruno_mars" in joined
    assert "> duración" in joined
    assert "duplicado" in joined


def test_valid_labels_have_no_errors(tmp_path):
    rows = read_audacity_labels(write_labels(tmp_path, "0\t5\tcharlie_puth\n5\t9\tcharlie_puth+wiz_khalifa\n"))
    assert validate_labels(rows, SINGERS, duration=10.0) == []


def test_metadata_parsing_and_validation(tmp_path):
    csv = tmp_path / "metadata.csv"
    csv.write_text(
        "song_id,title,singers,duration,genre\n"
        "see_you_again,See You Again,wiz_khalifa;charlie_puth,229.56,pop_rap;hip_hop\n"
        "Bad-Id,X,solo-artist,,pop\n",
        encoding="utf-8",
    )
    df = load_metadata(csv)
    assert df.loc["see_you_again", "singers"] == ["wiz_khalifa", "charlie_puth"]
    assert df.loc["see_you_again", "genre"] == ["pop_rap", "hip_hop"]
    assert pd.isna(df.loc["Bad-Id", "duration"])
    errors = " ".join(validate_metadata(df))
    assert "song_id inválido" in errors and "al menos 2" in errors and "singer_id inválido" in errors


def test_duration_check():
    assert check_duration(242.0, 242.81) is not None
    assert check_duration(242.81, 242.81) is None
    assert check_duration(float("nan"), 100.0) is None


def test_load_audio_resamples_to_mono_16k(tmp_path):
    sr = 48000
    stereo = np.random.default_rng(0).standard_normal((sr, 2)).astype(np.float32) * 0.1
    sf.write(tmp_path / "a.wav", stereo, sr)
    wave = load_audio(tmp_path / "a.wav", 16000)
    assert wave.ndim == 1 and wave.dtype == np.float32 and len(wave) == 16000
