import math

from pyannote.core import Annotation, Segment

from src.evaluation.metrics import Evaluator

SINGERS = ["a", "b"]
DURATION = 30.0


def make(segments, uri="song"):
    ann = Annotation(uri=uri)
    for start, end, label in segments:
        seg = Segment(start, end)
        ann[seg, ann.new_track(seg)] = label
    return ann


REF = make([(0, 10, "a"), (10, 20, "b"), (15, 20, "a"), (22, 30, "b")])  # 15-20: solapamiento


def evaluate(hyp, collars=(0.0,)):
    ev = Evaluator(list(collars))
    row = ev.add(REF, hyp, SINGERS, DURATION)
    return row, ev.summary()


def test_identical_prediction_is_perfect():
    row, total = evaluate(REF.copy())
    assert row["der"] == 0 and row["jer"] == 0 and row["ier"] == 0
    assert row["accuracy"] == 1 and row["f1_macro"] == 1
    assert total["der"] == 0 and total["mapping"] == "ninguno"


def test_anonymous_labels_use_oracle_mapping():
    hyp = REF.rename_labels(mapping={"a": "SPEAKER_01", "b": "SPEAKER_00"})
    row, total = evaluate(hyp)
    assert row["der"] == 0 and row["accuracy"] == 1
    assert math.isnan(row["ier"]) and row["mapping"] == "oráculo"
    assert total["mapping"] == "oráculo"


def test_trivial_all_to_one_singer():
    # Referencia: a = 15 s, b = 18 s -> total 33 s de voz (con solapamiento contado doble).
    # Hipótesis: un solo cluster 0-30. Mapeado a "b": confusión = 10 (0-10) + 0 en 15-20 (b ok, a omitido = 5)
    # Falsa alarma 20-22 = 2. Omisión: a en 15-20 = 5. Confusión: 0-10 = 10. DER = (10 + 5 + 2) / 33.
    row, _ = evaluate(make([(0, 30, "X")]))
    assert abs(row["der"] - 17 / 33) < 1e-6


def test_extra_collar_column_and_shift():
    hyp = make([(0, 10.1, "a"), (10.1, 20, "b"), (15, 20, "a"), (22, 30, "b")])
    row, total = evaluate(hyp, collars=(0.0, 0.5))
    assert row["der"] > 0
    assert row["der_collar0.5"] == 0
    assert "der_collar0.5" in total
