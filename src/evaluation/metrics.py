"""Métricas de evaluación (spec 03): DER, JER, IER, accuracy por tramas y F1 por cantante.

Notas:
- El `collar` de pyannote es el ancho TOTAL ignorado alrededor de cada borde (mitad antes, mitad
  después): collar=0.5 equivale a la convención NIST de ±0.25 s.
- B0 y B1 producen etiquetas anónimas (SPEAKER_00...). Para accuracy y F1 se renombran con el
  mapeo óptimo respecto a la REFERENCIA. Ese mapeo es un oráculo: solo sirve para evaluar y no
  existe en uso real. B2 ya entrega nombres de cantante y se evalúa sin mapeo (IER).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
from pyannote.metrics.identification import IdentificationErrorRate

FRAME = 0.01  # segundos por trama para accuracy y F1


def is_labeled(hypothesis: Annotation, singers: list[str]) -> bool:
    """True si la hipótesis ya usa nombres de cantante (B2) en lugar de etiquetas anónimas."""
    labels = set(hypothesis.labels())
    return bool(labels) and labels <= set(singers)


def oracle_mapping(reference: Annotation, hypothesis: Annotation, uem: Timeline) -> dict:
    """Mapeo uno a uno etiqueta anónima -> cantante que minimiza el error (Hungarian, vía pyannote)."""
    return DiarizationErrorRate().optimal_mapping(reference, hypothesis, uem=uem)


def frame_matrix(annotation: Annotation, labels: list[str], n_frames: int) -> np.ndarray:
    """Matriz booleana (n_labels, n_frames): qué etiqueta está activa en cada trama."""
    m = np.zeros((len(labels), n_frames), dtype=bool)
    index = {label: i for i, label in enumerate(labels)}
    for segment, _, label in annotation.itertracks(yield_label=True):
        if label in index:
            a = max(0, int(round(segment.start / FRAME)))
            b = min(n_frames, int(round(segment.end / FRAME)))
            m[index[label], a:b] = True
    return m


class Evaluator:
    """Acumula métricas canción a canción; `summary()` da el total ponderado por duración."""

    def __init__(self, collars: list[float], skip_overlap: bool = False):
        self.collars = collars
        self.der = {c: DiarizationErrorRate(collar=c, skip_overlap=skip_overlap) for c in collars}
        self.jer = JaccardErrorRate(collar=collars[0], skip_overlap=skip_overlap)
        self.ier = IdentificationErrorRate(collar=collars[0], skip_overlap=skip_overlap)
        self.frames = {"correct": 0, "voiced": 0}
        self.per_singer = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
        self.labeled_run = True
        self.rows: list[dict] = []

    @staticmethod
    def _key(name: str, collar: float, main: float) -> str:
        return name if collar == main else f"{name}_collar{collar:g}"

    def add(self, reference: Annotation, hypothesis: Annotation, singers: list[str], duration: float) -> dict:
        """Evalúa una canción sobre toda su duración y guarda la fila."""
        uem = Timeline([Segment(0, duration)])
        main = self.collars[0]
        row: dict = {"song_id": reference.uri, "duration": round(duration, 2)}

        for c, metric in self.der.items():
            d = metric(reference, hypothesis, uem=uem, detailed=True)
            row[self._key("der", c, main)] = d["diarization error rate"]
            if c == main:
                total = d["total"] or 1.0
                row["missed"] = d["missed detection"] / total
                row["false_alarm"] = d["false alarm"] / total
                row["confusion"] = d["confusion"] / total
        row["jer"] = self.jer(reference, hypothesis, uem=uem)

        labeled = is_labeled(hypothesis, singers)
        self.labeled_run &= labeled
        row["ier"] = self.ier(reference, hypothesis, uem=uem) if labeled else float("nan")

        oracle = oracle_mapping(reference, hypothesis, uem)
        # B2: la asignación es correcta si el mapeo óptimo respecto a la referencia es la identidad
        row["assignment_ok"] = float(all(oracle.get(l, l) == l for l in hypothesis.labels())) if labeled else float("nan")
        mapped = hypothesis if labeled else hypothesis.rename_labels(mapping=oracle)
        row["mapping"] = "ninguno" if labeled else "oráculo"
        row.update(self._frame_scores(reference, mapped, singers, duration))
        self.rows.append(row)
        return row

    def _frame_scores(self, reference, hypothesis, singers, duration) -> dict:
        n = int(np.ceil(duration / FRAME))
        ref = frame_matrix(reference, singers, n)
        hyp = frame_matrix(hypothesis, singers, n)
        voiced = ref.any(axis=0)
        correct = int((voiced & (ref == hyp).all(axis=0)).sum())
        self.frames["correct"] += correct
        self.frames["voiced"] += int(voiced.sum())
        scores = {"accuracy": correct / voiced.sum() if voiced.any() else float("nan")}
        f1s = []
        for i, singer in enumerate(singers):
            tp = int((ref[i] & hyp[i]).sum())
            fp = int((~ref[i] & hyp[i]).sum())
            fn = int((ref[i] & ~hyp[i]).sum())
            for k, v in zip(("tp", "fp", "fn"), (tp, fp, fn)):
                self.per_singer[singer][k] += v
            f1s.append(_f1(tp, fp, fn))
        scores["f1_macro"] = float(np.nanmean(f1s)) if f1s else float("nan")
        return scores

    def summary(self) -> dict:
        """Totales sobre todas las canciones (DER/JER/IER ponderados por duración como en pyannote)."""
        main = self.collars[0]
        out: dict = {"songs": len(self.rows), "duration": round(sum(r["duration"] for r in self.rows), 2)}
        for c, metric in self.der.items():
            out[self._key("der", c, main)] = abs(metric)
        acc = self.der[main].accumulated_
        if acc.get("total"):
            out["missed"] = acc["missed detection"] / acc["total"]
            out["false_alarm"] = acc["false alarm"] / acc["total"]
            out["confusion"] = acc["confusion"] / acc["total"]
        out["jer"] = abs(self.jer)
        out["ier"] = abs(self.ier) if self.labeled_run and self.rows else float("nan")
        v = self.frames["voiced"]
        out["accuracy"] = self.frames["correct"] / v if v else float("nan")
        f1s = [self.singer_f1(s) for s in self.per_singer]
        out["f1_macro"] = float(np.nanmean(f1s)) if f1s else float("nan")
        out["mapping"] = "ninguno" if self.labeled_run else "oráculo"
        ok = [r["assignment_ok"] for r in self.rows if not np.isnan(r["assignment_ok"])]
        out["assignment_ok"] = float(np.mean(ok)) if ok and self.labeled_run else float("nan")
        return out

    def singer_f1(self, singer: str) -> float:
        s = self.per_singer[singer]
        return _f1(s["tp"], s["fp"], s["fn"])


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else float("nan")
