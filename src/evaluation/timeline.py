"""Línea de tiempo de una canción: referencia frente a las predicciones de cada variante.

Por cada sistema hay una fila por cantante y una franja de error debajo (tramas de 10 ms en que el
conjunto de cantantes predicho difiere de la referencia: omisión, falsa alarma o confusión).
Las etiquetas anónimas (B0/B1) se renombran con el mapeo oráculo, como en la evaluación; B2 se
dibuja con sus propias etiquetas.

Color = identidad del cantante (dos primeros tonos de la paleta categórica validada); el nombre
del cantante va escrito en cada fila, así que la identidad no depende solo del color.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment, Timeline

from src.evaluation.metrics import FRAME, frame_matrix, is_labeled, oracle_mapping

SINGER_COLORS = ["#257de0", "#f47230"]  # slots 1-2 de la paleta categórica (validados: CVD ΔE 26.6)
ERROR_COLOR = "#666666"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def runs(mask: np.ndarray) -> list[tuple[float, float]]:
    """Tramos contiguos True de una máscara por tramas -> [(inicio_s, duración_s)]."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(a * FRAME, (b - a) * FRAME) for a, b in zip(edges[::2], edges[1::2])]


def named(reference: Annotation, hypothesis: Annotation, singers: list[str], duration: float) -> tuple[Annotation, bool]:
    """Hipótesis con nombres de cantante; True si hizo falta el mapeo oráculo."""
    if is_labeled(hypothesis, singers):
        return hypothesis, False
    uem = Timeline([Segment(0, duration)])
    return hypothesis.rename_labels(mapping=oracle_mapping(reference, hypothesis, uem)), True


def plot_timeline(reference: Annotation, systems: dict[str, Annotation], singers: list[str], duration: float,
                  out: Path, title: str, scores: dict[str, str] | None = None) -> Path:
    """Dibuja y guarda la figura (PNG). `systems`: nombre -> anotación; `scores`: nombre -> texto corto."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    scores = scores or {}
    n = int(np.ceil(duration / FRAME))
    ref_m = frame_matrix(reference, singers, n)
    rows = [("Referencia", ref_m, None, False)]
    for name, hyp in systems.items():
        hyp_named, oracle = named(reference, hyp, singers, duration)
        hyp_m = frame_matrix(hyp_named, singers, n)
        error = (ref_m != hyp_m).any(axis=0)
        rows.append((name, hyp_m, error, oracle))

    bar_h, err_h, gap = 0.8, 0.35, 0.9
    units = sum(len(singers) + (err_h + 0.25 if error is not None else 0) + gap for _, _, error, _ in rows)
    fig_h = 1.4 + units * 0.32
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=150)
    y, yticks, ylabels, group_mid = 0.0, [], [], []
    for name, matrix, error, oracle in rows:
        top = y
        for i, singer in enumerate(singers):
            ax.broken_barh(runs(matrix[i]), (y - bar_h / 2, bar_h), facecolors=SINGER_COLORS[i % 2],
                           edgecolor="white", linewidth=0.6)
            yticks.append(y)
            ylabels.append(singer)
            y -= 1.0
        if error is not None:
            ax.broken_barh(runs(error), (y + 0.5 - err_h, err_h), facecolors=ERROR_COLOR, linewidth=0)
            yticks.append(y + 0.5 - err_h / 2)
            ylabels.append("error")
            y -= err_h + 0.25
        label = name + (" · mapeo oráculo" if oracle else "")
        if name in scores:
            label += f"\n{scores[name]}"
        group_mid.append(((top + y + 1.0) / 2, label))
        y -= gap

    ax.set_yticks(yticks, ylabels, fontsize=8, color=TEXT_2)
    for ytick, text in zip(ax.get_yticklabels(), ylabels):
        if text == "error":
            ytick.set_fontstyle("italic")
    for mid, label in group_mid:
        ax.annotate(label, xy=(0, mid), xycoords=("axes fraction", "data"), xytext=(-96, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, duration)
    ax.set_ylim(y + gap - 0.3, 0.7)
    ticks = np.arange(0, duration + 1, 30)
    ax.set_xticks(ticks, [f"{int(t // 60)}:{int(t % 60):02d}" for t in ticks], fontsize=8, color=TEXT_2)
    ax.set_xlabel("tiempo (min:s)", fontsize=8, color=TEXT_2)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", color=GRID)
    handles = [Patch(color=SINGER_COLORS[i % 2], label=s) for i, s in enumerate(singers)]
    handles.append(Patch(color=ERROR_COLOR, label="error (omisión, falsa alarma o confusión)"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), frameon=False,
              fontsize=8, labelcolor=TEXT, handlelength=1.2, borderaxespad=0.3)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=26)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out
