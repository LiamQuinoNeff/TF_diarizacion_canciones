"""Evalúa corridas y genera la tabla comparativa (tabla 7.1 del avance) en results/summary.md.

Uso:
  python scripts/evaluate.py                      # todas las corridas de results/
  python scripts/evaluate.py results/<run> ...    # solo las indicadas
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.evaluation.run_eval import evaluate_run  # noqa: E402


def pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f} %"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=Path)
    args = parser.parse_args()

    cfg = load_config()
    runs = args.runs or sorted(p.parent for p in cfg["paths"]["results"].glob("*/rttm"))
    if not runs:
        print("No hay corridas en results/. Ejecuta antes scripts/run_variant.py.")
        return 1

    summaries = [s for s in (evaluate_run(r, cfg) for r in runs) if s]
    if not summaries:
        return 1

    extra = [k for k in summaries[0] if k.startswith("der_collar")]
    header = ["Corrida", "Variante", "DER", *[f"DER ±{float(k.removeprefix('der_collar')) / 2:g} s" for k in extra],
              "JER", "IER", "Asignación", "Accuracy", "F1 macro", "Mapeo", "Canciones"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for s in summaries:
        variant = s["variant"] + (f" ({s['tag']})" if s["tag"] else "")
        cells = [s["run"], variant, pct(s["der"]), *[pct(s[k]) for k in extra], pct(s["jer"]),
                 pct(s["ier"]), pct(s.get("assignment_ok")), pct(s["accuracy"]), pct(s["f1_macro"]), s["mapping"], str(s["songs"])]
        lines.append("| " + " | ".join(cells) + " |")
    collar = cfg["evaluation"]["collar"]
    note = (
        f"\nDER/JER/IER con collar {collar:g} s y solapamiento {'excluido' if cfg['evaluation']['skip_overlap'] else 'incluido'}. "
        "En pyannote el collar es el ancho total (collar 0.5 = ±0.25 s). "
        "Mapeo 'oráculo': etiquetas anónimas asignadas con la referencia (solo evaluación). "
        "IER y Asignación (% de canciones con ambos cantantes bien asignados) solo aplican cuando la salida ya usa nombres de cantante (B2).\n"
    )
    md = "\n".join(lines) + "\n" + note
    out = cfg["paths"]["results"] / "summary.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    for s in summaries:
        if s["skipped"]:
            print(f"AVISO {s['run']}: sin referencia para {s['skipped']}")
    print(f"Tabla guardada en {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
