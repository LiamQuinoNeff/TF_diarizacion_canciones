"""Evalúa una carpeta de corrida (results/<run>/rttm/*.rttm) contra las referencias."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.audio import audio_duration, find_audio
from src.data.metadata import load_metadata
from src.data.rttm import read_rttm
from src.evaluation.metrics import Evaluator


def evaluate_run(run_dir: Path, cfg: dict) -> dict | None:
    """Escribe metrics.csv (una fila por canción + TOTAL) y singer_f1.csv. Devuelve el resumen."""
    run_dir = Path(run_dir)
    paths, ev_cfg = cfg["paths"], cfg["evaluation"]
    meta = load_metadata(paths["metadata"])
    evaluator = Evaluator([ev_cfg["collar"], *ev_cfg.get("extra_collars", [])], ev_cfg["skip_overlap"])
    skipped = []

    for hyp_path in sorted((run_dir / "rttm").glob("*.rttm")):
        sid = hyp_path.stem
        ref_path = paths["annotations"] / f"{sid}.rttm"
        if sid not in meta.index or not ref_path.exists():
            skipped.append(sid)
            continue
        audio = find_audio(paths["audio"], sid)
        duration = audio_duration(audio) if audio else float(meta.loc[sid, "duration"])
        evaluator.add(read_rttm(ref_path), read_rttm(hyp_path), meta.loc[sid, "singers"], duration)

    if not evaluator.rows:
        print(f"{run_dir.name}: ninguna canción con referencia; sin evaluar (omitidas: {skipped})")
        return None

    summary = evaluator.summary()
    rows = pd.DataFrame(evaluator.rows)
    total = {"song_id": "TOTAL", **{k: v for k, v in summary.items() if k in rows.columns}}
    pd.concat([rows, pd.DataFrame([total])]).to_csv(run_dir / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(
        [{"singer": s, **evaluator.per_singer[s], "f1": evaluator.singer_f1(s)} for s in evaluator.per_singer]
    ).to_csv(run_dir / "singer_f1.csv", index=False, float_format="%.4f")

    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else {}
    summary.update(run=run_dir.name, variant=run_info.get("variant", "?"), tag=run_info.get("tag", ""), skipped=skipped)
    return summary
