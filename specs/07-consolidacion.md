# 07 · Consolidación

**Objetivo.** Un comando que reproduce la tabla del avance y una línea de tiempo (predicción frente a referencia) por canción.

**Comando.** `python scripts/reproduce.py [--song <id> ...] [--skip-runs] [--rebuild-profiles]`, con estos pasos:
1. `prepare_data`;
2. `separate_vocals` (canciones y referencias, con caché);
3. `build_profiles` (solo si faltan);
4. B0, B1 y B2 (corridas nuevas);
5. `evaluate`, que escribe `results/summary.md` con esas tres corridas;
6. `plot_timeline`, que escribe `results/figures/<song_id>.png`.

**Figura.** Por sistema, una fila por cantante y una franja de error: tramas de 10 ms en que el conjunto de cantantes predicho difiere de la referencia (omisión, falsa alarma o confusión). B0 y B1 se muestran con el mapeo oráculo, como en la evaluación; B2 con sus propias etiquetas. El color codifica la identidad (paleta categórica validada: CVD ΔE 26.6). El nombre va en cada fila, así que la identidad no depende del color. En cada sistema se anota el DER (e IER en B2) de la canción.

**Aceptación (2026-12-09).** `reproduce.py` en local (RTX 5070) termina en 2 min 20 s con caché y reproduce exactamente B0 45.2 %, B1 35.5 % y B2 IER 35.9 % / 9 de 10 asignaciones. Tests en `tests/test_timeline.py`.

**Versionado.** `results/summary.md`, `results/e1_separacion.md`, `results/e2_perfiles.md` y `results/figures/` (no contienen audio).
