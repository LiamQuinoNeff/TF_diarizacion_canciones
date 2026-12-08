# 03 · Arnés de evaluación

**Objetivo.** Comparar cualquier carpeta de predicciones RTTM con la referencia, con las mismas métricas para todas las variantes.

**Entradas.** `data/annotations/<song_id>.rttm` (referencia) y `results/<run>/rttm/<song_id>.rttm` (predicción). La región evaluada es toda la canción (`0, duración`).

**Métricas** (`pyannote.metrics`, collar 0, solapamiento incluido; columna extra con ±0.25 s, que en pyannote es `collar=0.5` porque el parámetro es el ancho total):
- **DER** con mapeo óptimo de etiquetas (B0, B1, B2).
- **JER**.
- **IER** sin mapeo (solo B2, cuyas etiquetas ya son nombres de cantante).
- **Accuracy ponderada por duración** y **F1 por cantante**, por tramas de 10 ms, tras el mapeo (Hungarian con `scipy.optimize.linear_sum_assignment`). En B0/B1 el mapeo usa la referencia: es un oráculo solo válido para evaluar y queda documentado en el código.

**Salidas.** `results/<run>/metrics.csv` (una fila por canción con DER desglosado en omisión, falsa alarma y confusión, + fila TOTAL ponderada por duración), `results/<run>/singer_f1.csv` y `scripts/evaluate.py` que junta varias corridas en `results/summary.md` (tabla 7.1 del avance).

**Aceptación.**
- Predicción = referencia → DER = JER = IER = 0, accuracy = 1.
- Predicción con etiquetas renombradas → DER = 0 (prueba el mapeo); IER > 0.
- Sistema trivial "todo a un cantante" → DER coherente con el cálculo manual.
