# Contexto del proyecto: identificación de cantantes en canciones

> Archivo de contexto para trabajar con Claude Code. Léelo completo antes de tocar código y actualízalo cuando cambie una decisión. Las partes marcadas como `[POR DEFINIR]` aún no están decididas: pregunta antes de asumirlas.

## 1. Qué estamos construyendo

Sistema que identifica automáticamente qué intérprete canta en cada segmento de una canción con varios cantantes (duetos y colaboraciones).

- **Entrada:** audio de una canción y la lista de sus intérpretes, tomada de los metadatos.
- **Salida:** segmentos `(inicio, fin, cantante)`.
- **Diferencia con la diarización clásica:** el número de intérpretes es conocido y las etiquetas finales son identidades reales, no anónimas.
- **Ejemplo:** si se sabe que cantan Bruno Mars y Lady Gaga, el sistema decide quién es quién en cada segmento.
- **Fuera de alcance:** identificar cantantes cuando no hay metadatos.

Contexto académico: proyecto grupal de Deep Learning. Estamos preparando el **segundo avance** (asesoría entre el 7 y el 11 de diciembre de 2026). El documento del avance ya tiene su estructura; el código debe producir los resultados que van en él.

## 2. Qué necesita el código para este avance

Prioridad: tener **al menos B0 con números** (DER y JER sobre una muestra anotada). Si alcanza el tiempo, B1 y B2.

| Variante | Descripción | Qué permite evaluar |
| --- | --- | --- |
| B0 | pyannote sobre la mezcla completa | Línea base, sin adaptación a música |
| B1 | Separación de voz (BS/Mel-RoFormer) y luego pyannote | Efecto de aislar la voz |
| B2 | B1 más embeddings por segmento y asignación a perfiles de cada cantante | Aporte de usar los metadatos |
| Opcional | Whisper para alinear letra y segmentar por frases | Por decidir, no es prioridad |

Experimentos previstos: E1 (B0 frente a B1), E2 (B1 frente a B2), E3 (distintos modelos de embedding en B2), E4 (resultados por tipo de canción).

## 3. Stack

- Python, con entorno reproducible (`requirements.txt` con versiones fijadas).
- pyannote.audio 4.2.0 con el pipeline `pyannote/speaker-diarization-community-1`, a través de Hugging Face (requiere aceptar las condiciones del modelo y un token en variable de entorno `HF_TOKEN`; nunca en el repositorio).
- Ejecución en Google Colab con GPU; torch/torchaudio los aporta Colab (no se fijan en `requirements.txt`).
- BS-RoFormer / Mel-Band RoFormer para separación de voz. `[POR DEFINIR: implementación y checkpoint concretos]`
- Embeddings de hablante para B2: candidatos ECAPA-TDNN u otros modelos preentrenados. `[POR DEFINIR]`
- `pyannote.metrics` para DER y JER.
- Whisper: solo si se decide incluirlo.
- Enfoque SDD (desarrollo guiado por especificaciones): las especificaciones viven en `specs/`, un archivo por etapa (formato ligero inspirado en Spec Kit).

## 4. Estructura sugerida del repositorio

```
.
├── context.md
├── README.md
├── requirements.txt
├── specs/                 # especificaciones (SDD)
├── data/
│   ├── audio/             # canciones (no se suben al repo)
│   ├── annotations/       # RTTM de referencia, uno por canción
│   ├── references/        # audio de referencia por cantante (perfiles)
│   └── metadata.csv       # canción, intérpretes, duración, género
├── src/
│   ├── data/              # carga de audio, lectura de metadatos y RTTM
│   ├── separation/        # B1: separación de voz
│   ├── diarization/       # B0/B1: pyannote
│   ├── assignment/        # mapeo de etiquetas y matching con perfiles (B2)
│   ├── evaluation/        # DER, JER, accuracy y F1 por segmento
│   └── pipeline.py        # une las etapas según la variante
├── scripts/
│   ├── run_variant.py     # ejecuta B0, B1 o B2 sobre la muestra
│   └── evaluate.py        # genera la tabla de resultados
├── notebooks/             # exploración, no es el código final
└── results/               # salidas RTTM y tablas de métricas
```

Los datos de audio y los modelos descargados van en `.gitignore`.

## 5. Formatos y convenciones

- **Anotaciones y predicciones:** RTTM, una línea por segmento. El identificador de hablante es el nombre del cantante.
- **Metadatos:** `data/metadata.csv` con columnas `song_id, title, singers, duration, genre`. `singers` son `singer_id` separados por `;`.
- **Identificadores:** `song_id` y `singer_id` en minúsculas y con guiones bajos; el mismo `song_id` nombra el audio, el RTTM de referencia y las predicciones. En RTTM el hablante es el `singer_id`.
- **Audio:** 16 kHz mono tras la carga.
- **Reproducibilidad:** fijar semillas, guardar la configuración de cada ejecución junto con sus resultados y no sobrescribir salidas de ejecuciones anteriores.
- **Código:** funciones pequeñas con tipado y docstring breve; la configuración (rutas, umbrales, modelos) va en un archivo, no en el código.

## 6. Evaluación

- **Métricas:** DER, JER e IER (con `pyannote.metrics`), más accuracy ponderada por duración y F1 por cantante. DER para B0/B1 (etiquetas anónimas); IER para B2.
- **Collar de tolerancia y solapamiento:** métrica oficial con collar 0 y solapamiento incluido (como el benchmark de community-1); columna complementaria con ±0.25 s (en pyannote, `collar=0.5`, porque el parámetro es el ancho total).
- **Mapeo en B0 y B1:** pyannote entrega etiquetas anónimas; para evaluar se asignan a los cantantes con la correspondencia óptima respecto a la referencia. Esto no es aplicable en uso real y debe quedar documentado en el código. B2 lo resuelve con los metadatos.
- **Tabla final:** una sola tabla comparando B0, B1 y B2 con las mismas canciones, generada por `scripts/evaluate.py`.

## 7. Orden de trabajo y criterios de aceptación

Cada paso debe quedar funcionando antes de pasar al siguiente.

1. **Entorno y estructura.** El repo se instala desde cero con `requirements.txt` y el token de Hugging Face configurado.
2. **Datos y anotaciones.** Lectura de metadatos y RTTM, con un validador que detecte segmentos mal formados o con inicio posterior al fin. Muestra inicial: 5 a 10 duetos anotados a mano.
3. **Script de evaluación.** Dado un RTTM de referencia y uno de predicción, devuelve DER, JER y accuracy por segmento. Se prueba primero con una predicción idéntica a la referencia (DER debe ser 0).
4. **B0.** pyannote sobre la mezcla, salida en RTTM y primera fila de la tabla.
5. **B1.** Separación de voz sobre la muestra, guardando los stems, y diarización sobre ellos.
6. **B2.** Perfiles por cantante desde audio de referencia, embeddings por segmento y asignación por similitud.
7. **Consolidación.** Un comando que reproduce la tabla y una línea de tiempo (predicción frente a referencia) para una canción.

## 8. Reglas para trabajar con Claude Code

- Antes de implementar algo no trivial, propón el plan y espera confirmación.
- Cambios pequeños y verificables: tras cada cambio, ejecuta lo que corresponda (tests, el validador de RTTM o la evaluación) y reporta el resultado real.
- No inventes resultados, rutas de datos ni nombres de modelos. Si falta un dato, pregunta o déjalo como `[POR DEFINIR]`.
- No subas audio, checkpoints ni credenciales al repositorio.
- Si algo contradice este archivo, señálalo y propón la actualización de `context.md`.
- Mantén una sección de **decisiones tomadas** al final de este archivo con fecha y motivo.

## 9. Pendientes de decisión

- [ ] Fuente de las canciones y del audio de referencia por cantante (y cuántos minutos por cantante).
- [x] Criterio de anotación para voces solapadas y coros (ver `specs/02-datos.md`).
- [x] Collar de tolerancia y tratamiento del solapamiento en las métricas.
- [ ] Modelo de separación y modelo de embedding concretos.
- [ ] Si se incluye Whisper en esta etapa.
- [x] Formato de las especificaciones SDD.
- [ ] Reparto de tareas entre los integrantes del equipo.

## 10. Decisiones tomadas

| Fecha | Decisión | Motivo |
| --- | --- | --- |
| 2026-12-06 | Diarización con `pyannote/speaker-diarization-community-1` (pyannote.audio 4.2.0) | Definido en el Stack del grupo; pipeline abierto más reciente |
| 2026-12-06 | Audio a 16 kHz mono | Requisito de entrada de pyannote |
| 2026-12-06 | Métrica oficial con collar 0 y solapamiento incluido; columna extra con tolerancia ±0.25 s (`collar=0.5` en pyannote, que usa el ancho total) | No ocultar errores donde cantan ambos; comparable con el benchmark de community-1 |
| 2026-12-06 | Reportar DER, JER e IER (IER principal para B2) | DER necesita mapeo de oráculo; IER mide la identificación real |
| 2026-12-06 | Salida RTTM en este avance; JSON con confianza y abstención para la entrega final | Prioridad: tener números de B0 para la asesoría |
| 2026-12-06 | Specs ligeras en `specs/`, una por etapa, inspiradas en Spec Kit | El flujo completo de Spec Kit no cabe en el plazo |
| 2026-12-06 | Muestra de 5 a 10 duetos para este avance; 30 a 50 como meta final | Plazo de la asesoría (7–11 dic.) |
| 2026-12-06 | Ejecución en Colab; datos en Drive, leídos vía la variable `DATA_DIR` | Se necesita GPU para separación y diarización |
| 2026-12-06 | Anotación en Audacity; solapamiento como etiqueta `a+b`; coros no acreditados sin etiquetar | Herramienta gratuita y conversión directa a RTTM |
| 2026-12-07 | Ad-libs como segmento aparte (no `a+b`); vocalizaciones sin letra identificables se anotan | En See You Again, tratar ad-libs como canto conjunto inflaba el DER de B0 (39.0 % → 29.4 %); el tarareo identificable es voz del cantante |
| 2026-12-08 | B1: separación con `audio-separator` 0.49.1; candidatos `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (BS-RoFormer) y `vocals_mel_band_roformer.ckpt` (Mel-Band RoFormer). Gana el de menor DER total de B1; empate (< 1 punto) → el más rápido. Ganador: `melrof` (fila del 2026-12-09) | Sin stems aislados de la muestra no se puede medir SDR; los SDR publicados vienen de evaluaciones distintas. El mismo separador se usará para las referencias de B2 |
| 2026-12-08 | Ejecución local habilitada (RTX 5070, torch 2.15.0+cu132, Python 3.14) además de Colab; notebooks 01 y 02 detectan el entorno | En Colab, la separación de las referencias superó el límite de sesión y se perdieron corridas; en local no hay límite de tiempo |
| 2026-12-09 | Separador fijado: `melrof` (`vocals_mel_band_roformer.ckpt`, Mel-Band RoFormer); se usa en B1 y para las referencias de B2 | Regla del 2026-12-08 sobre 10 canciones: DER B1 35.5 % (melrof) vs 38.0 % (bsrof) vs 45.2 % (B0); confusión 6.4 % vs 9.4 %; 13 s vs 113 s de separación por canción. Por canción quedan 5–5, así que se reporta como tendencia. Detalle en `results/e1_separacion.md` |
| 2026-12-09 | B2 con perfiles del propio pipeline: centroide del hablante dominante en cada referencia separada, promedio ponderado por voz; asignación Hungarian solo entre los intérpretes de metadata. Se evalúa con IER y % de asignación correcta | Resultado: 9/10 canciones bien asignadas; IER 35.9 % vs 35.5 % de B1 con oráculo. El error restante está en la diarización (segunda voz en solapamientos; clusters mezclados como en Rain on Me), no en la identificación. Detalle en `results/e2_perfiles.md` |
| 2026-12-09 | Consolidación: `scripts/reproduce.py` (tabla + líneas de tiempo) y figuras versionadas en `results/figures/` | Requisito de la etapa 7; con caché reproduce exactamente los números de E1 y E2 en ~2 min |
