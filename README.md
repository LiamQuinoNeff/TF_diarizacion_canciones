# Identificación de cantantes en canciones

Dado el audio de un dueto y sus intérpretes (metadatos), el sistema devuelve segmentos `(inicio, fin, cantante)`. Proyecto grupal de Deep Learning, UTEC. Contexto completo en [context.md](context.md); especificaciones en [specs/](specs/).

## Puesta en marcha (Colab)

1. Hugging Face: aceptar las condiciones de [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) y crear un token de lectura.
2. Colab → *Secrets*: `HF_TOKEN`.
3. Drive: carpeta de datos con la estructura de [specs/02-datos.md](specs/02-datos.md); el notebook la crea y la expone al código con `DATA_DIR`.
4. Abrir [notebooks/00_setup_colab.ipynb](notebooks/00_setup_colab.ipynb) con GPU y ejecutarlo completo.

## Ejecución local (Windows con GPU NVIDIA)

Los notebooks `01_b0` y `02_b1` detectan si corren en Colab o en local. En local usan `data/` y `results/` del repo (o `DATA_DIR`/`RESULTS_DIR` si están en `.env`) y los checkpoints de separación en `models/audio-separator/` (ignorado por git).

Instalación, una sola vez, en un `.venv` dentro del repo (el control de aplicaciones bloquea entornos en carpetas temporales):

```powershell
C:\Python314\python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0+cu132 torchaudio==2.11.1+cu132 --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -r requirements.txt ipykernel
# Separación (B1/B2): audio-separator sin diffq-fixed, que no compila en Windows
.venv\Scripts\python -m pip install --no-deps audio-separator==0.49.1
.venv\Scripts\python -m pip install -r requirements-separation-windows.txt
winget install Gyan.FFmpeg   # audio-separator exige ffmpeg; si no queda en el PATH, poner FFMPEG_DIR en .env
copy .env.example .env       # y escribir HF_TOKEN
.venv\Scripts\python scripts\check_env.py
```

En VS Code, abrir el notebook y elegir el kernel `.venv`. La versión de CUDA de torch debe ser compatible con el driver (`nvidia-smi`).

`pip check` avisará que falta `diffq-fixed` y que `beartype` no cumple el pin de audio-separator: ambos son intencionales (diffq solo lo usa Demucs; beartype 0.18 no soporta Python 3.14). Si pip descarga torch muy lento, bajar el wheel con `curl -C -` y instalarlo desde el archivo.

## Estructura

```
config.yaml      parámetros (rutas, audio, modelos, evaluación)
specs/           especificaciones por etapa (SDD)
data/            audio, anotaciones, referencias (no se sube el audio)
src/             código por etapa: data, separation, diarization, assignment, evaluation
scripts/         comandos: check_env, prepare_data, separate_vocals, build_profiles, run_variant, evaluate, plot_timeline, reproduce
notebooks/       Colab y exploración
results/         una carpeta por ejecución, nunca se sobrescribe
tests/           pytest
```

## Comandos

| Comando | Qué hace | Estado |
| --- | --- | --- |
| `python scripts/check_env.py` | Verifica versiones, GPU, token y carga de pyannote | Listo |
| `python scripts/prepare_data.py` | Valida metadatos, audio y etiquetas; genera los RTTM de referencia y la tabla de la muestra | Listo |
| `python scripts/run_variant.py --variant B0 --only-annotated` | Ejecuta una variante y la evalúa (`--free-speakers` para no fijar el nº de cantantes) | B0 listo |
| `python scripts/separate_vocals.py --model bsrof melrof --only-annotated` | Extrae la voz con cada candidato RoFormer (requiere `requirements-separation.txt`) | Listo |
| `python scripts/run_variant.py --variant B1 --stems bsrof --only-annotated` | B1: pyannote sobre el stem vocal | Listo |
| `python scripts/build_profiles.py` | B2: un perfil por cantante a partir de sus referencias separadas | Listo |
| `python scripts/run_variant.py --variant B2 --only-annotated` | B2: B1 + asignación de clusters a cantantes con los perfiles | Listo |
| `python scripts/evaluate.py` | Evalúa todas las corridas y escribe `results/summary.md` | Listo |
| `python scripts/plot_timeline.py --song see_you_again` | Línea de tiempo referencia vs. B0/B1/B2 en `results/figures/` | Listo |
| `python scripts/reproduce.py` | Reproduce todo: datos, separación, perfiles, B0/B1/B2, tabla y figuras (`--skip-runs` para solo tabla y figuras) | Listo |
| `python -m pytest` | Tests de datos, evaluación y configuración | Listo |

En Colab o en local: [notebooks/01_b0.ipynb](notebooks/01_b0.ipynb) (datos, evaluación y B0), [notebooks/02_b1.ipynb](notebooks/02_b1.ipynb) (separación y B1) [notebooks/03_b2.ipynb](notebooks/03_b2.ipynb) (perfiles y B2) y [notebooks/04_consolidacion.ipynb](notebooks/04_consolidacion.ipynb) (tabla y líneas de tiempo).
