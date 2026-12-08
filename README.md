# Identificación de cantantes en canciones

Dado el audio de un dueto y sus intérpretes (metadatos), el sistema devuelve segmentos `(inicio, fin, cantante)`. Proyecto grupal de Deep Learning, UTEC. Contexto completo en [context.md](context.md); especificaciones en [specs/](specs/).

## Puesta en marcha (Colab)

1. Hugging Face: aceptar las condiciones de [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) y crear un token de lectura.
2. Colab → *Secrets*: `HF_TOKEN`.
3. Drive: carpeta de datos con la estructura de [specs/02-datos.md](specs/02-datos.md); el notebook la crea y la expone al código con `DATA_DIR`.
4. Abrir [notebooks/00_setup_colab.ipynb](notebooks/00_setup_colab.ipynb) con GPU y ejecutarlo completo.

Local (opcional, Python ≥ 3.12): instalar torch ≥ 2.8 para tu plataforma, luego `pip install -r requirements.txt`, copiar `.env.example` a `.env` y ejecutar `python scripts/check_env.py`.

## Estructura

```
config.yaml      parámetros (rutas, audio, modelos, evaluación)
specs/           especificaciones por etapa (SDD)
data/            audio, anotaciones, referencias (no se sube el audio)
src/             código por etapa: data, separation, diarization, assignment, evaluation
scripts/         comandos: check_env, prepare_data, separate_vocals, run_variant, evaluate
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
| `python scripts/evaluate.py` | Evalúa todas las corridas y escribe `results/summary.md` | Listo |
| `python -m pytest` | Tests de datos, evaluación y configuración | Listo |

En Colab: [notebooks/01_b0.ipynb](notebooks/01_b0.ipynb) (datos, evaluación y B0) y [notebooks/02_b1.ipynb](notebooks/02_b1.ipynb) (separación y B1).
