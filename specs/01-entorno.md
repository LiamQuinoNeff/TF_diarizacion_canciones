# 01 · Entorno y estructura

**Objetivo.** Que cualquier integrante reconstruya el entorno en Colab y cargue el pipeline de pyannote.

**Entradas.** Repo, `HF_TOKEN` (Secrets de Colab o `.env`), condiciones aceptadas de `pyannote/speaker-diarization-community-1`.

**Salidas.**
- `requirements.txt` con versiones fijadas (salvo torch/torchaudio, que vienen con Colab).
- `config.yaml`: rutas, audio 16 kHz mono, modelo de diarización, parámetros de evaluación.
- `src/config.py`: `load_config()` y `hf_token()`.
- `scripts/check_env.py`: imprime versiones, GPU, rutas faltantes y carga el pipeline.
- `notebooks/00_setup_colab.ipynb`: monta Drive, enlaza `data/`, instala y verifica.

**Aceptación.** En un runtime limpio de Colab con GPU, `python scripts/check_env.py` termina con `pipeline ... cargado` y `pytest` pasa.

**Fuera de alcance.** Entorno de separación (se define en la spec 05).
