# 01 · Entorno y estructura

**Objetivo.** Que cualquier integrante reconstruya el entorno en Colab y cargue el pipeline de pyannote.

**Entradas.** Repo, `HF_TOKEN` (Secrets de Colab o `.env`), condiciones aceptadas de `pyannote/speaker-diarization-community-1`.

**Salidas.**
- `requirements.txt` con versiones fijadas (salvo torch/torchaudio, que vienen con Colab).
- `config.yaml`: rutas, audio 16 kHz mono, modelo de diarización, parámetros de evaluación.
- `src/config.py`: `load_config()` y `hf_token()`. Si la variable `DATA_DIR` existe, las rutas `data/...` se leen desde ella (Drive en Colab).
- `scripts/check_env.py`: versiones, GPU, rutas faltantes, carga del pipeline e inferencia de prueba sobre 10 s sintéticos; escribe `results/env_check.json`.
- `notebooks/00_setup_colab.ipynb`: monta Drive, clona o actualiza el repo, define `DATA_DIR`, instala y verifica.

**Aceptación.** En un runtime limpio de Colab con GPU, `python scripts/check_env.py` termina con `"ok": true` (modelo cargado e inferencia de prueba en GPU) y `pytest` pasa.

**Fuera de alcance.** Entorno de separación (se define en la spec 05).
