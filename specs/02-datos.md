# 02 · Datos, anotación y validación

**Objetivo.** Muestra de 5 a 10 duetos anotados a mano, en RTTM, validados automáticamente.

## Contrato de datos (lo prepara el equipo)

**Identificadores.** `song_id` y `singer_id` en minúsculas, sin tildes, con guiones bajos: `die_with_a_smile`, `bruno_mars`.

**`data/metadata.csv`**

```csv
song_id,title,singers,duration,genre
die_with_a_smile,Die With A Smile,bruno_mars;lady_gaga,251.7,pop
```

- `singers`: `singer_id` separados por `;`, en el orden de los metadatos.
- `duration`: segundos (puede dejarse vacío; el código lo calcula del audio).
- `genre`: uno o más géneros separados por `;`, en minúsculas con `_` (ej. `pop_latino;reggaeton`). El primero es el principal y se usa para agrupar en E4.

**Audio.** `data/audio/<song_id>.<wav|mp3|flac|m4a>`. Cualquier frecuencia; el código lo pasa a 16 kHz mono.

**Anotaciones.** Exportación de etiquetas de Audacity en `data/annotations/raw/<song_id>.txt` (una línea por segmento: `inicio<TAB>fin<TAB>etiqueta`).

## Protocolo de anotación

1. Abrir el audio en Audacity, crear una pista de etiquetas (`Ctrl+B` sobre una selección).
2. Etiqueta = `singer_id` exacto del CSV (ej. `bruno_mars`).
3. **Solapamiento** (ambos cantan la letra principal a la vez): una sola etiqueta con ambos ids separados por `+`, ej. `bruno_mars+lady_gaga`. El conversor la divide en dos líneas RTTM solapadas.
4. **Ad-libs** (intervenciones breves de un cantante mientras el otro lleva la letra principal): segmento aparte con el id de quien los hace, superpuesto a la etiqueta del otro. No se usa `a+b`.
5. **Vocalizaciones sin letra** (tarareos, "oh", vocalises): se etiquetan con el cantante si es identificable, aunque suene junto al coro. Si no se puede identificar, no se etiquetan.
6. **Coros y voces de fondo no acreditadas o no identificables:** no se etiquetan (cuentan como "sin voz principal").
7. **Pausas** (respiraciones, silencios instrumentales) dentro de una sección: si duran más de ~1 s, cortar la etiqueta.
8. Precisión de bordes: ~0.1–0.2 s (usar zoom y la forma de onda).
9. Exportar: `Archivo > Exportar > Exportar etiquetas...` → `<song_id>.txt`.
10. **Verificación cruzada:** otra persona revisa cada archivo y registra cambios en `data/annotations/REVIEW.md` (canción, revisor, fecha, observaciones).

**Perfiles (B2).** `data/references/<singer_id>/*.wav|mp3`: 2–3 temas en solitario por cantante (≥ 5 min en total), **nunca** canciones de la muestra.

## Contrato de código (lo implementa la etapa 2)

- `src/data/audio.py`: `load_audio(path) -> (waveform[1, T], 16000)`.
- `src/data/metadata.py`: `load_metadata() -> DataFrame` con `singers` como lista.
- `src/data/rttm.py`: `read_rttm`, `write_rttm` (pyannote `Annotation`, `uri = song_id`).
- `src/data/validate.py`: reglas de validación.
- `scripts/prepare_data.py`: valida todo, convierte `raw/*.txt` → `annotations/<song_id>.rttm` (solo si la canción no tiene errores) y genera `results/sample_table.md` (sección 3.4 del avance). `--strict` trata las canciones sin anotar como error.

**Validaciones.** inicio < fin; fin ≤ duración + 0.5 s; etiqueta ∈ cantantes de la canción; sin duplicados exactos; cada `song_id` del CSV tiene audio y anotación; ningún audio de referencia coincide con una canción de la muestra (por nombre de archivo).

**Aceptación.** `python scripts/prepare_data.py --strict` sin errores sobre toda la muestra.
