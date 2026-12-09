# Experimento E1: separación de voz (B0 vs B1)

Generado el 2026-12-09 en local (RTX 5070, torch 2.15.0+cu132, pyannote.audio 4.2.0, audio-separator 0.49.1). Collar 0, solapamiento incluido, mapeo oráculo. 10 canciones anotadas.

## Totales

| Corrida | Carpeta | DER | Omisión | Falsa alarma | Confusión | JER | Accuracy | F1 macro | Separación s/canción | Diarización s/canción |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | `20261209-0012_B0` | 45.2 % | 35.6 % | 1.0 % | 8.5 % | 47.2 % | 48.4 % | 68.4 % | — | 3.8 |
| B1-bsrof | `20261209-0005_B1_bsrof` | 38.0 % | 25.7 % | 3.0 % | 9.4 % | 42.0 % | 55.7 % | 71.4 % | 113.0 | 3.6 |
| B1-melrof | `20261209-0006_B1_melrof` | 35.5 % | 25.8 % | 3.3 % | 6.4 % | 39.1 % | 58.9 % | 74.9 % | 13.3 | 3.6 |

## DER por canción

| Canción | B0 | B1-bsrof | B1-melrof |
| --- | --- | --- | --- |
| bubble | 54.5 % | 49.6 % | 51.2 % |
| die_with_a_smile | 57.8 % | 53.7 % | 41.0 % |
| for_good | 41.5 % | 39.6 % | 39.1 % |
| just_give_me_a_reason | 50.3 % | 43.9 % | 30.6 % |
| la_bicicleta | 36.5 % | 21.9 % | 24.8 % |
| palette | 18.6 % | 13.4 % | 12.7 % |
| rain_on_me | 72.1 % | 52.6 % | 55.2 % |
| see_you_again | 29.4 % | 26.8 % | 27.5 % |
| under_pressure | 56.0 % | 41.5 % | 42.1 % |
| warrior_of_the_mind | 26.4 % | 28.5 % | 28.1 % |

## Dónde queda la voz omitida

Porcentaje del tiempo de referencia de cada tipo que la hipótesis no cubre con ninguna voz, y fracción del solapamiento de referencia que la hipótesis también marca como solapamiento.

| Corrida | Solo: sin voz detectada | Solapamiento: sin voz detectada | Solapamiento detectado como tal |
| --- | --- | --- | --- |
| B0 | 21.2 % | 15.3 % | 1.2 % |
| B1-bsrof | 11.5 % | 5.8 % | 12.8 % |
| B1-melrof | 11.4 % | 5.5 % | 11.2 % |

Referencia: {ts:.0f} s con un cantante y {to:.0f} s con solapamiento.

## Decisión

Regla fijada antes de ver resultados: menor DER total de B1; si la diferencia es < 1 punto, el más rápido. **Gana `melrof`** (`vocals_mel_band_roformer.ckpt`): 35.5 % frente a 38.0 %, y 8.5× más rápido. Por canción quedan 5–5; la ventaja total se concentra en Die With A Smile y Just Give Me a Reason (menos confusión). B0 en GPU reproduce exactamente la corrida en CPU del 2026-12-08 (diferencia máxima de DER por canción: 0).
