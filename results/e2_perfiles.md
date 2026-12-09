# Experimento E2: perfiles por cantante (B2)

Generado el 2026-12-09 en local (RTX 5070, torch 2.15.0+cu132, pyannote.audio 4.2.0). Separador `melrof`; embedding del propio pipeline (WeSpeaker de community-1). Collar 0, solapamiento incluido. 10 canciones anotadas; 18 cantantes con 3 temas de referencia cada uno.

## Totales

| Corrida | Carpeta | DER | IER | Asignación | Accuracy | F1 macro | Mapeo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1-melrof | `20261209-0006_B1_melrof` | 35.5 % | — | — | 58.9 % | 74.9 % | oráculo |
| B2-melrof | `20261209-0038_B2_melrof` | 35.5 % | 35.9 % | 9/10 | 58.5 % | 75.2 % | ninguno |

El DER de pyannote siempre usa el mapeo óptimo, por eso es idéntico en B1 y B2. En B2 la métrica honesta es el **IER** (etiquetas tal como las entrega el sistema): pasar del oráculo a los perfiles cuesta 0.3 puntos (35.5 % → 35.9 %).

## Por canción

| Canción | Asignación | Margen | Similitud cluster × cantante | DER B1 (oráculo) | IER B2 |
| --- | --- | --- | --- | --- | --- |
| bubble | correcta | 0.222 | SPEAKER_00→eve 0.78, riria 0.64; SPEAKER_01→eve 0.83, riria 0.47 | 51.2 % | 51.2 % |
| die_with_a_smile | correcta | 0.397 | SPEAKER_00→bruno_mars 0.66, lady_gaga 0.73; SPEAKER_01→bruno_mars 0.82, lady_gaga 0.49 | 41.0 % | 41.0 % |
| for_good | correcta | 0.354 | SPEAKER_00→cynthia_erivo 0.55, ariana_grande 0.73; SPEAKER_01→cynthia_erivo 0.90, ariana_grande 0.72 | 39.1 % | 39.1 % |
| just_give_me_a_reason | correcta | 0.555 | SPEAKER_00→pink 0.56, nate_ruess 0.88; SPEAKER_01→pink 0.79, nate_ruess 0.56 | 30.6 % | 30.6 % |
| la_bicicleta | correcta | 0.817 | SPEAKER_00→shakira 0.49, carlos_vives 0.77; SPEAKER_01→shakira 0.74, carlos_vives 0.21 | 24.8 % | 24.8 % |
| palette | correcta | 0.781 | SPEAKER_00→iu 0.85, g_dragon 0.36; SPEAKER_01→iu 0.28, g_dragon 0.58 | 12.7 % | 12.7 % |
| rain_on_me | **incorrecta** | 0.218 | SPEAKER_00→lady_gaga 0.40, ariana_grande 0.21; SPEAKER_01→lady_gaga 0.78, ariana_grande 0.81 | 55.2 % | 58.9 % |
| see_you_again | correcta | 1.220 | SPEAKER_00→wiz_khalifa 0.31, charlie_puth 0.91; SPEAKER_01→wiz_khalifa 0.90, charlie_puth 0.28 | 27.5 % | 27.5 % |
| under_pressure | correcta | 0.240 | SPEAKER_00→freddie_mercury 0.75, david_bowie 0.66; SPEAKER_01→freddie_mercury 0.63, david_bowie 0.79 | 42.1 % | 42.1 % |
| warrior_of_the_mind | correcta | 0.721 | SPEAKER_00→jorge_rivera_herrans 0.67, teagan_earley 0.17; SPEAKER_01→jorge_rivera_herrans 0.46, teagan_earley 0.68 | 28.1 % | 28.1 % |

Margen = similitud total de la asignación elegida − la de la permutada. La única asignación incorrecta tiene el margen más bajo (0.218); las correctas van de 0.222 a 1.220. Con 10 canciones no alcanza para fijar un umbral de abstención.

**Rain on Me.** El fallo viene de la diarización: pyannote forma un cluster de 135 s que mezcla a ambas cantantes (78 s de Ariana Grande y 94 s de Lady Gaga) y otro de 24 s; ninguna asignación de esos clusters es buena (DER con oráculo 55.2 %, IER 58.9 %). Además Lady Gaga y Ariana Grande son el par de perfiles más parecido del conjunto (coseno 0.72).

## Diagnóstico de perfiles

Voz dominante = segundos del hablante dominante sumando los temas; fracción = parte de la voz de cada tema que corresponde a ese hablante (media); consistencia = coseno medio entre temas del mismo cantante; vecino = perfil ajeno más parecido.

| Cantante | Voz dominante (s) | Fracción media | Consistencia | Vecino | Coseno vecino |
| --- | --- | --- | --- | --- | --- |
| ariana_grande | 520 | 0.83 | 0.81 | lady_gaga | 0.72 |
| lady_gaga | 418 | 0.58 | 0.60 | ariana_grande | 0.72 |
| pink | 464 | 0.74 | 0.68 | ariana_grande | 0.70 |
| teagan_earley | 311 | 0.71 | 0.70 | lady_gaga | 0.69 |
| iu | 364 | 0.82 | 0.73 | riria | 0.68 |
| riria | 475 | 0.85 | 0.81 | iu | 0.68 |
| freddie_mercury | 423 | 0.94 | 0.80 | nate_ruess | 0.67 |
| nate_ruess | 455 | 0.87 | 0.79 | freddie_mercury | 0.67 |
| cynthia_erivo | 388 | 0.99 | 0.85 | ariana_grande | 0.66 |
| carlos_vives | 418 | 0.81 | 0.75 | david_bowie | 0.60 |
| david_bowie | 260 | 0.68 | 0.66 | carlos_vives | 0.60 |
| bruno_mars | 554 | 0.95 | 0.86 | charlie_puth | 0.56 |
| charlie_puth | 518 | 0.96 | 0.87 | bruno_mars | 0.56 |
| jorge_rivera_herrans | 285 | 0.80 | 0.71 | david_bowie | 0.54 |
| shakira | 534 | 0.83 | 0.75 | cynthia_erivo | 0.53 |
| g_dragon | 444 | 0.77 | 0.69 | bruno_mars | 0.52 |
| eve | 442 | 0.84 | 0.77 | nate_ruess | 0.52 |
| wiz_khalifa | 300 | 0.86 | 0.87 | charlie_puth | 0.34 |

Temas de referencia con fracción dominante < 0.62 (posibles voces ajenas o coros; candidatos a reemplazo):

- ariana_grande: Moonlight.wav (fracción 0.58, 3 clusters)
- carlos_vives: Volví a Nacer (Versión Original).wav (fracción 0.60, 3 clusters)
- david_bowie: Starman (Johnnie Walker Lunchtime Show - recorded 22nd May 1972).wav (fracción 0.38, 4 clusters)
- g_dragon: G-DRAGON - GYRO-DROP (Official Audio).wav (fracción 0.53, 2 clusters)
- iu: Shoes (새 신발).wav (fracción 0.53, 2 clusters)
- jorge_rivera_herrans: Monster.wav (fracción 0.54, 3 clusters)
- lady_gaga: Abracadabra.wav (fracción 0.60, 3 clusters)
- lady_gaga: Bad Romance.wav (fracción 0.56, 2 clusters)
- lady_gaga: Judas.wav (fracción 0.59, 3 clusters)
- pink: Just Like a Pill.wav (fracción 0.55, 3 clusters)
- teagan_earley: Serpents.wav (fracción 0.50, 4 clusters)
- wiz_khalifa: Wiz Khalifa - I Put That Shit On [Video].wav (fracción 0.61, 4 clusters)
