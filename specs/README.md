# Especificaciones (SDD)

Formato ligero inspirado en GitHub Spec Kit: un archivo por etapa con **objetivo, entradas, salidas (contrato), criterio de aceptación y fuera de alcance**. Se escribe la spec antes del código y se actualiza si cambia una decisión.

| Spec | Etapa | Estado |
| --- | --- | --- |
| [01-entorno.md](01-entorno.md) | Entorno y estructura | Implementada |
| [02-datos.md](02-datos.md) | Datos, anotación y validación | Implementada (anotación en curso) |
| [03-evaluacion.md](03-evaluacion.md) | Arnés de evaluación | Implementada |
| [04-b0.md](04-b0.md) | B0: pyannote sobre la mezcla | Implementada |
| [05-b1.md](05-b1.md) | B1: separación de voz + pyannote | Implementada; separador `melrof` |
| [06-b2.md](06-b2.md) | B2: perfiles por cantante | Implementada |
| [07-consolidacion.md](07-consolidacion.md) | Consolidación: tabla y línea de tiempo reproducibles | Implementada |

Principios (constitución del Stack): evaluación primero, línea base antes que complejidad, etapas con contratos explícitos, reproducibilidad, sin fuga de datos, uso responsable del audio, incertidumbre explícita.
