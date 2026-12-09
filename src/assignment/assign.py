"""Asignación cluster anónimo -> cantante con los perfiles (B2), sin oráculo.

Solo se consideran los intérpretes de la canción según metadata. Asignación uno a uno que maximiza
la similitud coseno total (Hungarian). Si hubiera más clusters que cantantes (num_speakers libre),
los clusters sobrantes van al cantante más parecido, para que toda etiqueta sea un singer_id.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.assignment.profiles import normalize


def similarity_matrix(clusters: dict[str, np.ndarray], singers: list[str],
                      profiles: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """(etiquetas de cluster, matriz coseno clusters x cantantes). Un centroide nulo da similitud 0."""
    missing = [s for s in singers if s not in profiles]
    if missing:
        raise KeyError(f"Sin perfil para {missing}: revisa data/references y build_profiles.py")
    labels = sorted(clusters)
    C = np.stack([normalize(np.asarray(clusters[label], dtype=np.float64)) for label in labels])
    P = np.stack([normalize(np.asarray(profiles[s], dtype=np.float64)) for s in singers])
    return labels, C @ P.T


def assign_clusters(clusters: dict[str, np.ndarray], singers: list[str],
                    profiles: dict[str, np.ndarray]) -> dict:
    """Devuelve mapping {cluster: singer}, la matriz de similitud y el margen de confianza.

    margen = similitud total de la asignación elegida - la de la mejor asignación alternativa
    (con dos cantantes, la permutada). Cerca de 0 = la asignación es dudosa.
    """
    labels, sim = similarity_matrix(clusters, singers, profiles)
    rows, cols = linear_sum_assignment(-sim)
    mapping = {labels[r]: singers[c] for r, c in zip(rows, cols)}
    for i, label in enumerate(labels):  # clusters sobrantes
        if label not in mapping:
            mapping[label] = singers[int(np.argmax(sim[i]))]

    best = float(sim[rows, cols].sum())
    margin = float("nan")
    if len(rows) >= 2:
        swapped = cols[[1, 0, *range(2, len(cols))]]
        margin = best - float(sim[rows, swapped].sum())
    return {"mapping": mapping, "labels": labels, "singers": list(singers),
            "similarity": np.round(sim, 4).tolist(), "margin": round(margin, 4)}
