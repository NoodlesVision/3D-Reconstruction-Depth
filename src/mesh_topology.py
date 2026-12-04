"""Mesh edge incidence and winding checks."""

import numpy as np


def edge_counts(faces):
    oriented = faces[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2)
    edges, inverse, count = np.unique(np.sort(oriented, axis=1), axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, np.where(oriented[:, 0] < oriented[:, 1], 1., -1.))
    return oriented, edges, inverse, count, winding
