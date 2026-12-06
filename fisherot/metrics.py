from __future__ import annotations

import numpy as np

from .grid import Grid


def l1(grid: Grid, a, b):
    return float(grid.vol * np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def total_variation(grid: Grid, rho):
    return float(grid.h ** (grid.d - 1) * np.sum(np.abs(rho[grid.ej] - rho[grid.ei])))


def fisher_information(grid: Grid, rho):
    G = grid.edge_mean(rho)
    u = grid.edge_logslope(rho)
    return float(grid.vol * np.sum(G * u * u))


def ramp_width(x, f):
    f = np.asarray(f)
    df = np.abs(np.diff(f)) / np.diff(x)
    return float((f.max() - f.min()) / df.max())


def rise_width(x, f, lo=0.1, hi=0.9):
    f = np.asarray(f, float)
    x = np.asarray(x, float)
    fmin, fmax = f.min(), f.max()
    if f[-1] < f[0]:
        f = f[::-1]
        x = x[::-1]
    levels = fmin + np.array([lo, hi]) * (fmax - fmin)
    xs = []
    for L in levels:
        k = int(np.argmax(f >= L))
        if k == 0:
            xs.append(x[0])
            continue
        t = (L - f[k - 1]) / (f[k] - f[k - 1])
        xs.append(x[k - 1] + t * (x[k] - x[k - 1]))
    return float(abs(xs[1] - xs[0]))
