from __future__ import annotations

from pathlib import Path

import numpy as np

from .grid import Grid

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def box_1d(grid: Grid, lo: float, hi: float, pedestal: float):
    x = grid.centres[:, 0]
    return grid.normalize(pedestal + ((x > lo) & (x < hi)).astype(float))


def rect_2d(grid: Grid, lo, hi):
    X = grid.centres
    return np.all((X > np.asarray(lo)) & (X < np.asarray(hi)), axis=1).astype(float)


def square_translation(grid: Grid, side=0.25, c0=(0.3, 0.3), c1=(0.7, 0.7), pedestal=0.05):
    c0, c1 = np.asarray(c0), np.asarray(c1)
    a = rect_2d(grid, c0 - side / 2, c0 + side / 2)
    b = rect_2d(grid, c1 - side / 2, c1 + side / 2)
    return grid.normalize(pedestal + a), grid.normalize(pedestal + b)


def square_split(grid: Grid, side=0.25, pedestal=0.05):
    s = side / 2
    a = rect_2d(grid, (0.25 - s, 0.5 - s), (0.25 + s, 0.5 + s))
    b = 0.5 * (rect_2d(grid, (0.75 - s, 0.22 - s), (0.75 + s, 0.22 + s))
               + rect_2d(grid, (0.75 - s, 0.78 - s), (0.75 + s, 0.78 + s)))
    return grid.normalize(pedestal + a), grid.normalize(pedestal + b)


def gaussian_2d(grid: Grid, centre, sigma, pedestal=0.0):
    X = grid.centres
    g = np.exp(-np.sum((X - np.asarray(centre)) ** 2, axis=1) / (2 * sigma ** 2))
    return grid.normalize(g + pedestal)


def mnist_pair(grid: Grid, pedestal=0.05):
    N = grid.N
    out = []
    for f in ("mnist_digit4_idx54729_res28.npy", "mnist_digit7_idx10873_res28.npy"):
        img = np.load(DATA_DIR / f).astype(float)
        canvas = np.zeros((N, N))
        o = (N - 28) // 2
        canvas[o:o + 28, o:o + 28] = img
        # rho[ix, iy] with iy increasing upward, so imshow(rho.reshape(N, N).T, origin="lower")
        # shows the digit upright.
        rho = np.flipud(canvas).T
        out.append(grid.normalize(pedestal + rho.ravel()))
    return out[0], out[1]


def add_noise(grid: Grid, rho, rel_sigma: float, seed: int, floor_frac: float = 0.25):
    rng = np.random.default_rng(seed)
    noisy = rho + rel_sigma * rho.max() * rng.standard_normal(rho.size)
    # Clipping below at a fraction of the clean minimum keeps every density strictly positive,
    # which log rho and the barrier property of the regularizer require.
    noisy = np.maximum(noisy, floor_frac * rho.min())
    return grid.normalize(noisy)
