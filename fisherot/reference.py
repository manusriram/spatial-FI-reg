from __future__ import annotations

import numpy as np

from .grid import Grid


def _cdf_edges(grid: Grid, rho):
    return np.concatenate([[0.0], np.cumsum(rho) * grid.h])


def quantile(grid: Grid, rho, q):
    F = _cdf_edges(grid, rho)
    xb = np.arange(grid.N + 1) * grid.h
    return np.interp(q, F, xb)


def w2_squared_1d(grid: Grid, rho0, rho1, nq: int = 2_000_001):
    q = (np.arange(nq) + 0.5) / nq
    X0, X1 = quantile(grid, rho0, q), quantile(grid, rho1, q)
    return float(np.mean((X1 - X0) ** 2))


def geodesic_1d(grid: Grid, rho0, rho1, times, nq: int = 2_000_001):
    q = (np.arange(nq + 1)) / nq
    X0, X1 = quantile(grid, rho0, q), quantile(grid, rho1, q)
    xb = np.arange(grid.N + 1) * grid.h
    out = []
    for t in np.atleast_1d(times):
        Xt = (1 - t) * X0 + t * X1
        Ft = np.interp(xb, Xt, q)
        out.append(np.diff(Ft) / grid.h)
    return np.array(out)


# beta = 0 references. In 1D the W2 geodesic of piecewise-constant densities is exact through
# quantile functions; in 2D the exact discrete plan is displaced along straight lines.


def ot_plan(grid: Grid, rho0, rho1):
    import ot
    a = np.asarray(rho0, float) * grid.vol
    b = np.asarray(rho1, float) * grid.vol
    a, b = a / a.sum(), b / b.sum()
    X = grid.centres
    M = ot.dist(X, X, metric="sqeuclidean")
    P = ot.emd(a, b, M, numItermax=10_000_000)
    I, J = np.nonzero(P > 0)
    return I, J, P[I, J], float(np.sum(P * M))


def displacement_interpolation(grid: Grid, plan, times):
    I, J, w, _ = plan
    X = grid.centres
    N, d, h = grid.N, grid.d, grid.h
    frames = []
    for t in np.atleast_1d(times):
        P = (1 - t) * X[I] + t * X[J]
        u = P / h - 0.5
        base = np.floor(u).astype(int)
        frac = u - base
        rho = np.zeros(grid.shape)
        # Cloud-in-cell deposit: bit a of `corner` selects the lower or upper neighbouring cell
        # along axis a, weighted by 1 - frac or frac, so the 2^d weights of a particle sum to one.
        for corner in range(2 ** d):
            bits = [(corner >> a) & 1 for a in range(d)]
            idx = []
            wt = np.array(w, dtype=float)
            for a in range(d):
                ia = base[:, a] + bits[a]
                wt = wt * (frac[:, a] if bits[a] else 1 - frac[:, a])
                idx.append(np.clip(ia, 0, N - 1))  # boundary particles keep their mass in the edge cell
            np.add.at(rho, tuple(idx), wt)
        frames.append(rho.ravel() / grid.vol)
    return np.array(frames)
