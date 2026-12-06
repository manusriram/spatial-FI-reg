from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Grid:
    # Densities live on the N^d cells (centres (i + 1/2) h) as densities per unit volume;
    # fluxes live on the interior faces only, which encodes the no-flux boundary.
    def __init__(self, N: int, d: int):
        if d not in (1, 2, 3):
            raise ValueError("d must be 1, 2 or 3")
        self.N, self.d = int(N), int(d)
        self.h = 1.0 / N
        self.vol = self.h ** d
        self.shape = (N,) * d
        self.ncell = N ** d
        idx = np.arange(self.ncell).reshape(self.shape)
        ei, ej, ax = [], [], []
        for a in range(d):
            sl_lo = [slice(None)] * d
            sl_hi = [slice(None)] * d
            sl_lo[a] = slice(0, N - 1)
            sl_hi[a] = slice(1, N)
            ei.append(idx[tuple(sl_lo)].ravel())
            ej.append(idx[tuple(sl_hi)].ravel())
            ax.append(np.full(ei[-1].size, a))
        self.ei = np.concatenate(ei)
        self.ej = np.concatenate(ej)
        self.axis = np.concatenate(ax)
        self.nedge = self.ei.size
        # (D rho)_e = (rho_j - rho_i)/h with j the upper neighbour of i, so the divergence of a
        # face flux is -D^T m.
        rows = np.repeat(np.arange(self.nedge), 2)
        cols = np.stack([self.ej, self.ei], axis=1).ravel()
        vals = np.tile([1.0 / self.h, -1.0 / self.h], self.nedge)
        self.D = sp.csr_matrix((vals, (rows, cols)), shape=(self.nedge, self.ncell))
        self.Dt = self.D.T.tocsr()
        c = (np.arange(N) + 0.5) * self.h
        self.centres = np.stack(np.meshgrid(*([c] * d), indexing="ij"), axis=-1).reshape(-1, d)

    def mass(self, rho):
        return self.vol * np.sum(rho, axis=-1)

    def normalize(self, rho):
        rho = np.asarray(rho, dtype=float).reshape(-1)
        return rho / self.mass(rho)

    def laplacian(self, g=None):
        # D^T diag(g) D with g >= 0 is PSD; D annihilates constants, which span the kernel on a
        # connected grid when g > 0.
        if g is None:
            return (self.Dt @ self.D).tocsc()
        return (self.Dt @ sp.diags(g) @ self.D).tocsc()

    def edge_mean(self, rho):
        return 0.5 * (rho[..., self.ei] + rho[..., self.ej])

    def edge_logslope(self, rho):
        # Opposite orientation to D; callers use only its absolute value or square.
        lr = np.log(rho)
        return (lr[..., self.ei] - lr[..., self.ej]) / self.h
