from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .grid import Grid
from .regularizers import Fisher, Profile


# Unknowns: face fluxes m^{k+1/2}, k = 0..T-1, and interior densities rho^k, k = 1..T-1;
# rho^0, rho^T are data. Objective (no factor 1/2 in the action):
#   dt h^d sum_k sum_e (m_e^{k+1/2})^2 / G_e(rho^{k+1/2}) + beta^2 dt h^d sum_{k interior} sum_e
#   w_e^k G_e(rho^k) [phi(s_e(rho^k)) + linear_e^k],   G_e = arithmetic mean over the face's two cells.
class Problem:
    def __init__(self, grid: Grid, rho0, rho1, T: int, beta: float, profile: Profile = None,
                 weights=None, linear=None):
        self.grid = grid
        self.T = int(T)
        if self.T < 2:
            raise ValueError("T must be >= 2")
        self.dt = 1.0 / self.T
        self.rho0 = np.asarray(rho0, dtype=float).reshape(-1)
        self.rho1 = np.asarray(rho1, dtype=float).reshape(-1)
        if self.rho0.size != grid.ncell or self.rho1.size != grid.ncell:
            raise ValueError("data size mismatch")
        if np.any(self.rho0 <= 0) or np.any(self.rho1 <= 0):
            raise ValueError("data must be strictly positive")
        m0, m1 = grid.mass(self.rho0), grid.mass(self.rho1)
        if abs(m0 - m1) > 1e-12 * max(m0, m1):
            raise ValueError(f"unequal masses {m0} vs {m1}")
        self.beta = float(beta)
        self.profile = profile if profile is not None else Fisher()
        nl = self.T - 1
        self.weights = None if weights is None else np.asarray(weights, dtype=float).reshape(nl, grid.nedge)
        self.linear = None if linear is None else np.asarray(linear, dtype=float).reshape(nl, grid.nedge)
        self.cK = self.dt * grid.vol
        self.cF = self.beta ** 2 * self.dt * grid.vol
        self.nm = self.T * grid.nedge
        self.nr = nl * grid.ncell
        self._build_constraints()
        self._build_index()

    def _build_constraints(self):
        g, T, nc = self.grid, self.T, self.grid.ncell
        Am = -self.dt * sp.kron(sp.eye(T), g.Dt, format="csr")
        rows, cols, vals = [], [], []
        ar = np.arange(nc)
        for k in range(T):
            if k + 1 <= T - 1:
                rows.append(k * nc + ar); cols.append(k * nc + ar); vals.append(np.ones(nc))
            if k >= 1:
                rows.append(k * nc + ar); cols.append((k - 1) * nc + ar); vals.append(-np.ones(nc))
        Ar = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(T * nc, self.nr))
        # Summing all rows gives mass(rho^T) - mass(rho^0) = 0, which involves only data, so the
        # rows are dependent; dropping one leaves full row rank and a nonsingular KKT matrix.
        keep = np.arange(T * nc - 1)
        self.Am = Am[keep].tocsr()
        self.Ar = Ar[keep].tocsr()
        self.AmT = self.Am.T.tocsr()

    def _build_index(self):
        g, T, nc = self.grid, self.T, self.grid.ncell
        k = np.arange(T)[:, None]
        ei, ej = g.ei[None, :], g.ej[None, :]

        # Variable index of rho^level_cell, or -1 for the data levels 0 and T, which are masked
        # out of gradient and Hessian assembly.
        def var(level, cell):
            idx = (level - 1) * nc + cell
            ok = (level >= 1) & (level <= T - 1)
            return np.where(ok, idx, -1)

        # The kinetic face term of interval k depends on rho^k and rho^{k+1} at both cells of the face.
        self.kin_vars = np.stack([var(k, ei), var(k, ej), var(k + 1, ei), var(k + 1, ej)], axis=0)
        self.kin_vars = np.broadcast_to(self.kin_vars, (4, T, g.nedge)).copy()
        lev = np.arange(1, T)[:, None]
        self.fis_a = ((lev - 1) * nc + ei).astype(np.int64)
        self.fis_b = ((lev - 1) * nc + ej).astype(np.int64)
        self.fis_a = np.broadcast_to(self.fis_a, (T - 1, g.nedge)).copy()
        self.fis_b = np.broadcast_to(self.fis_b, (T - 1, g.nedge)).copy()

    def levels(self, r):
        return np.vstack([self.rho0[None], r.reshape(self.T - 1, -1), self.rho1[None]])

    def initial_point(self):
        t = np.arange(1, self.T)[:, None] / self.T
        r = (1 - t) * self.rho0[None] + t * self.rho1[None]
        return self.feasible_from_levels(r)

    def feasible_from_levels(self, R_interior):
        g = self.grid
        Ri = np.asarray(R_interior, dtype=float).reshape(self.T - 1, g.ncell)
        if np.any(Ri <= 0):
            raise ValueError("levels must be positive")
        Ri = Ri / g.mass(Ri)[:, None]
        R = np.vstack([self.rho0[None], Ri, self.rho1[None]])
        m = np.zeros((self.T, g.nedge))
        for k in range(self.T):
            ge = g.edge_mean(0.5 * (R[k] + R[k + 1]))
            # m = G D phi minimizes sum m^2/G under the continuity equation; phi is defined up to a
            # constant, fixed by phi[0] = 0 (the right side has zero sum, so row 0 is implied).
            L = g.laplacian(ge)[1:, 1:]
            rhs = (R[k + 1] - R[k]) / self.dt
            phi = np.zeros(g.ncell)
            phi[1:] = spla.spsolve(L, rhs[1:])
            m[k] = ge * (g.D @ phi)
        return m.ravel(), Ri.ravel()

    def _continuity(self, m, r):
        R = self.levels(r)
        M = m.reshape(self.T, -1)
        return (R[1:] - R[:-1] - self.dt * (M @ self.grid.D)).ravel()

    def constraint_residual(self, m, r):
        return self._continuity(m, r)[: self.T * self.grid.ncell - 1]

    def residual(self, m, r):
        return float(np.max(np.abs(self._continuity(m, r))))

    def _edge_terms(self, R):
        g = self.grid
        Ri = R[1:-1]
        a = Ri[:, g.ei]
        b = Ri[:, g.ej]
        G = 0.5 * (a + b)
        u = (np.log(a) - np.log(b)) / g.h
        s = np.abs(u)
        return a, b, G, u, s

    def parts(self, m, r):
        g = self.grid
        R = self.levels(r)
        if np.any(R[1:-1] <= 0):
            return None
        M = m.reshape(self.T, -1)
        # G_e(rho^{k+1/2}) with rho^{k+1/2} the average of the two levels of interval k.
        gk = 0.25 * (R[:-1, g.ei] + R[:-1, g.ej] + R[1:, g.ei] + R[1:, g.ej])
        kin = self.cK * np.sum(M * M / gk)
        _, _, G, _, s = self._edge_terms(R)
        ph = self.profile.phi(s)
        w = 1.0 if self.weights is None else self.weights
        reg = self.dt * g.vol * np.sum(w * G * ph)
        lin = 0.0 if self.linear is None else self.dt * g.vol * np.sum(self.linear * G)
        return {"kinetic": float(kin), "reg": float(reg), "linear": float(lin),
                "objective": float(kin + self.beta ** 2 * (reg + lin))}

    def objective(self, m, r):
        p = self.parts(m, r)
        return np.inf if p is None else p["objective"]

    def derivatives(self, m, r):
        g, T = self.grid, self.T
        R = self.levels(r)
        M = m.reshape(T, -1)
        gk = 0.25 * (R[:-1, g.ei] + R[:-1, g.ej] + R[1:, g.ei] + R[1:, g.ej])
        cK = self.cK
        gm = (2.0 * cK * M / gk).ravel()
        hmm = (2.0 * cK / gk).ravel()
        dKdg = -cK * M * M / gk ** 2
        dKdmdg = -2.0 * cK * M / gk ** 2
        gr = np.zeros(self.nr)
        rows, cols, vals = [], [], []
        mrow = np.arange(self.nm).reshape(T, -1)
        for q in range(4):
            v = self.kin_vars[q]
            ok = v >= 0
            np.add.at(gr, v[ok], 0.25 * dKdg[ok])
            rows.append(mrow[ok]); cols.append(v[ok]); vals.append(0.25 * dKdmdg[ok])
        Hmr = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(self.nm, self.nr))
        # Each kinetic face term m^2/G has a rank-one Hessian in (m, G), so its Schur complement onto
        # rho vanishes: S = Hrr - Hmr^T diag(1/hmm) Hmr is exactly the regularizer Hessian, which is
        # assembled directly to avoid cancellation.
        a, b, G, u, s = self._edge_terms(R)
        prof = self.profile
        # phi(|u|) has derivatives sign(u) phi'(|u|), phi''(|u|); smooth at u = 0 since phi'(0) = 0.
        sg = np.sign(u)
        p0 = prof.phi(s)
        p1 = sg * prof.dphi(s)
        p2 = prof.d2phi(s)
        C = self.cF * (1.0 if self.weights is None else self.weights) * np.ones_like(a)
        h = g.h
        fa = C * (0.5 * p0 + G * p1 / (h * a))
        fb = C * (0.5 * p0 - G * p1 / (h * b))
        faa = C * (p1 / (h * a) + G * (p2 / (h * h * a * a) - p1 / (h * a * a)))
        fbb = C * (-p1 / (h * b) + G * (p2 / (h * h * b * b) + p1 / (h * b * b)))
        fab = C * (0.5 * p1 / h * (1.0 / a - 1.0 / b) - G * p2 / (h * h * a * b))
        if self.linear is not None:
            cl = self.cF * self.linear
            fa = fa + 0.5 * cl
            fb = fb + 0.5 * cl
        np.add.at(gr, self.fis_a.ravel(), fa.ravel())
        np.add.at(gr, self.fis_b.ravel(), fb.ravel())
        ia, ib = self.fis_a.ravel(), self.fis_b.ravel()
        S = sp.csr_matrix((np.concatenate([faa.ravel(), fbb.ravel(), fab.ravel(), fab.ravel()]),
                           (np.concatenate([ia, ib, ia, ib]), np.concatenate([ia, ib, ib, ia]))),
                          shape=(self.nr, self.nr))
        return gm, gr, hmm, Hmr, S

    def full_hessian(self, m, r):
        # Inverts the Schur-complement identity above to recover the kinetic rho-rho block.
        _, _, hmm, Hmr, S = self.derivatives(m, r)
        Hrr = S + Hmr.T @ sp.diags(1.0 / hmm) @ Hmr
        return sp.bmat([[sp.diags(hmm), Hmr], [Hmr.T, Hrr]]).tocsr()
