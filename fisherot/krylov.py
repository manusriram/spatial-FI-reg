from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# Krylov solver for the reduced Newton system: right-preconditioned FGMRES whose preconditioner is
# a sparse LU of an earlier Newton matrix. The factorization is reused across Newton steps and
# continuation stages and recomputed only when GMRES becomes slower than refactoring.


def nested_dissection(prob, leaf: int = 256) -> np.ndarray:
    # The unknowns sit on a space-time lattice: d_rho^k on slice 2k-1, lambda^k on slice 2k, and
    # every coupling reaches at most one cell and one slice away. Planes are therefore separators,
    # and recursive bisection along the longest axis gives about half the fill of minimum degree.
    g, T = prob.grid, prob.T
    nc = g.ncell
    cell_coords = np.unravel_index(np.arange(nc), g.shape)
    n_r = (T - 1) * nc
    n_l = T * nc - 1
    n = n_r + n_l
    coords = np.empty((g.d + 1, n), dtype=np.int64)
    for k in range(1, T):
        sl = slice((k - 1) * nc, k * nc)
        for a in range(g.d):
            coords[a, sl] = cell_coords[a]
        coords[g.d, sl] = 2 * k - 1
    for k in range(T):
        lo = n_r + k * nc
        hi = min(n_r + (k + 1) * nc, n)  # the last constraint row is dropped in Problem
        cnt = hi - lo
        for a in range(g.d):
            coords[a, lo:hi] = cell_coords[a][:cnt]
        coords[g.d, lo:hi] = 2 * k
    order = []

    def rec(idx):
        if idx.size <= leaf:
            order.append(idx)
            return
        c = coords[:, idx]
        lo, hi = c.min(axis=1), c.max(axis=1)
        a = int(np.argmax(hi - lo))
        if hi[a] - lo[a] < 2:
            order.append(idx)
            return
        mid = (lo[a] + hi[a]) // 2
        ca = c[a]
        rec(idx[ca < mid])
        rec(idx[ca > mid])
        order.append(idx[ca == mid])

    rec(np.arange(n))
    perm = np.concatenate(order)
    assert perm.size == n
    return perm


def fgmres(A, M, b, rtol=1e-10, maxiter=60):
    # Right preconditioning, so the least-squares residual is the true (unpreconditioned) residual.
    n = b.size
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return np.zeros(n), 0, 0.0
    V = np.empty((maxiter + 1, n))
    Z = np.empty((maxiter, n))
    H = np.zeros((maxiter + 1, maxiter))
    cs = np.zeros(maxiter)
    sn = np.zeros(maxiter)
    gvec = np.zeros(maxiter + 1)
    V[0] = b / bnorm
    gvec[0] = bnorm
    k = 0
    for j in range(maxiter):
        Z[j] = M(V[j])
        w = A(Z[j])
        for _ in range(2):  # Gram-Schmidt twice keeps V orthonormal to rounding
            h = V[: j + 1] @ w
            w -= h @ V[: j + 1]
            H[: j + 1, j] += h
        H[j + 1, j] = np.linalg.norm(w)
        if H[j + 1, j] > 0:
            V[j + 1] = w / H[j + 1, j]
        for i in range(j):
            t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
            H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            H[i, j] = t
        rho = np.hypot(H[j, j], H[j + 1, j])
        cs[j], sn[j] = (1.0, 0.0) if rho == 0 else (H[j, j] / rho, H[j + 1, j] / rho)
        H[j, j] = rho
        H[j + 1, j] = 0.0
        gvec[j + 1] = -sn[j] * gvec[j]
        gvec[j] = cs[j] * gvec[j]
        k = j + 1
        if abs(gvec[j + 1]) <= rtol * bnorm or H[j, j] == 0:
            break
    y = np.linalg.solve(np.triu(H[:k, :k]), gvec[:k]) if k > 0 else np.zeros(0)
    x = Z[:k].T @ y
    rel = np.linalg.norm(b - A(x)) / bnorm
    return x, k, rel


class KrylovKKT:
    def __init__(self, rtol: float = 1e-10, refactor_its: int = 20, maxiter: int = 60, leaf: int = 256):
        self.rtol, self.refactor_its, self.maxiter, self.leaf = rtol, refactor_its, maxiter, leaf
        self.lu = None
        self.perm = None
        self.iperm = None
        self.Ds = None
        self.key = None
        self.stats = {"factorizations": 0, "factor_time": 0.0, "krylov_time": 0.0, "solves": 0,
                      "gmres_iterations": 0, "fallbacks": 0}
        self.last = {}
        self._t_factor = None
        self._t_iter = None

    def _prepare(self, prob):
        key = (prob.grid.N, prob.grid.d, prob.T)
        if key != self.key:
            self.perm = nested_dissection(prob, self.leaf)
            self.iperm = np.empty_like(self.perm)
            self.iperm[self.perm] = np.arange(self.perm.size)
            self.key = key
            self.lu = None

    def _budget(self):
        # Iterations allowed with an old factorization: about half of what one refactorization costs.
        if self._t_factor is None or self._t_iter is None or self._t_iter <= 0:
            return self.refactor_its
        return int(np.clip(0.5 * self._t_factor / self._t_iter, self.refactor_its, self.maxiter))

    def _factor(self, K):
        t0 = time.perf_counter()
        self.lu = None
        dK = np.abs(K.diagonal())
        dK[dK == 0] = 1.0
        self.Ds = 1.0 / np.sqrt(dK)
        Ks = (sp.diags(self.Ds) @ K @ sp.diags(self.Ds)).tocsc()
        Kp = Ks[self.perm][:, self.perm].tocsc()
        # Static pivoting preserves the nested-dissection order; small pivots it creates are
        # corrected by GMRES rather than by threshold pivoting.
        self.lu = spla.splu(Kp, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                            options=dict(SymmetricMode=True))
        self.stats["factorizations"] += 1
        self._t_factor = time.perf_counter() - t0
        self.stats["factor_time"] += self._t_factor

    def _gmres(self, K, rhs, maxiter):
        # The reference scaling is reused for the current matrix, so the preconditioner is exactly
        # the inverse of the scaled reference matrix.
        Ds = self.Ds
        Ks = (sp.diags(Ds) @ K @ sp.diags(Ds)).tocsr()
        b = Ds * rhs
        perm, iperm, lu = self.perm, self.iperm, self.lu

        def M(v):
            return lu.solve(v[perm])[iperm]

        t0 = time.perf_counter()
        y, its, rel = fgmres(lambda v: Ks @ v, M, b, rtol=self.rtol, maxiter=maxiter)
        dt = time.perf_counter() - t0
        self.stats["krylov_time"] += dt
        self.stats["gmres_iterations"] += its
        if its > 0:
            self._t_iter = dt / its
        return Ds * y, its, rel

    def solve(self, prob, K, rhs):
        from .solver import _solve_kkt
        self._prepare(prob)
        self.stats["solves"] += 1
        refactored = False
        if self.lu is None:
            self._factor(K)
            refactored = True
        first = self.maxiter if refactored else self._budget()
        x, its, rel = self._gmres(K, rhs, first)
        if not (np.isfinite(rel) and rel <= 10 * self.rtol) and not refactored:
            self._factor(K)
            refactored = True
            x, its2, rel = self._gmres(K, rhs, self.maxiter)
            its += its2
        if not (np.isfinite(rel) and rel <= 10 * self.rtol):
            self.stats["fallbacks"] += 1
            self.last = {"lin_its": its, "refactored": refactored, "fallback": True}
            return _solve_kkt(K, rhs)
        self.last = {"lin_its": its, "refactored": refactored, "fallback": False}
        return x
