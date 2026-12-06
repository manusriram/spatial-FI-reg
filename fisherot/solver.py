from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problem import Problem


@dataclass
class Result:
    m: np.ndarray
    r: np.ndarray
    converged: bool
    iterations: int
    decrement: float
    objective: float
    kinetic: float
    reg: float
    linear: float
    residual: float
    min_density: float
    runtime: float
    history: list = field(default_factory=list)
    message: str = ""

    def levels(self, prob: Problem):
        return prob.levels(self.r)

    def summary(self):
        return {k: getattr(self, k) for k in ("converged", "iterations", "decrement", "objective", "kinetic",
                                               "reg", "linear", "residual", "min_density", "runtime", "message")}


def _solve_kkt(K, rhs, refine: int = 2, rtol: float = 1e-10):
    # Symmetric diagonal equilibration: the diagonal scales like 1/rho, which spans many orders of
    # magnitude near small densities, and static pivoting has no other protection against that.
    dK = np.abs(K.diagonal())
    dK[dK == 0] = 1.0
    Ds = 1.0 / np.sqrt(dK)
    Ks = (sp.diags(Ds) @ K @ sp.diags(Ds)).tocsc()
    b = Ds * rhs
    nb = np.linalg.norm(b)
    best = None
    # Static diagonal pivoting keeps the symmetric minimum-degree ordering intact (at N = 24, T = 12:
    # 13x less fill and 100x faster than threshold pivoting); threshold pivoting with COLAMD is the
    # robust fallback.
    for spec, opts in (("MMD_AT_PLUS_A", dict(diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))),
                       ("COLAMD", {})):
        try:
            lu = spla.splu(Ks, permc_spec=spec, **opts)
        except RuntimeError:
            continue
        y = lu.solve(b)
        for _ in range(refine):
            res = b - Ks @ y
            if np.linalg.norm(res) <= rtol * nb:
                break
            y = y + lu.solve(res)
        rel = np.linalg.norm(b - Ks @ y) / max(nb, 1e-300)
        if np.all(np.isfinite(y)) and (best is None or rel < best[1]):
            best = (y, rel)
        if np.all(np.isfinite(y)) and rel <= 1e3 * rtol:
            return Ds * y
    if best is not None and best[1] < 1e-4:
        return Ds * best[0]
    raise RuntimeError("KKT solve failed")


def newton_direction(prob: Problem, m, r, linsolver=None):
    # Equality-constrained Newton step with the fluxes eliminated through the diagonal block hmm:
    # [[S, B^T], [B, -C]] (d_rho, lambda) = rhs.
    gm, gr, hmm, Hmr, S = prob.derivatives(m, r)
    Dinv = 1.0 / hmm
    DH = sp.diags(Dinv) @ Hmr
    B = (prob.Ar - prob.Am @ DH).tocsr()
    C = (prob.Am @ sp.diags(Dinv) @ prob.AmT).tocsr()
    K = sp.bmat([[S, B.T], [B, -C]], format="csc")
    K.eliminate_zeros()
    rhs2 = prob.Am @ (Dinv * gm)
    if linsolver is not None:
        # Inexact Krylov solves let iterates drift off A x = b; solving A d = -(A x - b) removes the
        # drift. The direct path keeps A d = 0, as in the published runs.
        rhs2 = rhs2 - prob.constraint_residual(m, r)
    rhs = np.concatenate([-gr + Hmr.T @ (Dinv * gm), rhs2])
    sol = _solve_kkt(K, rhs) if linsolver is None else linsolver.solve(prob, K, rhs)
    dr = sol[: prob.nr]
    lam = sol[prob.nr:]
    dm = -Dinv * (gm + Hmr @ dr + prob.AmT @ lam)
    dec = -(gm @ dm + gr @ dr)
    return dm, dr, dec


def make_linear_solver(linear_solver):
    if linear_solver is None or linear_solver == "direct":
        return None
    if linear_solver == "krylov":
        from .krylov import KrylovKKT
        return KrylovKKT()
    return linear_solver


def solve(prob: Problem, x0=None, tol: float = 1e-12, max_iter: int = 300, frac: float = 0.99,
          armijo: float = 1e-4, verbose: bool = False, linear_solver="direct") -> Result:
    t0 = time.perf_counter()
    lin = make_linear_solver(linear_solver)
    if x0 is None:
        m, r = prob.initial_point()
    else:
        m, r = (np.array(x0[0], dtype=float), np.array(x0[1], dtype=float))
    J = prob.objective(m, r)
    if not np.isfinite(J):
        raise ValueError("initial point infeasible (nonpositive density)")
    hist = []
    converged, msg, dec = False, "", np.nan
    it = 0
    for it in range(1, max_iter + 1):
        dm, dr, dec = newton_direction(prob, m, r, lin)
        # dec = -g^T d is the squared Newton decrement (= d^T H d when A d = 0, i.e. in direct mode).
        if dec / 2 <= tol * max(1.0, abs(J)):
            converged = True
            msg = "decrement"
            it -= 1
            break
        # Fraction to the boundary: every trial point keeps rho > 0, where J is finite and smooth,
        # so backtracking never evaluates log of a nonpositive density.
        neg = dr < 0
        amax = np.min(-r[neg] / dr[neg]) if np.any(neg) else np.inf
        alpha = min(1.0, frac * amax)
        Jn = np.inf
        while alpha > 1e-14:
            Jn = prob.objective(m + alpha * dm, r + alpha * dr)
            if Jn <= J - armijo * alpha * dec:
                break
            alpha *= 0.5
        if not np.isfinite(Jn) or alpha <= 1e-14:
            msg = "line search failed"
            break
        m = m + alpha * dm
        r = r + alpha * dr
        rec = {"it": it, "J": Jn, "dec": float(dec), "alpha": float(alpha)}
        if lin is not None:
            rec.update(lin.last)
        hist.append(rec)
        if verbose:
            print(f"  it {it:3d}  J={Jn:.12e}  dec={dec:.3e}  alpha={alpha:.3e}")
        if abs(J - Jn) <= 1e-16 * max(1.0, abs(J)) and alpha < 1e-6:
            msg = "stalled"
            J = Jn
            break
        J = Jn
    else:
        msg = "max_iter"
    p = prob.parts(m, r)
    if not converged and verbose:
        print("  not converged:", msg)
    return Result(m=m, r=r, converged=converged, iterations=it, decrement=float(dec),
                  objective=p["objective"], kinetic=p["kinetic"], reg=p["reg"], linear=p["linear"],
                  residual=prob.residual(m, r), min_density=float(np.min(r)),
                  runtime=time.perf_counter() - t0, history=hist, message=msg)


def continuation_betas(beta_target: float, beta_start: float = 1.0, factor: float = 0.5):
    if beta_target >= beta_start:
        return [beta_target]
    n = int(np.ceil(np.log(beta_target / beta_start) / np.log(factor)))
    seq = list(beta_start * factor ** np.arange(n))
    return seq + [beta_target]


def solve_path(make_problem, betas, x0=None, record=None, **kw):
    # Continuation in beta: each minimizer is feasible for every beta, so it warm-starts the next
    # stage, and beta^2 acts like the barrier parameter of an interior point method. One Krylov
    # solver is shared by all stages so its factorization can outlive a stage.
    out = []
    x = x0
    rec = None if record is None else set(np.round(record, 15))
    kw = dict(kw)
    kw["linear_solver"] = make_linear_solver(kw.get("linear_solver", "direct"))
    for b in betas:
        P = make_problem(b)
        res = solve(P, x0=x, **kw)
        x = (res.m, res.r)
        if rec is None or np.round(b, 15) in rec:
            out.append((b, P, res))
    return out
