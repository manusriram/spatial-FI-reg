from __future__ import annotations

import numpy as np

from .grid import Grid
from .problem import Problem
from .regularizers import Fisher, Profile
from .solver import solve


def logslopes(grid: Grid, levels_interior):
    return np.abs(grid.edge_logslope(np.asarray(levels_interior)))


def pm_weights(grid: Grid, ref_levels_interior, eps: float, kappa: float):
    s = logslopes(grid, ref_levels_interior)
    return eps + (1 - eps) * np.exp(-(s / kappa) ** 2)


# For phi(s) = psi(s^2) with psi concave, alternating w = psi'(s^2) with a fixed-weight solve
# decreases J_phi. The linear term psi_circ(w) G is what makes the fixed points stationary for
# J_phi; correction=False reproduces lagged weights without it.
def half_quadratic(grid: Grid, rho0, rho1, T: int, beta: float, profile: Profile, x0,
                   n_outer: int = 50, correction: bool = True, tol_w: float = 1e-10, **solve_kw):
    m, r = x0
    phi_prob = Problem(grid, rho0, rho1, T, beta, profile=profile)
    hist = []
    w = None
    for it in range(n_outer):
        R = phi_prob.levels(r)
        w_new = profile.weight(logslopes(grid, R[1:-1]))
        dw = np.inf if w is None else float(np.max(np.abs(w_new - w)))
        w = w_new
        lin = profile.psi_circ(w) if correction else None
        sub = Problem(grid, rho0, rho1, T, beta, profile=Fisher(), weights=w, linear=lin)
        res = solve(sub, x0=(m, r), **solve_kw)
        m, r = res.m, res.r
        rec = {"outer": it + 1, "J_phi": phi_prob.objective(m, r), "dw": dw,
               "sub_iterations": res.iterations, "sub_converged": res.converged}
        if correction:
            rec["J_HQ"] = res.objective
        hist.append(rec)
        if dw < tol_w:
            break
    return (m, r), w, hist
