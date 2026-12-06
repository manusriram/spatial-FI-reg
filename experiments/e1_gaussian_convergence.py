import sys

import numpy as np

from common import environment, outdir, run_record, save_json

from fisherot import Grid, Problem
from fisherot import gaussian
from fisherot.data import gaussian_2d
from fisherot.solver import solve_path

S0, BETA = 0.07, 0.005
A, B = np.array([0.3, 0.3]), np.array([0.7, 0.7])


def main(Ns):
    out = outdir("e1_gaussian")
    J_star = gaussian.value(float(np.sum((B - A) ** 2)), S0, BETA, 2)
    R_star = gaussian.regularizer(S0, BETA, 2)
    u_mid = gaussian.variance_path(0.5, S0, BETA)
    for N in Ns:
        g = Grid(N, 2)
        # The 1e-10 pedestal keeps log rho finite on [0, 1]^2 and is negligible against the closed form on R^2.
        r0 = gaussian_2d(g, A, S0, pedestal=1e-10)
        r1 = gaussian_2d(g, B, S0, pedestal=1e-10)
        T = N // 2
        path = solve_path(lambda b: Problem(g, r0, r1, T, beta=b), [0.05, 0.015, BETA])
        b, P, res = path[-1]
        R = res.levels(P)
        mid = R[T // 2]
        X = g.centres
        mean = g.vol * (mid[:, None] * X).sum(0)
        # Trace of the covariance divided by d = 2: the per-coordinate variance u(1/2).
        var = g.vol * (mid * ((X - mean) ** 2).sum(1)).sum() / 2
        rec = run_record(res, P, J_star=J_star, R_star=R_star, u_mid_star=u_mid, var_mid=var,
                         rel_err_J=abs(res.objective - J_star) / J_star,
                         rel_err_var=abs(var - u_mid) / u_mid,
                         iterations_path=[p[2].iterations for p in path],
                         runtime_path=sum(p[2].runtime for p in path),
                         history=res.history, env=environment())
        save_json(rec, out / f"N{N}.json")
        print(f"N={N} J={res.objective:.8f} J*={J_star:.8f} relerr={rec['rel_err_J']:.3e} "
              f"var={var:.6e} u*={u_mid:.6e} its={rec['iterations_path']} t={rec['runtime_path']:.1f}s", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [16, 24, 32, 40, 48])
