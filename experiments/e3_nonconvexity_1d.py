import sys

import numpy as np

from common import environment, outdir, save_json

from fisherot import Charbonnier, Grid, PeronaMalik, Problem, solve
from fisherot.data import box_1d
from fisherot.halfquad import half_quadratic
from fisherot.metrics import l1, ramp_width
from fisherot.reference import geodesic_1d
from fisherot.solver import continuation_betas, solve_path

N, T, BETA, KAPPA, PED = 256, 128, 2e-3, 10.0, 0.05


def main(names):
    out = outdir("e3_nonconvexity_1d")
    g = Grid(N, 1)
    x = g.centres[:, 0]
    r0, r1 = box_1d(g, 0.1, 0.5, PED), box_1d(g, 0.5, 0.9, PED)
    fis = solve_path(lambda b: Problem(g, r0, r1, T, beta=b), continuation_betas(BETA, 0.3, 0.5))[-1][2]
    # The sharp start must be a positive feasible point: empty cells of the geodesic are raised to
    # half the pedestal, which keeps its edges sharp.
    ref = geodesic_1d(g, r0, r1, np.arange(1, T) / T)
    ref = np.maximum(ref, 0.5 * r0.min())
    P0 = Problem(g, r0, r1, T, beta=BETA)
    starts = {"smooth": (fis.m, fis.r), "sharp": P0.feasible_from_levels(ref)}
    sel = (x > 0.2) & (x < 0.5)
    for name in names:
        prof = Charbonnier(KAPPA) if name == "charb" else PeronaMalik(KAPPA, float(name[2:]))
        Pphi = Problem(g, r0, r1, T, beta=BETA, profile=prof)
        rec = {"profile": prof.describe(), "convex": bool(getattr(prof, "convex", True)), "beta": BETA,
               "N": N, "T": T, "runs": {}}
        sols = {}
        for sname, x0 in starts.items():
            (m, r), _, hist = half_quadratic(g, r0, r1, T, BETA, prof, x0, n_outer=300, tol_w=1e-9)
            R = Pphi.levels(r)
            sols[sname] = (m, r)
            rec["runs"][sname] = {"J_phi": Pphi.objective(m, r), "outer": len(hist), "hist": hist,
                                  "width": ramp_width(x[sel], R[T // 2][sel]),
                                  "J_phi_start": Pphi.objective(*x0)}
            np.save(out / f"{name}_{sname}_mid.npy", R[T // 2])
            print(name, sname, "J_phi=%.10f" % rec["runs"][sname]["J_phi"], "outer", len(hist),
                  "width %.4f" % rec["runs"][sname]["width"], flush=True)
        (ma, ra), (mb, rb) = sols["smooth"], sols["sharp"]
        Ra, Rb = Pphi.levels(ra), Pphi.levels(rb)
        rec["mid_L1_between_limits"] = l1(g, Ra[T // 2], Rb[T // 2])
        lam = np.linspace(0, 1, 21)
        rec["segment_lambda"] = lam
        # The constraints are linear, so the segment is feasible; J above its chord certifies nonconvexity.
        rec["segment_J"] = [Pphi.objective((1 - t) * ma + t * mb, (1 - t) * ra + t * rb) for t in lam]
        (mu, ru), _, hu = half_quadratic(g, r0, r1, T, BETA, prof, starts["smooth"], n_outer=300,
                                         correction=False, tol_w=1e-9)
        Ru = Pphi.levels(ru)
        rec["uncorrected"] = {"J_phi": Pphi.objective(mu, ru), "outer": len(hu),
                              "mid_L1_to_smooth_limit": l1(g, Ru[T // 2], Ra[T // 2]),
                              "width": ramp_width(x[sel], Ru[T // 2][sel])}
        np.save(out / f"{name}_uncorrected_mid.npy", Ru[T // 2])
        if rec["convex"]:
            d = solve(Pphi, x0=starts["smooth"])
            rec["newton"] = {"J_phi": d.objective, "converged": d.converged, "iterations": d.iterations,
                             "mid_L1_to_smooth_limit": l1(g, Pphi.levels(d.r)[T // 2], Ra[T // 2])}
        rec["env"] = environment()
        save_json(rec, out / f"{name}.json")
        print(name, "L1 between limits %.3e" % rec["mid_L1_between_limits"], "uncorrected J %.10f" %
              rec["uncorrected"]["J_phi"], flush=True)
    np.save(out / "fisher_mid.npy", P0.levels(fis.r)[T // 2])
    np.save(out / "ref_mid.npy", geodesic_1d(g, r0, r1, [0.5])[0])
    np.save(out / "x.npy", x)


if __name__ == "__main__":
    main(sys.argv[1:] or ["charb", "pm0.02", "pm0.1", "pm0.2", "pm0.35"])
