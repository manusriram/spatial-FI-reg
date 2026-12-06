import sys

import numpy as np

from common import environment, outdir, run_record, save_json

from fisherot import Charbonnier, Grid, Problem, solve
from fisherot.data import add_noise, box_1d
from fisherot.halfquad import pm_weights
from fisherot.metrics import l1, ramp_width, total_variation
from fisherot.reference import geodesic_1d
from fisherot.solver import continuation_betas, solve_path

N, T, PED, SIGMA = 256, 128, 0.05, 0.05
BETAS = [1e-2, 3e-3, 1e-3, 3e-4]
EPS, KAPPA_W, KAPPA = 0.1, 10.0, 10.0
KS = [T // 4, T // 2, 3 * T // 4]


def metrics(g, R, ref):
    x = g.centres[:, 0]
    m = {f"l1_t{k}": l1(g, R[k], ref[k]) for k in KS}
    m["l1_mean"] = float(np.mean([m[f"l1_t{k}"] for k in KS]))
    m["tv_ratio_mid"] = total_variation(g, R[T // 2]) / total_variation(g, ref[T // 2])
    sel = (x > 0.2) & (x < 0.5)
    m["edge_width_mid"] = ramp_width(x[sel], R[T // 2][sel])
    return m


def run(noise):
    out = outdir("e5_noise_1d")
    g = Grid(N, 1)
    c0, c1 = box_1d(g, 0.1, 0.5, PED), box_1d(g, 0.5, 0.9, PED)
    if noise == "clean":
        r0, r1 = c0, c1
    else:
        s = int(noise)
        r0, r1 = add_noise(g, c0, SIGMA, seed=1000 + 2 * s), add_noise(g, c1, SIGMA, seed=1001 + 2 * s)
    times = np.arange(T + 1) / T
    ref = geodesic_1d(g, c0, c1, times)
    recs, frames = [], {}
    R_ot = geodesic_1d(g, r0, r1, times)
    rec = {"method": "ot", "beta": 0.0}
    rec.update(metrics(g, R_ot, ref))
    recs.append(rec)
    frames["ot"] = R_ot
    w_or = pm_weights(g, np.maximum(ref[1:-1], 1e-300), EPS, KAPPA_W)  # floor as in e2: only log must stay finite
    facs = {"fisher": lambda b: Problem(g, r0, r1, T, beta=b),
            "charb10": lambda b: Problem(g, r0, r1, T, beta=b, profile=Charbonnier(KAPPA)),
            "fiw_oracle": lambda b: Problem(g, r0, r1, T, beta=b, weights=w_or)}
    seq = sorted(set(continuation_betas(min(BETAS), 0.3, 0.4)) | set(BETAS), reverse=True)
    fis = {}
    for name, fac in facs.items():
        for b, P, res in solve_path(fac, seq, record=BETAS):
            R = res.levels(P)
            rec = run_record(res, P, method=name)
            rec.pop("profile", None)
            rec.update(metrics(g, R, ref))
            recs.append(rec)
            frames[f"{name}_b{b:g}"] = R
            if name == "fisher":
                fis[b] = (res.m, res.r, R)
    for b in BETAS:
        m, r, R = fis[b]
        P = Problem(g, r0, r1, T, beta=b, weights=pm_weights(g, R[1:-1], EPS, KAPPA_W))
        res = solve(P, x0=(m, r))
        R2 = res.levels(P)
        rec = run_record(res, P, method="fiw_2pass")
        rec.pop("profile", None)
        rec.update(metrics(g, R2, ref))
        recs.append(rec)
        frames[f"fiw_2pass_b{b:g}"] = R2
    save_json({"noise": noise, "sigma": SIGMA, "N": N, "T": T, "pedestal": PED, "records": recs,
               "env": environment()}, out / f"{noise}.json")
    np.savez_compressed(out / f"{noise}.npz", ref=ref[KS], **{k: v[KS] for k, v in frames.items()})
    print(noise, " ".join(f"{r['method']}:{r['beta']:g}:{r['l1_mean']:.4f}" for r in recs), flush=True)


if __name__ == "__main__":
    for nz in (sys.argv[1:] or ["clean"] + [str(s) for s in range(10)]):
        run(nz)
