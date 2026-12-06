import sys

import numpy as np

from common import environment, outdir, run_record, save_json

from fisherot import Charbonnier, Grid, Problem
from fisherot.data import box_1d
from fisherot.halfquad import pm_weights
from fisherot.metrics import ramp_width, rise_width
from fisherot.reference import geodesic_1d, w2_squared_1d
from fisherot.solver import continuation_betas, solve_path

PED = 0.05
BETAS = [1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4]
KAPPA_W = 10.0


def setup(N):
    g = Grid(N, 1)
    r0 = box_1d(g, 0.1, 0.5, PED)
    r1 = box_1d(g, 0.5, 0.9, PED)
    return g, r0, r1


def edge_width(g, rho):
    x = g.centres[:, 0]
    sel = (x > 0.2) & (x < 0.5)  # contains only the left edge of the box at t = 1/2
    return ramp_width(x[sel], rho[sel]), rise_width(x[sel], rho[sel])


def make_factory(method, g, r0, r1, T):
    if method == "fisher":
        return lambda b: Problem(g, r0, r1, T, beta=b), {}
    if method.startswith("charb"):
        k = float(method[5:])
        return lambda b: Problem(g, r0, r1, T, beta=b, profile=Charbonnier(k)), {"kappa": k}
    if method.startswith("fiw"):
        eps = float(method[3:])
        # The exact geodesic can leave cells empty; the floor only has to keep log finite, since
        # the resulting huge log-slopes give the floor weight eps either way.
        ref = geodesic_1d(g, r0, r1, np.arange(1, T) / T)
        ref = np.maximum(ref, 1e-300)
        w = pm_weights(g, ref, eps, KAPPA_W)
        return (lambda b: Problem(g, r0, r1, T, beta=b, weights=w)), {"eps": eps, "kappa_w": KAPPA_W,
                                                                        "mean_weight": float(w.mean()),
                                                                        "min_weight": float(w.min())}
    raise ValueError(method)


def sweep(method, N=512, T=256, betas=BETAS, tag="sweep"):
    out = outdir("e2_scaling_1d")
    g, r0, r1 = setup(N)
    W2 = w2_squared_1d(g, r0, r1)
    fac, info = make_factory(method, g, r0, r1, T)
    seq = sorted(set(continuation_betas(min(betas), 0.3, 0.5)) | set(betas), reverse=True)
    path = solve_path(fac, seq, record=betas)
    recs, mids = [], []
    for b, P, res in path:
        R = res.levels(P)
        wr, w1090 = edge_width(g, R[T // 2])
        recs.append(run_record(res, P, method=method, W2=W2, bias=res.objective - W2,
                               kinetic_excess=res.kinetic - W2, width=wr, width_10_90=w1090, **info))
        mids.append(R[T // 2])
        print(f"{method} N={N} T={T} beta={b:.1e} conv={res.converged} it={res.iterations} "
              f"bias={res.objective - W2:.3e} reg={res.reg:.3e} width={wr:.4f}", flush=True)
    ref_mid = geodesic_1d(g, r0, r1, [0.5])[0]
    save_json({"records": recs, "env": environment(), "N": N, "T": T, "pedestal": PED}, out / f"{tag}_{method}_N{N}.json")
    np.savez(out / f"{tag}_{method}_N{N}.npz", x=g.centres[:, 0], betas=np.array([r["beta"] for r in recs]),
             mid=np.array(mids), ref_mid=ref_mid)


if __name__ == "__main__":
    method = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "sweep"
    if mode == "sweep":
        sweep(method)
    elif mode == "refine":
        for N in [64, 128, 256, 512]:
            sweep(method, N=N, T=N // 2, betas=[2e-3], tag="refine")
    else:
        raise ValueError(mode)
