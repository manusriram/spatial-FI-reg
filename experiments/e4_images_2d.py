import argparse
import time

import numpy as np

from common import environment, outdir, run_record, save_json

from fisherot import Charbonnier, Grid, Problem, solve
from fisherot.data import add_noise, mnist_pair, square_split, square_translation
from fisherot.halfquad import pm_weights
from fisherot.metrics import fisher_information, l1, ramp_width, total_variation
from fisherot.reference import displacement_interpolation, ot_plan
from fisherot.solver import continuation_betas, solve_path

PED, SIGMA = 0.05, 0.05
BETAS = [0.01, 0.003, 0.001]
EPS, KAPPA_W, KAPPA = 0.1, 10.0, 10.0


def data(problem, g):
    if problem == "translate":
        return square_translation(g, pedestal=PED)
    if problem == "split":
        return square_split(g, pedestal=PED)
    if problem == "mnist":
        return mnist_pair(g, pedestal=PED)
    raise ValueError(problem)


def metrics(g, R, ref, problem):
    T = R.shape[0] - 1
    ks = [T // 4, T // 2, 3 * T // 4]
    m = {f"l1_t{k}": l1(g, R[k], ref[k]) for k in ks}
    m["l1_mean"] = float(np.mean([m[f"l1_t{k}"] for k in ks]))
    mid = R[T // 2]
    m["tv_mid"] = total_variation(g, mid)
    m["tv_ratio_mid"] = m["tv_mid"] / total_variation(g, ref[T // 2])
    m["fisher_mid"] = fisher_information(g, mid)
    if problem == "translate":
        N = g.N
        x = (np.arange(N) + 0.5) / N
        F = mid.reshape(N, N)
        # At t = 1/2 the square is centred at (0.5, 0.5); average the two rows straddling y = 0.5.
        p = 0.5 * (F[:, N // 2 - 1] + F[:, N // 2])
        sel = (x > 0.2) & (x < 0.5)
        m["edge_width_mid"] = ramp_width(x[sel], p[sel])
    return m


def main(problem, noise, N=32, T=16, linear_solver="direct"):
    out = outdir("e4_images_2d" if N == 32 else f"e4_images_2d_N{N}")
    tag = f"{problem}_{noise}"
    g = Grid(N, 2)
    c0, c1 = data(problem, g)
    if noise == "clean":
        r0, r1 = c0, c1
    else:
        s = int(noise)
        r0, r1 = add_noise(g, c0, SIGMA, seed=2 * s), add_noise(g, c1, SIGMA, seed=2 * s + 1)
    times = np.arange(T + 1) / T
    ref = displacement_interpolation(g, ot_plan(g, c0, c1), times)
    recs = []
    frames = {}
    t0 = time.perf_counter()
    plan = ot_plan(g, r0, r1)
    R_ot = displacement_interpolation(g, plan, times)
    rec = {"method": "ot", "beta": 0.0, "runtime": time.perf_counter() - t0, "W2": plan[3]}
    rec.update(metrics(g, R_ot, ref, problem))
    recs.append(rec)
    frames["ot"] = R_ot
    print(tag, "ot", "l1 %.4f" % rec["l1_mean"], flush=True)
    # Displaced plan mass can leave cells empty; half the smallest data value keeps log finite while
    # leaving those cells far below the pedestal, so edges of the reference still get weight eps.
    ref_floor = np.maximum(ref[1:-1], 0.5 * min(c0.min(), c1.min()))
    w_oracle = pm_weights(g, ref_floor, EPS, KAPPA_W)
    factories = {
        "fisher": lambda b: Problem(g, r0, r1, T, beta=b),
        "charb10": lambda b: Problem(g, r0, r1, T, beta=b, profile=Charbonnier(KAPPA)),
        "fiw_oracle": lambda b: Problem(g, r0, r1, T, beta=b, weights=w_oracle),
    }
    seq = sorted(set(continuation_betas(min(BETAS), 0.3, 0.4)) | set(BETAS), reverse=True)
    fisher_sols = {}
    for name, fac in factories.items():
        t0 = time.perf_counter()
        path = solve_path(fac, seq, record=BETAS, linear_solver=linear_solver)
        tot = time.perf_counter() - t0
        for b, P, res in path:
            R = res.levels(P)
            rec = run_record(res, P, method=name, path_runtime=tot)
            rec.pop("profile", None)
            rec.pop("history", None)
            rec.update(metrics(g, R, ref, problem))
            recs.append(rec)
            frames[f"{name}_b{b:g}"] = R
            if name == "fisher":
                fisher_sols[b] = (res.m, res.r, R)
            print(tag, name, "beta", b, "conv", res.converged, "l1 %.4f" % rec["l1_mean"],
                  "path %.0fs" % tot, flush=True)
    for b in BETAS:
        m, r, R = fisher_sols[b]
        w = pm_weights(g, R[1:-1], EPS, KAPPA_W)
        P = Problem(g, r0, r1, T, beta=b, weights=w)
        res = solve(P, x0=(m, r), linear_solver=linear_solver)
        R2 = res.levels(P)
        rec = run_record(res, P, method="fiw_2pass", mean_weight=float(w.mean()))
        rec.pop("profile", None)
        rec.update(metrics(g, R2, ref, problem))
        recs.append(rec)
        frames[f"fiw_2pass_b{b:g}"] = R2
        print(tag, "fiw_2pass beta", b, "conv", res.converged, "l1 %.4f" % rec["l1_mean"], flush=True)
    save_json({"problem": problem, "noise": noise, "sigma": SIGMA, "N": N, "T": T, "pedestal": PED,
               "linear_solver": linear_solver, "records": recs,
               "mean_oracle_weight": float(w_oracle.mean()), "env": environment()},
              out / f"{tag}.json")
    keep = [0, T // 4, T // 2, 3 * T // 4, T] if noise == "clean" else [T // 2]
    np.savez_compressed(out / f"{tag}.npz", ref=ref[keep], keep=np.array(keep),
                        **{k: v[keep] for k, v in frames.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["translate", "split", "mnist"])
    ap.add_argument("noise")
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--solver", default="direct", choices=["direct", "krylov"])
    a = ap.parse_args()
    main(a.problem, a.noise, a.N, a.T, a.solver)
