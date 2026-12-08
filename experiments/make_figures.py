import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import FIGURES, RESULTS  # noqa: E402

FIGURES.mkdir(parents=True, exist_ok=True)
TAB = FIGURES.parent / "tables"
TAB.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
                     "lines.linewidth": 1.3, "lines.markersize": 3.5})
COL = {"fisher": "#1b4f9c", "charb3": "#c0392b", "charb10": "#e67e22", "charb30": "#f1c40f",
       "fiw0.1": "#27ae60", "fiw0.03": "#16a085", "fiw0.01": "#8e44ad", "ot": "#555555",
       "fiw_oracle": "#27ae60", "fiw_2pass": "#8e44ad"}
LAB = {"fisher": r"Fisher", "charb3": r"Charbonnier $\kappa=3$", "charb10": r"Charbonnier $\kappa=10$",
       "charb30": r"Charbonnier $\kappa=30$", "fiw0.1": r"FIW$_{\mathrm{OT}}$, $\varepsilon=0.1$",
       "fiw0.03": r"FIW$_{\mathrm{OT}}$, $\varepsilon=0.03$", "fiw0.01": r"FIW$_{\mathrm{OT}}$, $\varepsilon=0.01$",
       "ot": r"exact OT ($\beta=0$)", "fiw_oracle": r"FIW$_{\mathrm{OT}}$", "fiw_2pass": r"FIW$_{\mathrm{F}}$"}


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fit_slope(x, y):
    A = np.vstack([np.log(x), np.ones_like(x)]).T
    coef = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    yhat = A @ coef
    n = len(x)
    s2 = np.sum((np.log(y) - yhat) ** 2) / max(n - 2, 1)
    se = np.sqrt(s2 / np.sum((np.log(x) - np.log(x).mean()) ** 2))
    return coef[0], se, np.exp(coef[1])


def fig_scaling():
    d = RESULTS / "e2_scaling_1d"
    methods = ["fisher", "charb3", "charb10", "charb30", "fiw0.1", "fiw0.01"]
    data = {m: load(d / f"sweep_{m}_N512.json") for m in methods}
    data = {m: v for m, v in data.items() if v}
    if not data:
        return
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.6))
    ax = [axs[0, 0], axs[0, 1], axs[1, 1], axs[1, 0]]
    rows = []
    for m, v in data.items():
        R = v["records"]
        b = np.array([r["beta"] for r in R])
        wd = np.array([r["width"] for r in R])
        bias = np.array([r["bias"] for r in R])
        ax[0].loglog(b, wd, "o-", color=COL[m], label=LAB[m])
        ax[1].loglog(b, bias, "o-", color=COL[m], label=LAB[m])
        ax[3].loglog(b, [r["reg"] for r in R], "o-", color=COL[m], label=LAB[m])
        sel = (b >= 5e-4 - 1e-12) & (b <= 1e-2 + 1e-12)
        sw, sew, cw = fit_slope(b[sel], wd[sel])
        sb, seb, _ = fit_slope(b[sel], bias[sel])
        selw = (b >= 2e-3 - 1e-12) & (b <= 1e-2 + 1e-12)
        sw2, sew2, _ = fit_slope(b[selw], wd[selw])
        rows.append((m, sw, sew, sw2, sew2, sb, seb, cw,
                     max(r["iterations"] for r in R), max(r["residual"] for r in R)))
    bb = np.array([1e-4, 1e-2])
    ax[0].loglog(bb, 1.79 * np.sqrt(bb), "k--", lw=0.8)
    ax[0].loglog(bb, 13.0 * bb, "k:", lw=0.8)
    ax[0].text(1.3e-4, 3.2e-2, r"$1.79\,\beta^{1/2}$", fontsize=7)
    ax[0].text(2.5e-3, 1.4e-2, r"$\propto\beta$", fontsize=7)
    ax[1].loglog(bb, 7.24 * bb ** 1.5, "k--", lw=0.8)
    ax[1].loglog(bb, 78.0 * bb ** 2, "k:", lw=0.8)
    ax[1].text(1.2e-4, 3e-5, r"$\propto\beta^{3/2}$", fontsize=7)
    ax[1].text(1.5e-3, 6e-5, r"$\propto\beta^{2}$", fontsize=7)
    ax[0].set_xlabel(r"$\beta$"); ax[0].set_ylabel("mid-time edge width")
    ax[1].set_xlabel(r"$\beta$"); ax[1].set_ylabel(r"$J_h-W_2^2$")
    ax[3].legend(loc="lower left", frameon=False, fontsize=6.3)
    for m in ["fisher", "charb10", "fiw0.01"]:
        z = d / f"sweep_{m}_N512.npz"
        if not z.exists():
            continue
        Z = np.load(z)
        i = int(np.argmin(np.abs(Z["betas"] - 2e-3)))
        ax[2].plot(Z["x"], Z["mid"][i], color=COL[m], label=LAB[m])
        ref = Z["ref_mid"]
        x = Z["x"]
    if "x" in locals():
        ax[2].plot(x, ref, color="k", lw=0.8, label=r"exact geodesic")
        ax[2].set_xlim(0.2, 0.9)
    ax[2].set_xlabel(r"$x$"); ax[2].set_ylabel(r"$\rho_{1/2}$"); ax[2].set_title(r"$\beta=2\times10^{-3}$")
    ax[2].legend(frameon=False, fontsize=6.3, loc="lower center")
    ax[3].set_xlabel(r"$\beta$"); ax[3].set_ylabel(r"regularizer $\Delta t\,h\sum_{k,e} w\,G_e\,\varphi(s_e)$")
    for a in (ax[0], ax[1], ax[3]):
        a.grid(True, which="both", lw=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_scaling_1d.pdf")
    plt.close(fig)
    with open(TAB / "tab_exponents.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
        f.write("method & width slope & width slope & excess slope & max. & max. \\\\\n")
        f.write(" & $[5\\cdot10^{-4},10^{-2}]$ & $[2\\cdot10^{-3},10^{-2}]$ & $[5\\cdot10^{-4},10^{-2}]$ & Newton it. & residual \\\\\n\\midrule\n")
        for (m, sw, sew, sw2, sew2, sb, seb, cw, it, res) in rows:
            f.write(f"{LAB[m]} & ${sw:.2f}\\pm{sew:.2f}$ & ${sw2:.2f}\\pm{sew2:.2f}$ & ${sb:.2f}\\pm{seb:.2f}$ & {it} & ${res:.0e}$ \\\\\n".replace("e-", "\\mathrm{e}{-}"))
        f.write("\\bottomrule\n\\end{tabular}\n")
    if "fisher" in data and "fiw0.01" in data:
        F = {r["beta"]: r["bias"] for r in data["fisher"]["records"]}
        W = {r["beta"]: r["bias"] for r in data["fiw0.01"]["records"]}
        lines = ["\\begin{tabular}{rrrr}", "\\toprule",
                 "$\\beta$ & Fisher at $\\beta/10$ & FIW$_{\\mathrm{OT}}$, $\\varepsilon=0.01$ & Fisher at $\\beta$ \\\\", "\\midrule"]
        for b in sorted(W, reverse=True):
            lo = min(F, key=lambda x: abs(np.log(x / (b / 10))))
            if abs(np.log(lo / (b / 10))) < 1e-6 and b in F:
                lines.append(f"{b:g} & {F[lo]:.3e} & {W[b]:.3e} & {F[b]:.3e} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TAB / "tab_sandwich.tex").write_text("\n".join(lines) + "\n")
    json.dump({r[0]: {"width_slope": r[1], "width_se": r[2], "width_slope_upper": r[3], "width_se_upper": r[4],
                      "bias_slope": r[5], "bias_se": r[6], "width_prefactor": r[7]} for r in rows},
              open(TAB / "exponents.json", "w"), indent=1)


def fig_refine():
    d = RESULTS / "e2_scaling_1d"
    methods = ["fisher", "charb10", "fiw0.1", "fiw0.03", "fiw0.01"]
    Ns = [64, 128, 256, 512]
    have = {}
    for m in methods:
        rows = []
        for N in Ns:
            j = load(d / f"refine_{m}_N{N}.json")
            if j:
                rows.append((N, j["records"][0]))
        if rows:
            have[m] = rows
    if not have:
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for m, rows in have.items():
        N = np.array([r[0] for r in rows])
        ax[0].loglog(1 / N, [r[1]["width_10_90"] for r in rows], "o-", color=COL[m], label=LAB[m])
        ax[1].loglog(1 / N, [r[1]["bias"] for r in rows], "o-", color=COL[m], label=LAB[m])
    ax[0].set_xlabel(r"$h$"); ax[0].set_ylabel("10-90% rise width at $t=1/2$")
    ax[1].set_xlabel(r"$h$"); ax[1].set_ylabel(r"$J_h-W_2^2$")
    ax[0].legend(frameon=False, fontsize=6.3)
    for a in ax:
        a.grid(True, which="both", lw=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_refine_1d.pdf")
    plt.close(fig)
    out = {m: [{"N": r[0], "width": r[1]["width"], "width_10_90": r[1]["width_10_90"],
                "bias": r[1]["bias"], "reg": r[1]["reg"]} for r in rows] for m, rows in have.items()}
    json.dump(out, open(TAB / "refine.json", "w"), indent=1)


def fig_hq():
    d = RESULTS / "e3_nonconvexity_1d"
    names = ["charb", "pm0.35", "pm0.2", "pm0.1", "pm0.02"]
    recs = {n: load(d / f"{n}.json") for n in names}
    recs = {n: r for n, r in recs.items() if r}
    if not recs:
        return
    lab = {"charb": r"Charbonnier $\kappa=10$", "pm0.35": r"PM $\varepsilon=0.35$", "pm0.2": r"PM $\varepsilon=0.2$",
           "pm0.1": r"PM $\varepsilon=0.1$", "pm0.02": r"PM $\varepsilon=0.02$"}
    col = {"charb": "#e67e22", "pm0.35": "#1b4f9c", "pm0.2": "#27ae60", "pm0.1": "#8e44ad", "pm0.02": "#c0392b"}
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for n, r in recs.items():
        lam = np.array(r["segment_lambda"])
        J = np.array(r["segment_J"])
        chord = (1 - lam) * J[0] + lam * J[-1]
        ax[0].plot(lam, (J - chord) * 1e7, "o-", color=col[n], label=lab[n], ms=2.5)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel(r"$\lambda$"); ax[0].set_ylabel(r"$(J_h(x_\lambda)-\mathrm{chord})\times10^{7}$")
    ax[0].legend(frameon=False, fontsize=6.3)
    x = np.load(d / "x.npy") if (d / "x.npy").exists() else None
    if x is not None:
        for n, ls in [("pm0.02", "-"), ("charb", "-")]:
            if (d / f"{n}_smooth_mid.npy").exists():
                ax[1].plot(x, np.load(d / f"{n}_smooth_mid.npy"), ls, color=col[n], label=lab[n] + ", smooth start")
                ax[1].plot(x, np.load(d / f"{n}_sharp_mid.npy"), "--", color=col[n], label=lab[n] + ", sharp start")
        ax[1].set_xlim(0.25, 0.42)
        ax[1].set_xlabel(r"$x$"); ax[1].set_ylabel(r"$\rho_{1/2}$")
        ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_hq_1d.pdf")
    plt.close(fig)
    with open(TAB / "tab_hq.tex", "w") as f:
        f.write("\\begin{tabular}{lcrrrrrr}\n\\toprule\n")
        f.write("profile & $f_h$ convex & \\multicolumn{2}{c}{$J_h$ at the limit} & $\\|\\Delta\\rho_{1/2}\\|_{L^1}$ & "
                "$\\max(J_h-\\mathrm{chord})$ & \\multicolumn{2}{c}{without $\\ell_w$} \\\\\n"
                "\\cmidrule(lr){3-4}\\cmidrule(lr){7-8}\n"
                " & & smooth start & sharp start & & & $\\Delta J_h$ & $\\|\\Delta\\rho_{1/2}\\|_{L^1}$ \\\\\n\\midrule\n")
        for n in names:
            if n not in recs:
                continue
            r = recs[n]
            lam = np.array(r["segment_lambda"]); J = np.array(r["segment_J"])
            gap = float(np.max(J - ((1 - lam) * J[0] + lam * J[-1])))
            f.write(f"{lab[n]} & {'yes' if r['convex'] else 'no'} & {r['runs']['smooth']['J_phi']:.10f} & "
                    f"{r['runs']['sharp']['J_phi']:.10f} & {r['mid_L1_between_limits']:.1e} & {gap:.1e} & "
                    f"{r['uncorrected']['J_phi'] - r['runs']['smooth']['J_phi']:.1e} & "
                    f"{r['uncorrected']['mid_L1_to_smooth_limit']:.1e} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


E4_RUNS = {"": "e4_images_2d", "_N64": "e4_images_2d_N64"}
METHODS_2D = ["ot", "fisher", "charb10", "fiw_oracle", "fiw_2pass"]


def e4_table(sub):
    d = RESULTS / sub
    out = {}
    for p in ["translate", "split", "mnist"]:
        for noise in ["clean"] + list(range(5)):
            j = load(d / f"{p}_{noise}.json")
            if j:
                out[(p, noise)] = j
    return out


def _key(m, b):
    return "ot" if m == "ot" else f"{m}_b{b:g}"


def fig_frames(problem, sub, suffix, beta=0.003):
    z = RESULTS / sub / f"{problem}_clean.npz"
    if not z.exists():
        return
    Z = np.load(z)
    rows = [("ref", "exact OT")] + [(_key(m, beta), LAB[m]) for m in METHODS_2D[1:]]
    rows = [r for r in rows if r[0] in Z.files]
    keep = Z["keep"]
    N = int(round(np.sqrt(Z["ref"].shape[1])))
    fig, ax = plt.subplots(len(rows), len(keep), figsize=(1.25 * len(keep), 1.25 * len(rows)))
    vmax = max(Z[k].max() for k, _ in rows)
    for i, (k, name) in enumerate(rows):
        for j, kk in enumerate(keep):
            # Frames are stored as rho[ix, iy]; imshow wants rows = y, hence .T with origin="lower".
            ax[i, j].imshow(Z[k][j].reshape(N, N).T, origin="lower", cmap="magma", vmin=0, vmax=vmax,
                            interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(f"$t={kk / keep[-1]:.2f}$")
            if j == 0:
                ax[i, j].set_ylabel(name, fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES / f"fig_frames_{problem}{suffix}.pdf")
    plt.close(fig)


def _sens_2d(sub, problem, seed, key):
    d = RESULTS / sub
    zc, zn = d / f"{problem}_clean.npz", d / f"{problem}_{seed}.npz"
    if not (zc.exists() and zn.exists()):
        return None
    C, Nz = np.load(zc), np.load(zn)
    if key not in C.files or key not in Nz.files:
        return None
    # Noisy runs store only t = 1/2; clean runs store t = 0, 1/4, 1/2, 3/4, 1.
    return float(np.abs(Nz[key][0] - C[key][2]).sum() / C["ref"].shape[1])


def w2_2d(a, b):
    import ot
    N = int(round(np.sqrt(a.size)))
    c = (np.arange(N) + 0.5) / N
    X = np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(-1, 2)
    return float(np.sqrt(ot.emd2(a / a.sum(), b / b.sum(), ot.dist(X, X), numItermax=10_000_000)))


def w2_metrics(sub):
    d = RESULTS / sub
    cache_file = d / "w2_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    for z in sorted(d.glob("*.npz")):
        prob, noise = z.stem.split("_")
        zc = d / f"{prob}_clean.npz"
        if not zc.exists():
            continue
        C, Z = np.load(zc), np.load(z)
        for key in Z.files:
            ck = f"{z.stem}|{key}"
            if key in ("ref", "keep") or ck in cache:
                continue
            if noise == "clean":
                cache[ck] = [w2_2d(Z[key][j], C["ref"][j]) for j in (1, 2, 3)]
            else:
                cache[ck] = [w2_2d(Z[key][0], C["ref"][2])]
        cache_file.write_text(json.dumps(cache))
    return cache


def tab_clean(table, sub, suffix):
    W = w2_metrics(sub)
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "problem & method & $\\beta$ & $W_2$ error & $L^1$ error & $\\TV$ ratio at $t=\\frac12$ & path runtime (s) \\\\", "\\midrule"]
    for p in ["translate", "split", "mnist"]:
        j = table.get((p, "clean"))
        if not j:
            continue
        for m in METHODS_2D:
            for r in j["records"]:
                if r["method"] != m:
                    continue
                w2 = np.mean(W.get(f"{p}_clean|{_key(m, r['beta'])}", [np.nan]))
                rt = r.get("path_runtime", r.get("runtime", 0.0))
                lines.append(f"{p} & {LAB[m]} & {r['beta']:g} & {w2:.4f} & {r['l1_mean']:.4f} & {r['tv_ratio_mid']:.3f} & {rt:.0f} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (TAB / f"tab_clean_2d{suffix}.tex").write_text("\n".join(lines) + "\n")


def noise_2d(table, sub, suffix):
    W = w2_metrics(sub)
    probs = [p for p in ["translate", "split"] if any(k[0] == p and k[1] != "clean" for k in table)]
    if not probs:
        return
    fig, ax = plt.subplots(2, len(probs), figsize=(3.3 * len(probs), 4.6), squeeze=False)
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "problem & method & $\\beta$ & $W_2$ to clean exact OT & $L^1$ to clean exact OT & $L^1$(noisy, clean) \\\\",
             "\\midrule"]
    out = {}
    for col, p in enumerate(probs):
        a, a2 = ax[0, col], ax[1, col]
        seeds = [k[1] for k in table if k[0] == p and k[1] != "clean"]
        for m in METHODS_2D:
            bs = sorted({r["beta"] for s in seeds for r in table[(p, s)]["records"] if r["method"] == m})
            stats = []
            for b in bs:
                key = _key(m, b)
                l1v = [r["l1_mean"] for s in seeds for r in table[(p, s)]["records"] if r["method"] == m and r["beta"] == b]
                w2 = [W[f"{p}_{s}|{key}"][0] for s in seeds if f"{p}_{s}|{key}" in W]
                sens = [x for x in (_sens_2d(sub, p, s, key) for s in seeds) if x is not None]
                st = [np.mean(w2), np.std(w2, ddof=1), np.mean(l1v), np.std(l1v, ddof=1),
                      np.mean(sens), np.std(sens, ddof=1), len(seeds)]
                stats.append(st)
                out[f"{p}|{m}|{b}"] = st
                lines.append(f"{p} & {LAB[m]} & {b:g} & ${st[0]:.4f}\\pm{st[1]:.4f}$ & "
                             f"${st[2]:.3f}\\pm{st[3]:.3f}$ & ${st[4]:.3f}\\pm{st[5]:.3f}$ \\\\")
            if not stats:
                continue
            S = np.array(stats)
            if m == "ot":
                a.axhline(S[0, 2], color=COL[m], ls="--", lw=0.9, label=LAB[m])
                a.axhspan(S[0, 2] - S[0, 3], S[0, 2] + S[0, 3], color=COL[m], alpha=0.12)
                a2.axhline(S[0, 4], color=COL[m], ls="--", lw=0.9, label=LAB[m])
            else:
                a.errorbar(bs, S[:, 2], yerr=S[:, 3], fmt="o-", color=COL[m], label=LAB[m], capsize=2)
                a2.errorbar(bs, S[:, 4], yerr=S[:, 5], fmt="o-", color=COL[m], label=LAB[m], capsize=2)
        lines.append("\\midrule")
        for aa in (a, a2):
            aa.set_xscale("log"); aa.set_xlabel(r"$\beta$"); aa.grid(True, which="both", lw=0.3, alpha=0.4)
        a.set_ylabel(r"$L^1$ error vs. clean exact OT")
        a2.set_ylabel(r"$L^1$(noisy, clean) at $t=1/2$")
        a.set_title({"translate": "translation", "split": "splitting"}[p] + f" ({len(seeds)} noise seeds)")
    ax[0, 0].legend(frameon=False, fontsize=6.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"fig_noise_2d{suffix}.pdf")
    plt.close(fig)
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (TAB / f"tab_noise_2d_full{suffix}.tex").write_text("\n".join(lines) + "\n")
    json.dump(out, open(TAB / f"noise_2d_full{suffix}.json", "w"), indent=1)


def fig_noise_1d():
    d = RESULTS / "e5_noise_1d"
    clean = load(d / "clean.json")
    seeds = [s for s in range(10) if (d / f"{s}.json").exists()]
    if not clean or not seeds:
        return None
    C = np.load(d / "clean.npz")
    h = 1.0 / C["ref"].shape[1]
    methods = ["ot", "fisher", "charb10", "fiw_oracle", "fiw_2pass"]
    err, sens = {}, {}
    for s in seeds:
        J = load(d / f"{s}.json"); Z = np.load(d / f"{s}.npz")
        for r in J["records"]:
            m, b = r["method"], r["beta"]
            key = "ot" if m == "ot" else f"{m}_b{b:g}"
            err.setdefault((m, b), []).append(r["l1_mean"])
            sens.setdefault((m, b), []).append(float(h * np.abs(Z[key] - C[key]).sum(axis=1).mean()))
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    summary = {}
    for m in methods:
        bs = sorted(b for (mm, b) in err if mm == m)
        mu = np.array([np.mean(err[(m, b)]) for b in bs]); sd = np.array([np.std(err[(m, b)], ddof=1) for b in bs])
        smu = np.array([np.mean(sens[(m, b)]) for b in bs]); ssd = np.array([np.std(sens[(m, b)], ddof=1) for b in bs])
        summary[m] = {b: (float(mu[i]), float(sd[i]), float(smu[i]), float(ssd[i]), len(err[(m, b)])) for i, b in enumerate(bs)}
        if m == "ot":
            ax[0].axhline(mu[0], color=COL[m], ls="--", lw=0.9, label=LAB[m])
            ax[0].axhspan(mu[0] - sd[0], mu[0] + sd[0], color=COL[m], alpha=0.12)
            ax[1].axhline(smu[0], color=COL[m], ls="--", lw=0.9, label=LAB[m])
        else:
            ax[0].errorbar(bs, mu, yerr=sd, fmt="o-", color=COL[m], label=LAB[m], capsize=2)
            ax[1].errorbar(bs, smu, yerr=ssd, fmt="o-", color=COL[m], label=LAB[m], capsize=2)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel(r"$\beta$"); a.grid(True, which="both", lw=0.3, alpha=0.4)
    ax[0].set_ylabel(r"$L^1$ error vs. clean geodesic")
    ax[1].set_ylabel(r"$L^1$(noisy, clean)")
    ax[0].set_title(f"1D translation, {len(seeds)} noise seeds")
    ax[0].legend(frameon=False, fontsize=6.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_noise_1d.pdf")
    plt.close(fig)
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "method & $\\beta$ & $L^1$ error vs. clean geodesic & $L^1$(noisy, clean) & edge width \\\\", "\\midrule"]
    cl = {(r["method"], r["beta"]): r for r in clean["records"]}
    for m in methods:
        for b, (mu, sd, smu, ssd, _) in summary[m].items():
            ew = cl.get((m, b), {}).get("edge_width_mid", float("nan"))
            lines.append(f"{LAB[m]} & {b:g} & ${mu:.4f}\\pm{sd:.4f}$ & ${smu:.4f}\\pm{ssd:.4f}$ & {ew:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_noise_1d.tex").write_text("\n".join(lines) + "\n")
    json.dump({m: {str(b): v for b, v in d_.items()} for m, d_ in summary.items()}, open(TAB / "noise_1d.json", "w"), indent=1)
    return summary


def _sci(x):
    m, e = f"{x:+.2e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def fig_e1():
    d = RESULTS / "e1_gaussian"
    recs = [load(p) for p in sorted(d.glob("N*.json"))]
    recs = sorted([r for r in recs if r], key=lambda r: r["N"])
    if not recs:
        return
    N = np.array([r["N"] for r in recs])
    eJ = np.array([r["rel_err_J"] for r in recs])
    ev = np.array([r["rel_err_var"] for r in recs])
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.3))
    ax[0].loglog(1 / N, eJ, "o-", label=r"$|J_h-\mathcal{J}_\beta|/\mathcal{J}_\beta$")
    ax[0].loglog(1 / N, ev, "s-", label=r"rel. error of mid-time variance")
    ax[0].set_xlabel(r"$h$"); ax[0].legend(frameon=False, fontsize=6.5)
    ax[0].grid(True, which="both", lw=0.3, alpha=0.4)
    r = recs[-1]
    dec = [hh_["dec"] for hh_ in r["history"]]
    ax[1].semilogy(np.arange(1, len(dec) + 1), np.array(dec) / 2, "o-")
    ax[1].set_xlabel("Newton iteration (last continuation stage)"); ax[1].set_ylabel(r"$\lambda_{\mathrm{N}}^2/2$")
    ax[1].set_title(f"$N={r['N']}$, $T={r['T']}$, $\\beta={r['beta']}$")
    ax[1].grid(True, which="both", lw=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_gaussian.pdf")
    plt.close(fig)
    lines = ["\\begin{tabular}{rrrrrrrr}", "\\toprule",
             "$N$ & $J_h$ & $(J_h-\\mathcal J_\\beta)/\\mathcal J_\\beta$ & $\\sigma^2_{1/2}$ (discrete) & rel. error & Newton it. & residual & runtime (s) \\\\", "\\midrule"]
    for r in recs:
        lines.append(f"{r['N']} & {r['objective']:.6f} & ${_sci((r['objective'] - r['J_star']) / r['J_star'])}$ & {r['var_mid']:.4e} & {r['rel_err_var']:.2e} & "
                     f"{sum(r['iterations_path'])} & {r['residual']:.0e} & {r['runtime_path']:.0f} \\\\")
    lines.append(f"$\\infty$ & {recs[0]['J_star']:.6f} & & {recs[0]['u_mid_star']:.4e} & & & & \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_gaussian.tex").write_text("\n".join(lines).replace("e-0", "e-") + "\n")


def noise_stats_1d():
    from scipy.stats import ttest_rel
    d = RESULTS / "e5_noise_1d"
    recs = {}
    for s in range(10):
        j = load(d / f"{s}.json")
        if j is None:
            return None
        for r in j["records"]:
            recs[(r["method"], r["beta"], s)] = r["l1_mean"]
    methods = ["ot", "fisher", "charb10", "fiw_oracle", "fiw_2pass"]
    sel, test = range(5), range(5, 10)
    best = {}
    for m in methods:
        bs = sorted({b for (mm, b, _) in recs if mm == m})
        best[m] = min(bs, key=lambda b: np.mean([recs[(m, b, s)] for s in sel]))
    vec = {m: np.array([recs[(m, best[m], s)] for s in test]) for m in methods}
    out = {"best_beta": best, "test_mean": {m: float(v.mean()) for m, v in vec.items()},
           "test_sd": {m: float(v.std(ddof=1)) for m, v in vec.items()}, "tests": {}}
    for a, b in [("charb10", "fisher"), ("charb10", "ot"), ("fisher", "ot"), ("fiw_2pass", "fisher"),
                 ("fiw_oracle", "charb10"), ("charb10", "fiw_2pass")]:
        t = ttest_rel(vec[a], vec[b])
        out["tests"][f"{a}-{b}"] = {"mean_diff": float((vec[a] - vec[b]).mean()), "p": float(t.pvalue),
                                    "n_better": int(np.sum(vec[a] < vec[b]))}
    json.dump(out, open(TAB / "noise_1d_stats.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    fig_scaling()
    fig_refine()
    fig_hq()
    fig_e1()
    for suffix, sub in E4_RUNS.items():
        table = e4_table(sub)
        if not table:
            continue
        for p in ["translate", "split", "mnist"]:
            fig_frames(p, sub, suffix)
        tab_clean(table, sub, suffix)
        noise_2d(table, sub, suffix)
    fig_noise_1d()
    noise_stats_1d()
