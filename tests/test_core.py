import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fisherot import Charbonnier, Fisher, Grid, PeronaMalik, Problem, eps_star, solve  # noqa: E402
from fisherot import discrete_convexity_margin  # noqa: E402
from fisherot import gaussian, reference  # noqa: E402
from fisherot.halfquad import half_quadratic  # noqa: E402
from fisherot.solver import continuation_betas, solve_path  # noqa: E402
from fisherot.krylov import fgmres, nested_dissection  # noqa: E402


def random_data(grid, rng):
    return grid.normalize(0.2 + rng.random(grid.ncell)), grid.normalize(0.2 + rng.random(grid.ncell))


class TestDerivatives(unittest.TestCase):
    def check(self, d, N, T, prof, weighted, linear):
        rng = np.random.default_rng(1)
        g = Grid(N, d)
        r0, r1 = random_data(g, rng)
        w = 0.1 + rng.random((T - 1, g.nedge)) if weighted else None
        lin = rng.random((T - 1, g.nedge)) if linear else None
        P = Problem(g, r0, r1, T, beta=0.3, profile=prof, weights=w, linear=lin)
        m, r = P.initial_point()
        m = m + 0.3 * rng.standard_normal(m.size)
        r = r * (1 + 0.2 * rng.standard_normal(r.size))
        x = np.concatenate([m, r])
        nm = P.nm
        f = lambda z: P.objective(z[:nm], z[nm:])  # noqa: E731
        gfull = np.concatenate(P.derivatives(m, r)[:2])
        H = P.full_hessian(m, r).toarray()
        eps = 1e-6
        gfd = np.zeros_like(x)
        Hfd = np.zeros((x.size, x.size))
        for i in range(x.size):
            e = np.zeros_like(x)
            e[i] = eps
            gfd[i] = (f(x + e) - f(x - e)) / (2 * eps)
            gp = np.concatenate(P.derivatives((x + e)[:nm], (x + e)[nm:])[:2])
            gn = np.concatenate(P.derivatives((x - e)[:nm], (x - e)[nm:])[:2])
            Hfd[:, i] = (gp - gn) / (2 * eps)
        self.assertLess(np.abs(gfd - gfull).max() / np.abs(gfull).max(), 1e-7)
        self.assertLess(np.abs(Hfd - H).max() / np.abs(H).max(), 1e-7)

    def test_all(self):
        for d, N, T in [(1, 10, 4), (2, 4, 3)]:
            for prof in [Fisher(), Charbonnier(3.0), PeronaMalik(2.0, 0.1)]:
                self.check(d, N, T, prof, False, False)
            self.check(d, N, T, Fisher(), True, True)


class TestProfiles(unittest.TestCase):
    def test_half_quadratic_identity(self):
        s = np.linspace(0, 50, 2001)
        rng = np.random.default_rng(0)
        for prof in [Charbonnier(3.0), PeronaMalik(2.0, 0.05), PeronaMalik(2.0, 0.5)]:
            w = prof.weight(s)
            np.testing.assert_allclose(w * s * s + prof.psi_circ(w), prof.phi(s), rtol=1e-9, atol=1e-9)
            lo = 0.06 if prof.name == "perona_malik" else 1e-3
            for _ in range(5):
                wr = rng.uniform(lo, 1.0, s.size)
                self.assertTrue(np.all(wr * s * s + prof.psi_circ(wr) >= prof.phi(s) - 1e-9))

    def test_eps_star(self):
        e = eps_star()
        self.assertAlmostEqual(e, 0.30856154596377, places=12)
        s = np.linspace(1e-6, 10, 200001)
        self.assertGreaterEqual(PeronaMalik(1.0, e + 1e-9).d2phi(s).min(), -1e-12)
        self.assertLess(PeronaMalik(1.0, e - 1e-3).d2phi(s).min(), 0)
        self.assertGreaterEqual(discrete_convexity_margin(PeronaMalik(1.0, e), h=1 / 32)[0], 0)
        self.assertLess(discrete_convexity_margin(PeronaMalik(1.0, 0.1), h=1 / 32)[0], 0)

    def test_charbonnier_limits(self):
        s = np.linspace(0, 1, 101)
        np.testing.assert_allclose(Charbonnier(1e4).phi(s), s * s, rtol=1e-6)
        self.assertAlmostEqual(Charbonnier(2.0).phi(np.array([1e8]))[0] / 1e8, 4.0, places=6)


class TestSolver(unittest.TestCase):
    def setUp(self):
        self.g = Grid(12, 2)
        rng = np.random.default_rng(3)
        self.r0, self.r1 = random_data(self.g, rng)
        self.T = 6

    def test_feasible_and_converged(self):
        P = Problem(self.g, self.r0, self.r1, self.T, beta=0.1)
        res = solve(P)
        self.assertTrue(res.converged)
        self.assertLess(res.residual, 1e-12)
        self.assertGreater(res.min_density, 0)

    def test_unit_weights_equal_fisher(self):
        g, T = self.g, self.T
        P1 = Problem(g, self.r0, self.r1, T, beta=0.1)
        P2 = Problem(g, self.r0, self.r1, T, beta=0.1, weights=np.ones((T - 1, g.nedge)))
        P3 = Problem(g, self.r0, self.r1, T, beta=0.1, profile=PeronaMalik(1.0, 1.0))
        m, r = P1.initial_point()
        self.assertAlmostEqual(P1.objective(m, r), P2.objective(m, r), places=13)
        self.assertAlmostEqual(P1.objective(m, r), P3.objective(m, r), places=13)

    def test_weight_monotonicity(self):
        g, T = self.g, self.T
        rng = np.random.default_rng(5)
        w = rng.uniform(0.05, 1.0, (T - 1, g.nedge))
        J1 = solve(Problem(g, self.r0, self.r1, T, beta=0.1)).objective
        Jw = solve(Problem(g, self.r0, self.r1, T, beta=0.1, weights=w)).objective
        Je = solve(Problem(g, self.r0, self.r1, T, beta=0.1 * np.sqrt(0.05))).objective
        self.assertLessEqual(Jw, J1 + 1e-12)
        self.assertGreaterEqual(Jw, Je - 1e-12)

    def test_envelope(self):
        g, T = self.g, self.T
        b, db = 0.1, 2e-5
        res = solve(Problem(g, self.r0, self.r1, T, beta=b))
        Jp = solve(Problem(g, self.r0, self.r1, T, beta=np.sqrt(b ** 2 + db)), x0=(res.m, res.r)).objective
        Jm = solve(Problem(g, self.r0, self.r1, T, beta=np.sqrt(b ** 2 - db)), x0=(res.m, res.r)).objective
        self.assertAlmostEqual((Jp - Jm) / (2 * db), res.reg, delta=1e-5 * res.reg)

    def test_continuation_matches_cold_start(self):
        g, T = self.g, self.T
        mk = lambda b: Problem(g, self.r0, self.r1, T, beta=b)  # noqa: E731
        path = solve_path(mk, continuation_betas(0.03, 1.0, 0.4))
        cold = solve(mk(0.03), max_iter=500)
        self.assertAlmostEqual(path[-1][2].objective, cold.objective, delta=1e-10)

    def test_half_quadratic_fixed_point(self):
        g, T, beta = self.g, self.T, 0.1
        prof = Charbonnier(2.0)
        Pphi = Problem(g, self.r0, self.r1, T, beta, profile=prof)
        direct = solve(Pphi)
        x0 = Problem(g, self.r0, self.r1, T, beta).initial_point()
        (m, r), _, hist = half_quadratic(g, self.r0, self.r1, T, beta, prof, x0, n_outer=200, tol_w=1e-12)
        J = [h["J_HQ"] for h in hist]
        self.assertTrue(all(J[i + 1] <= J[i] + 1e-12 for i in range(len(J) - 1)))
        self.assertAlmostEqual(Pphi.objective(m, r), direct.objective, delta=1e-9)
        (_, ru), _, _ = half_quadratic(g, self.r0, self.r1, T, beta, prof, x0, n_outer=200, correction=False,
                                        tol_w=1e-12)
        self.assertGreater(np.max(np.abs(ru - direct.r)), 1e-6)


class TestReferences(unittest.TestCase):
    def test_1d_translation(self):
        g = Grid(200, 1)
        x = g.centres[:, 0]
        r0 = g.normalize(np.exp(-((x - 0.3) / 0.05) ** 2 / 2) + 1e-300)
        r1 = g.normalize(np.exp(-((x - 0.6) / 0.05) ** 2 / 2) + 1e-300)
        self.assertAlmostEqual(reference.w2_squared_1d(g, r0, r1), 0.09, delta=1e-6)
        G = reference.geodesic_1d(g, r0, r1, [0.0, 1.0])
        self.assertLess(np.abs(G[0] - r0).max() / r0.max(), 1e-5)
        self.assertLess(np.abs(G[1] - r1).max() / r1.max(), 1e-5)

    def test_2d_plan_marginals(self):
        g = Grid(10, 2)
        rng = np.random.default_rng(0)
        r0, r1 = random_data(g, rng)
        plan = reference.ot_plan(g, r0, r1)
        F = reference.displacement_interpolation(g, plan, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(F[0], r0, rtol=1e-9)
        np.testing.assert_allclose(F[2], r1, rtol=1e-9)
        self.assertAlmostEqual(g.mass(F[1]), 1.0, places=12)

    def test_gaussian_closed_form(self):
        s0, beta, d = 0.07, 1e-4, 2
        beta_el = 0.01
        J = gaussian.value(0.32, s0, beta, d)
        self.assertAlmostEqual((J - 0.32) / (beta ** 2 * d / s0 ** 2), 1.0, delta=1e-3)
        t = np.linspace(0.1, 0.9, 9)
        hh = 1e-4
        sig = lambda tt: np.sqrt(gaussian.variance_path(tt, s0, beta_el))  # noqa: E731
        sdd = (sig(t + hh) - 2 * sig(t) + sig(t - hh)) / hh ** 2
        np.testing.assert_allclose(sdd, -beta_el ** 2 / sig(t) ** 3, rtol=1e-4)


class TestKrylov(unittest.TestCase):
    def test_fgmres(self):
        rng = np.random.default_rng(0)
        A = np.eye(40) + 0.3 * rng.standard_normal((40, 40)) / np.sqrt(40)
        b = rng.standard_normal(40)
        _, _, rel = fgmres(lambda v: A @ v, lambda v: v, b, rtol=1e-12, maxiter=40)
        self.assertLess(rel, 1e-11)
        Ainv = np.linalg.inv(A)
        _, its, rel = fgmres(lambda v: A @ v, lambda v: Ainv @ v, b, rtol=1e-12, maxiter=40)
        self.assertLessEqual(its, 2)

    def test_nested_dissection_is_permutation(self):
        for d, N, T in [(1, 20, 6), (2, 8, 5)]:
            g = Grid(N, d)
            rng = np.random.default_rng(1)
            r0, r1 = random_data(g, rng)
            P = Problem(g, r0, r1, T, beta=0.1)
            p = nested_dissection(P, leaf=16)
            self.assertTrue(np.array_equal(np.sort(p), np.arange((2 * T - 1) * g.ncell - 1)))

    def test_krylov_matches_direct(self):
        g = Grid(12, 2)
        rng = np.random.default_rng(4)
        r0, r1 = random_data(g, rng)
        mk = lambda b: Problem(g, r0, r1, 8, beta=b, profile=Charbonnier(3.0))  # noqa: E731
        seq = continuation_betas(0.01, 0.5, 0.4)
        d = solve_path(mk, seq)
        k = solve_path(mk, seq, linear_solver="krylov")
        self.assertTrue(all(q[2].converged for q in d + k))
        self.assertAlmostEqual(d[-1][2].objective, k[-1][2].objective, delta=1e-10)
        self.assertLess(np.max(np.abs(d[-1][2].r - k[-1][2].r)), 1e-6)
        self.assertLess(k[-1][2].residual, 1e-9)


if __name__ == "__main__":
    unittest.main()
