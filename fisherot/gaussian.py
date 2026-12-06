from __future__ import annotations

import numpy as np
from scipy.integrate import quad


# Fisher-regularized transport between N(a, s0^2 I) and N(b, s0^2 I) on R^d: the minimizer is
# N(a + t(b - a), u(t) I) with u(t) = s0^2 + c t (1 - t), c = 2 (sqrt(s0^4 + beta^2) - s0^2).


def variance_path(t, s0, beta):
    c = 2.0 * (np.sqrt(s0 ** 4 + beta ** 2) - s0 ** 2)
    return s0 ** 2 + c * t * (1 - t)


def value(shift_sq, s0, beta, d):
    c = 2.0 * (np.sqrt(s0 ** 4 + beta ** 2) - s0 ** 2)

    def f(t):
        u = s0 ** 2 + c * t * (1 - t)
        du = c * (1 - 2 * t)
        return du * du / (4 * u) + beta ** 2 / u

    integral, _ = quad(f, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13, limit=200)
    return shift_sq + d * integral


def regularizer(s0, beta, d):
    c = 2.0 * (np.sqrt(s0 ** 4 + beta ** 2) - s0 ** 2)
    integral, _ = quad(lambda t: d / (s0 ** 2 + c * t * (1 - t)), 0.0, 1.0, epsabs=1e-14, epsrel=1e-13)
    return integral
