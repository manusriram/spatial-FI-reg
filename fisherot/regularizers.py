from __future__ import annotations

import numpy as np


# A profile phi defines I_phi(rho) = int rho phi(|grad log rho|). weight(s) = phi'(s)/(2s) and
# psi_circ are the half-quadratic pair: phi(s) = min_w [w s^2 + psi_circ(w)], attained at weight(s).
class Profile:
    name = "profile"
    convex = True

    def phi(self, s):
        raise NotImplementedError

    def dphi(self, s):
        raise NotImplementedError

    def d2phi(self, s):
        raise NotImplementedError

    def weight(self, s):
        s = np.asarray(s, dtype=float)
        out = np.empty_like(s)
        # phi'(s)/(2s) is 0/0 at s = 0; its limit is phi''(0)/2 since phi'(0) = 0.
        small = s < 1e-12
        out[small] = 0.5 * self.d2phi(np.zeros(np.count_nonzero(small)))
        out[~small] = self.dphi(s[~small]) / (2.0 * s[~small])
        return out

    def psi_circ(self, w):
        raise NotImplementedError

    def describe(self):
        return {"name": self.name}


class Fisher(Profile):
    name = "fisher"

    def phi(self, s):
        return np.asarray(s, dtype=float) ** 2

    def dphi(self, s):
        return 2.0 * np.asarray(s, dtype=float)

    def d2phi(self, s):
        return np.full(np.shape(s), 2.0)

    def weight(self, s):
        return np.ones(np.shape(s))

    def psi_circ(self, w):
        return np.zeros(np.shape(w))


class Charbonnier(Profile):
    name = "charbonnier"

    def __init__(self, kappa: float):
        self.k = float(kappa)

    def phi(self, s):
        s = np.asarray(s, dtype=float)
        q = s / self.k
        # 2k^2 (sqrt(1 + q^2) - 1), rewritten to avoid cancellation for s << k.
        return 2.0 * s * s / (np.sqrt(1.0 + q * q) + 1.0)

    def dphi(self, s):
        s = np.asarray(s, dtype=float)
        return 2.0 * s / np.sqrt(1.0 + (s / self.k) ** 2)

    def d2phi(self, s):
        s = np.asarray(s, dtype=float)
        return 2.0 * (1.0 + (s / self.k) ** 2) ** (-1.5)

    def weight(self, s):
        s = np.asarray(s, dtype=float)
        return 1.0 / np.sqrt(1.0 + (s / self.k) ** 2)

    def psi_circ(self, w):
        w = np.asarray(w, dtype=float)
        return self.k ** 2 * (1.0 - w) ** 2 / w

    def describe(self):
        return {"name": self.name, "kappa": self.k}


class PeronaMalik(Profile):
    # The profile whose half-quadratic weight is eps + (1 - eps) exp(-s^2/k^2).
    name = "perona_malik"

    def __init__(self, kappa: float, eps: float):
        self.k = float(kappa)
        self.eps = float(eps)
        self.convex = self.eps >= eps_star()

    def phi(self, s):
        s = np.asarray(s, dtype=float)
        q2 = (s / self.k) ** 2
        return self.eps * s * s + (1.0 - self.eps) * self.k ** 2 * (-np.expm1(-q2))

    def dphi(self, s):
        s = np.asarray(s, dtype=float)
        return 2.0 * s * self.weight(s)

    def d2phi(self, s):
        s = np.asarray(s, dtype=float)
        q2 = (s / self.k) ** 2
        return 2.0 * self.eps + (1.0 - self.eps) * (2.0 - 4.0 * q2) * np.exp(-q2)

    def weight(self, s):
        s = np.asarray(s, dtype=float)
        return self.eps + (1.0 - self.eps) * np.exp(-((s / self.k) ** 2))

    def psi_circ(self, w):
        w = np.asarray(w, dtype=float)
        # w -> eps gives 0 * log 0 -> 0; the clip keeps log finite so the product stays 0.
        x = np.clip((w - self.eps) / (1.0 - self.eps), 1e-300, 1.0)
        return (w - self.eps) * self.k ** 2 * np.log(x) + self.k ** 2 * (1.0 - w)

    def describe(self):
        return {"name": self.name, "kappa": self.k, "eps": self.eps}


def eps_star() -> float:
    e = np.exp(-1.5)
    return 2.0 * e / (1.0 + 2.0 * e)


def discrete_convexity_margin(profile: Profile, h: float, smax: float = None, n: int = 200001):
    # min over sigma of phi'' + h tanh(h sigma / 2) phi': the face function
    # (a + b)/2 phi(|log a - log b| / h) is convex iff this is >= 0.
    if smax is None:
        smax = 50.0 / h
    sig = np.linspace(1e-9, smax, n)
    val = profile.d2phi(sig) + h * np.tanh(h * sig / 2.0) * profile.dphi(sig)
    i = int(np.argmin(val))
    return float(val[i]), float(sig[i])
