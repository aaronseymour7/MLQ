"""Ground-state filter polynomial of Dong, Lin, Tong, PRX Quantum 3, 040305 (2022), Eq. (11).

QSP variable: Hs = (H - E0)/(Emax - E0) in [0, 1], x = cos(((pi - 2 eta) Hs + eta)/2), eta = 0.1 (DLT Sec. IV).
The ground state maps to sigma_max = cos(eta/2); the first excited state (gap Delta in Hs units) to sigma_-.
F is the even Chebyshev polynomial of degree d minimising t with
    |F(x) - c| <= t on [sigma_+, sigma_max],  |F(x)| <= t on [sigma_min, sigma_-],  |F(x)| <= c on [0, 1],
c = 0.999, threshold mu mid-gap. It is a linear program in the even Chebyshev coefficients (scipy HiGHS).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog

ETA, CC = 0.1, 0.999


def sigmas(gap_scaled, eta=ETA):
    """(sigma_min, sigma_-, sigma_+, sigma_max) for a gap Delta/W."""
    c1 = np.pi - 2 * eta
    mu, Dl = eta + c1 * gap_scaled / 2, c1 * gap_scaled
    return [np.cos(a / 2) for a in (np.pi - eta, mu + Dl / 2, mu - Dl / 2, eta)]


def x_of(hs, eta=ETA):
    return np.cos(((np.pi - 2 * eta) * np.asarray(hs) + eta) / 2)


def minmax(d, smin, sm, sp, smax, c=CC, M=2000):
    """Eq. (11). Returns (even Chebyshev coefficients [c_0, c_2, ..., c_d], min-max error t)."""
    x = np.unique(np.r_[np.sort(np.cos(np.arange(M) * np.pi / (2 * (M - 1)))), smin, sm, sp, smax])
    A = np.stack([C.chebval(x, np.eye(2 * j + 1)[2 * j]) for j in range(d // 2 + 1)], axis=1)
    n = A.shape[1]
    rows, b = [], []
    for Aj, xi in zip(A, x):
        if sp <= xi <= smax:
            rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [c, -c]
        if smin <= xi <= sm:
            rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [0, 0]
        rows += [np.r_[Aj, 0], np.r_[-Aj, 0]]; b += [c, c]
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(rows), b_ub=np.array(b), bounds=[(None, None)] * (n + 1),
                method="highs")
    assert r.status == 0, r.message
    return r.x[:n], r.x[n]


def F(coef, x):
    """Evaluate the even polynomial from its even Chebyshev coefficients."""
    full = np.zeros(2 * len(coef) - 1); full[::2] = coef
    return C.chebval(x, full)


def full_cheb(coef):
    """All Chebyshev coefficients [c_0, 0, c_2, 0, ..., c_d] (the form pyqsp and numpy take)."""
    full = np.zeros(2 * len(coef) - 1); full[::2] = coef
    return full
