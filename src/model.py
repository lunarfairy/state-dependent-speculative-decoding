"""Core formulas for 'Who gets to speculate?': a birth-death model of speculative
decoding under batching.

Notation (single class):
  step time      tau(n,k) = a + d*k + n*(b + v*k)
  tokens/request E_k(alpha) = (1 - alpha**(k+1)) / (1 - alpha)
  completion rate mu(n,k) = n * E_k(alpha) / (L * tau(n,k))
Multi-class: tau(n,k) = a + d*max{k_j : n_j > 0} + sum_j n_j (b_j + v_j k_j).
All times in milliseconds.
"""
import itertools
import numpy as np


def E(k, alpha):
    """Expected tokens generated per step with draft length k (Leviathan et al. 2023, Eq. 1)."""
    k = np.asarray(k, dtype=float)
    return (1.0 - alpha ** (k + 1.0)) / (1.0 - alpha)


# ---------------------------------------------------------------- single class
def tau1(n, k, a, d, b, v):
    return a + d * k + n * (b + v * k)


def mu1(n, k, a, d, b, v, alpha, L):
    return n * E(k, alpha) / (L * tau1(n, k, a, d, b, v))


def kstar_argmax(n, K, a, d, b, v, alpha):
    """Smallest maximiser of mu(n, k) over k = 0..K (brute force)."""
    ks = np.arange(K + 1)
    r = E(ks, alpha) / tau1(n, ks, a, d, b, v)
    return int(np.flatnonzero(r >= r.max() * (1 - 1e-12))[0])


def kstar_marginal(n, K, a, d, b, v, alpha, L=1.0):
    """Theorem 2(a): k*(n) = #{i <= K : alpha**i > theta*(n) L (v + d/n)}, theta* = max_k mu(n,k)."""
    ks = np.arange(K + 1)
    theta = np.max(mu1(n, ks, a, d, b, v, alpha, L))
    thr = theta * L * (v + d / n)
    return int(np.sum(alpha ** np.arange(1, K + 1) > thr * (1 + 1e-12)))


def regime(a, d, b, v, alpha):
    """Theorem 2(b): speculation (k>=1) beats AR at batch n iff U > n D."""
    U = alpha * a - d
    D = v - alpha * b
    if D > 0:
        return U, D, ("speculate iff n < U/D" if U > 0 else "never speculate"), (U / D if U > 0 else 0.0)
    if D < 0:
        return U, D, ("always speculate" if U > 0 else "speculate iff n > U/D"), (np.inf if U > 0 else U / D)
    return U, D, ("always speculate" if U > 0 else "never speculate"), (np.inf if U > 0 else 0.0)


def static_moments(lam, k, a, d, b, v, alpha, L):
    """Proposition 1: static policy k gives N ~ NegBin(r = 1 + a_k/b_k, rho_k).
    Returns (rho_k, E[N], E[T]); E[T] = (L/E_k)(a_k + b_k)/(1 - rho_k)."""
    Ek = float(E(k, alpha))
    ak, bk = a + d * k, b + v * k
    rho = lam * L * bk / Ek
    if rho >= 1:
        return rho, np.inf, np.inf
    EN = (1 + ak / bk) * rho / (1 - rho)
    return rho, EN, EN / lam


def bd_moments(lam, mu_of_n, nmax, B=None, tail_mu=None):
    """Stationary mean of a birth-death chain with birth rate lam and death rates mu_of_n(n), n>=1.
    If B is given, death rates are constant (= tail_mu) for n >= B and the geometric tail is summed exactly."""
    if B is None:
        n = np.arange(1, nmax + 1)
        logw = np.concatenate([[0.0], np.cumsum(np.log(lam) - np.log(mu_of_n(n)))])
        w = np.exp(logw - logw.max())
        p = w / w.sum()
        EN = float(np.sum(np.arange(nmax + 1) * p))
        return EN, EN / lam, p
    n = np.arange(1, B + 1)
    logw = np.concatenate([[0.0], np.cumsum(np.log(lam) - np.log(mu_of_n(n)))])
    r = lam / tail_mu
    if r >= 1:
        return np.inf, np.inf, None
    m = logw.max()
    w = np.exp(logw - m)                       # n = 0..B
    wB = w[-1]
    tail_mass = wB * r / (1 - r)               # n = B+1, ...
    tail_n = wB * (B * r / (1 - r) + r / (1 - r) ** 2)
    Z = w.sum() + tail_mass
    EN = float((np.sum(np.arange(B + 1) * w) + tail_n) / Z)
    return EN, EN / lam, w / Z


# ---------------------------------------------------------------- multi-class
def tau_mc(nvec, kvec, a, d, b, v):
    nvec = np.asarray(nvec, float); kvec = np.asarray(kvec, float)
    present = nvec > 0
    m = kvec[present].max() if present.any() else 0.0
    return a + d * m + np.sum(nvec * (b + v * kvec))


def rate_mc(nvec, kvec, a, d, b, v, alpha, w):
    """Weighted throughput sum_j n_j w_j E_{k_j}(alpha_j) / tau. w_j = 1/L_j gives the completion rate,
    w_j = 1 gives token goodput."""
    nvec = np.asarray(nvec, float)
    num = sum(nvec[j] * w[j] * float(E(kvec[j], alpha[j])) for j in range(len(nvec)))
    return num / tau_mc(nvec, kvec, a, d, b, v)


def alloc_bruteforce(nvec, K, a, d, b, v, alpha, w):
    J = len(nvec)
    best, bk = -1.0, None
    for kv in itertools.product(range(K + 1), repeat=J):
        kv = tuple(0 if nvec[j] == 0 else kv[j] for j in range(J))
        r = rate_mc(nvec, kv, a, d, b, v, alpha, w)
        if r > best * (1 + 1e-12):
            best, bk = r, kv
    return bk, best


def alloc_index(nvec, K, a, d, b, v, alpha, w):
    """Theorem 3: for each depth cap m, class j uses k_j(m, theta) = min(m, #{i: w_j alpha_j^i > theta v_j});
    theta is found by Dinkelbach iteration for each m; the best m is kept."""
    J = len(nvec)
    nvec = np.asarray(nvec, float)

    def ratio_m(kv, m):  # subproblem objective: draft depth charged at the cap m
        num = sum(nvec[j] * w[j] * float(E(kv[j], alpha[j])) for j in range(J))
        return num / (a + d * m + np.sum(nvec * (np.asarray(b) + np.asarray(v) * np.asarray(kv, float))))

    best, bk = -1.0, None
    for m in range(K + 1):
        kv = [0] * J
        theta = ratio_m(kv, m)
        for _ in range(200):  # Dinkelbach iteration for the depth-capped subproblem
            kv = [0 if nvec[j] == 0 else
                  int(np.sum(w[j] * alpha[j] ** np.arange(1, m + 1) > theta * v[j] * (1 + 1e-12)))
                  for j in range(J)]
            new = ratio_m(kv, m)
            if new <= theta * (1 + 1e-13):
                break
            theta = new
        r = rate_mc(nvec, kv, a, d, b, v, alpha, w)  # realised depth max(kv) <= m costs no more
        if r > best * (1 + 1e-12):
            best, bk = r, tuple(kv)
    return bk, best
