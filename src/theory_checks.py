"""Numerical checks of Proposition 1 and Theorems 2-3 on random instances (reported in Section EC.2)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

rng = np.random.default_rng(1)
bad_marg = bad_reg = mono_viol = mono_chk = inc_viol = inc_chk = 0
for _ in range(4000):
    a = rng.uniform(1, 10); d = a * rng.uniform(0, 0.6); b = rng.uniform(0.005, 0.3); v = rng.uniform(0.005, 0.3)
    al = rng.uniform(0.3, 0.97); K = int(rng.integers(1, 10))
    ks = [M.kstar_argmax(n, K, a, d, b, v, al) for n in range(1, 801)]
    km = [M.kstar_marginal(n, K, a, d, b, v, al) for n in range(1, 801)]
    bad_marg += sum(x != y for x, y in zip(ks, km))
    U, D, _, _ = M.regime(a, d, b, v, al)
    for n, k in zip(range(1, 801), ks):
        if abs(U - n * D) > 1e-9 * max(1, abs(U)):
            bad_reg += ((k >= 1) != (U > n * D))
    dk = np.diff(ks)
    if d * b <= a * v:
        mono_chk += 1; mono_viol += np.any(dk > 0)
    else:
        inc_chk += 1; inc_viol += np.any(dk < 0)
print(f"Theorem 2(a) mismatches: {bad_marg}; 2(b) mismatches: {bad_reg}; "
      f"2(c) db<=av: {mono_viol}/{mono_chk} violations, db>av: {inc_viol}/{inc_chk} violations")

rng = np.random.default_rng(2)
errs = []
for _ in range(300):
    a = rng.uniform(1, 10); d = a * rng.uniform(0, .5); b = rng.uniform(.01, .3); v = rng.uniform(.01, .3)
    al = rng.uniform(.4, .95); L = rng.uniform(10, 300); k = int(rng.integers(0, 6))
    Ek = float(M.E(k, al)); bk = b + v * k; lam = rng.uniform(.05, .97) * Ek / (L * bk)
    _, EN, _ = M.static_moments(lam, k, a, d, b, v, al, L)
    EN2, _, _ = M.bd_moments(lam, lambda n: M.mu1(n, k, a, d, b, v, al, L), nmax=200000)
    errs.append(abs(EN - EN2) / EN)
print("Proposition 1 max relative error:", max(errs))

for wname in ["completion", "token"]:
    rng = np.random.default_rng(3)
    mism = viol_ord = viol_mono = chk_mono = 0
    for _ in range(3000):
        J = int(rng.integers(2, 4)); K = int(rng.integers(1, 8)); a = rng.uniform(1, 10); d = a * rng.uniform(0, .4)
        b = rng.uniform(.01, .3, J); v = rng.uniform(.01, .3, J); al = rng.uniform(.3, .95, J); L = rng.uniform(5, 300, J)
        nvec = rng.integers(0, 200, J)
        if nvec.sum() == 0:
            continue
        w = 1 / L if wname == "completion" else np.ones(J)
        _, r1 = M.alloc_bruteforce(nvec, K, a, d, b, v, al, w); _, r2 = M.alloc_index(nvec, K, a, d, b, v, al, w)
        mism += abs(r1 - r2) > 1e-10 * r1
        # (a) ordering for two classes
        al2 = np.sort(rng.uniform(.3, .95, 2))[::-1]; v2 = np.sort(rng.uniform(.01, .3, 2)); L2 = np.sort(rng.uniform(5, 300, 2))
        w2 = 1 / L2 if wname == "completion" else np.ones(2)
        if wname == "completion":
            v2 = np.array([v2[0], v2[0]])
        k, _ = M.alloc_index(rng.integers(1, 200, 2), K, a, d, rng.uniform(.01, .3, 2), v2, al2, w2)
        viol_ord += k[0] < k[1]
        # (c) congestion monotonicity with d = 0 under its condition
        b3 = rng.uniform(.01, .3, 2); v3 = rng.uniform(.01, .3, 2); al3 = rng.uniform(.3, .95, 2); L3 = rng.uniform(5, 300, 2)
        w3 = 1 / L3 if wname == "completion" else np.ones(2)
        n3 = rng.integers(0, 150, 2); j = int(rng.integers(0, 2))
        if n3.sum() == 0:
            continue
        k3, th = M.alloc_index(n3, K, a, 0.0, b3, v3, al3, w3)
        if th <= min(w3 / b3):
            n4 = n3.copy(); n4[j] += 1; k4, _ = M.alloc_index(n4, K, a, 0.0, b3, v3, al3, w3)
            chk_mono += 1; viol_mono += any(k4[i] > k3[i] for i in range(2) if n3[i] > 0)
    print(f"Theorem 3 ({wname} weights): index vs brute force mismatches {mism}; ordering violations {viol_ord}; "
          f"congestion violations {viol_mono}/{chk_mono}")


# ---------------------------------------------------------------- additional structural and stability checks
def beff(b, v, al, K):
    ks = np.arange(K + 1)
    return np.array([np.min((b[j] + v[j] * ks) / M.E(ks, al[j])) for j in range(len(b))])


# Theorem 3(c), sharpened condition theta <= min_i w_i / b_i^eff, for three weight choices
for wname in ["completion", "token", "work"]:
    rng = np.random.default_rng(5)
    chk = viol = always = 0
    for _ in range(3000):
        K = int(rng.integers(1, 8)); a = rng.uniform(1, 10)
        b3 = rng.uniform(.01, .3, 2); v3 = rng.uniform(.01, .3, 2); al3 = rng.uniform(.3, .95, 2); L3 = rng.uniform(5, 300, 2)
        be = beff(b3, v3, al3, K)
        w3 = {"completion": 1 / L3, "token": np.ones(2), "work": be}[wname]
        n3 = rng.integers(0, 150, 2); j = int(rng.integers(0, 2))
        if n3.sum() == 0:
            continue
        k3, th = M.alloc_index(n3, K, a, 0.0, b3, v3, al3, w3)
        if th <= min(w3 / be) * (1 + 1e-12):
            n4 = n3.copy(); n4[j] += 1; k4, _ = M.alloc_index(n4, K, a, 0.0, b3, v3, al3, w3)
            chk += 1; viol += any(k4[i] > k3[i] for i in range(2) if n3[i] > 0)
    print(f"Theorem 3(c) sharpened ({wname} weights): condition held in {chk} instances, violations {viol}")

# Exact end-of-sequence identity (Lemma 1): E min(R, G) = E_k(alpha (1-1/L)), P(R <= G) = E_k(.)/L
rng = np.random.default_rng(11); worst = 0.0
mean_errors, finish_errors, short_errors = [], [], []
for _ in range(40):
    al = rng.uniform(.3, .95); L = rng.uniform(2, 200); k = int(rng.integers(0, 7)); n = 400000
    A = np.minimum(rng.geometric(1 - al, n) - 1, k)          # leading successes, capped at k
    G = 1 + A; R = rng.geometric(1 / L, n)
    ae = al * (1 - 1 / L)
    e1 = abs(np.minimum(R, G).mean() / float(M.E(k, ae)) - 1); e2 = abs((R <= G).mean() / (float(M.E(k, ae)) / L) - 1)
    worst = max(worst, e1, e2 if L < 50 else 0)
    mean_errors.append(e1)
    finish_errors.append(e2)
    if L < 50:
        short_errors.append(e2)
print(f"Maximum relative Monte Carlo errors: mean gain {max(mean_errors):.4%} ({len(mean_errors)} cases), "
      f"completion {max(short_errors):.4%} ({len(short_errors)} cases with L < 50), "
      f"completion {max(finish_errors):.4%} ({len(finish_errors)} cases overall)")
print(f"Exact geometric truncation identity: largest relative Monte Carlo deviation (mean gain for all cases, completion probability only for L < 50) {worst:.4f} (400,000 draws each)")

# Theorem 2(b) at the cap: speculation raises capped capacity iff U > B D
rng = np.random.default_rng(13); mism = 0
for _ in range(4000):
    a = rng.uniform(1, 10); d = a * rng.uniform(0, .4); b = rng.uniform(.01, .3); v = rng.uniform(.01, .3)
    al = rng.uniform(.3, .95); K = int(rng.integers(1, 8)); Bc = int(rng.integers(8, 1024))
    U, D = al * a - d, v - al * b
    mism += (M.kstar_argmax(Bc, K, a, d, b, v, al) >= 1) != (U > Bc * D)
print(f"Capped capacity criterion U > B D: mismatches {mism} of 4000")

# Theorem 4(b): weighted throughput in work units under time-per-token weights tends to one
rng = np.random.default_rng(17); worst = 1.0
for _ in range(500):
    J = 2; K = int(rng.integers(1, 8)); a = rng.uniform(1, 10); d = a * rng.uniform(0, .4)
    b = rng.uniform(.01, .3, J); v = rng.uniform(.01, .3, J); al = rng.uniform(.3, .95, J)
    be = beff(b, v, al, K); f = rng.uniform(0.05, 0.95); Ntot = 20000
    nvec = np.array([round(f * Ntot), Ntot - round(f * Ntot)])
    ks = np.arange(K + 1)
    wt = np.array([np.min((a + d * ks + Ntot * (b[j] + v[j] * ks)) / (Ntot * M.E(ks, al[j]))) for j in range(J)])
    k, _ = M.alloc_index(nvec, K, a, d, b, v, al, wt)
    worst = min(worst, M.rate_mc(nvec, k, a, d, b, v, al, be))
print(f"Theorem 4(b): smallest work-weighted throughput under time-per-token weights at 20,000 requests: {worst:.5f}")

# Theorem 3(c) needs d = 0: with the calibrated fixed drafting cost, adding a request can deepen drafts
import config as CFG
c0, cp0 = CFG.class_params(0.05)
nm = ["code", "conv"]
Lc = np.array([cp0[n]["L"] for n in nm]); bc = np.array([cp0[n]["b"] for n in nm]); vc = np.array([cp0[n]["v"] for n in nm])
aec = CFG.alpha_eff(np.array([cp0[n]["alpha"] for n in nm]), Lc)
found = []
for n1 in range(0, 30):
    for n2 in range(0, 200):
        if n1 + n2 == 0:
            continue
        k0, _ = M.alloc_bruteforce(np.array([n1, n2]), CFG.K_MAX, c0["a"], c0["d"], bc, vc, aec, np.ones(2))
        for i in range(2):
            nn = np.array([n1, n2]); nn[i] += 1
            k1, _ = M.alloc_bruteforce(nn, CFG.K_MAX, c0["a"], c0["d"], bc, vc, aec, np.ones(2))
            if any(k1[j] > k0[j] for j in range(2) if (n1, n2)[j] > 0):
                found.append(((n1, n2), nm[i], tuple(int(x) for x in k0), tuple(int(x) for x in k1)))
print(f"Theorem 3(c) with the calibrated d > 0 (token weights, n_code < 30, n_conv < 200): "
      f"{len(found)} states where adding a request deepens a present class: {found}")
