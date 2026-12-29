"""Two-class speculation control as an average-cost CTMC on a truncated grid.

State n = (n1, n2): requests of each class in the system.  With a batch cap B, when n1 + n2 > B the
batch holds m_j = B n_j / (n1 + n2) requests of class j (random-order admission, replaced by its mean
composition); otherwise m = n.  Action (k1, k2) in {0..K}^2; a class with no request present does not
speculate and does not enter the shared draft depth.
Departure rate of class j:  m_j E_{k_j}(alpha_j) / (L_j tau(m, k)),
tau(m, k) = a + d * max_{j: n_j > 0} k_j + sum_j m_j (b_j + v_j k_j).
alpha_j is the effective acceptance alpha_j (1 - 1/L_j) of Lemma 1 (end-of-sequence truncation).
Arrivals are Poisson(lam_j) and blocked at the grid boundary.  Cost rate n1 + n2.

Numerics.  Stationary distributions and relative values are computed with the reference equation at a
state of maximal stationary probability (not at the empty state, whose probability can be below 1e-30);
every evaluation reports the Poisson-equation residual on all rows, and the Bellman operator gives
finite-grid bounds  min_s B_h(s) <= g* <= max_s B_h(s),  B_h(s) = c(s) + min_k (Q_k h)(s).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def Ek(k, al):
    return (1.0 - al ** (np.asarray(k, float) + 1.0)) / (1.0 - al)


class TwoClass:
    def __init__(self, lam, L, alpha, a, d, b, v, K, N1, N2, B=None):
        self.lam = np.asarray(lam, float); self.L = np.asarray(L, float)
        self.alpha = np.asarray(alpha, float); self.a, self.d = float(a), float(d)
        self.b = np.asarray(b, float); self.v = np.asarray(v, float)
        self.K, self.N1, self.N2, self.B = int(K), int(N1), int(N2), B
        n1, n2 = np.meshgrid(np.arange(N1 + 1), np.arange(N2 + 1), indexing="ij")
        self.n1, self.n2 = n1.ravel().astype(float), n2.ravel().astype(float)
        self.S = self.n1.size; self.N2p = N2 + 1
        N = self.n1 + self.n2
        if B is not None:
            scale = np.where(N > B, B / np.maximum(N, 1.0), 1.0)
        else:
            scale = np.ones(self.S)
        self.m1, self.m2 = self.n1 * scale, self.n2 * scale
        self.M = self.m1 + self.m2                      # batch size
        self.actions = [(k1, k2) for k1 in range(K + 1) for k2 in range(K + 1)]
        self.A = len(self.actions)
        self.E = np.array([Ek(np.arange(K + 1), self.alpha[j]) for j in range(2)])
        self._tables()
        s = np.arange(self.S)
        self.up1 = self.n1 < N1; self.up2 = self.n2 < N2
        self.dn1 = self.n1 > 0; self.dn2 = self.n2 > 0
        self.s_up1 = np.where(self.up1, s + self.N2p, s); self.s_up2 = np.where(self.up2, s + 1, s)
        self.s_dn1 = np.where(self.dn1, s - self.N2p, s); self.s_dn2 = np.where(self.dn2, s - 1, s)
        self.c = self.n1 + self.n2
        self.mixed = self.dn1 & self.dn2

    # ------------------------------------------------------------------ rate tables
    def _tables(self):
        A, S = self.A, self.S
        self.TAU = np.empty((A, S)); self.MU1 = np.empty((A, S)); self.MU2 = np.empty((A, S))
        self.valid = np.ones((A, S), bool)
        for ai, (k1, k2) in enumerate(self.actions):
            k1v = np.where(self.n1 > 0, k1, 0); k2v = np.where(self.n2 > 0, k2, 0)
            m = np.maximum(k1v, k2v)
            tau = (self.a + self.d * m + self.m1 * (self.b[0] + self.v[0] * k1v)
                   + self.m2 * (self.b[1] + self.v[1] * k2v))
            self.TAU[ai] = tau
            self.MU1[ai] = self.m1 * self.E[0][k1v] / (self.L[0] * tau)
            self.MU2[ai] = self.m2 * self.E[1][k2v] / (self.L[1] * tau)
            self.valid[ai] = ~(((self.n1 == 0) & (k1 > 0)) | ((self.n2 == 0) & (k2 > 0)))
        # common-depth actions: every present class uses the same depth k (absent classes use 0)
        self.common_mask = np.zeros((A, S), bool)
        for k in range(self.K + 1):
            idx = np.array([self.actions.index((k if n1 > 0 else 0, k if n2 > 0 else 0))
                            for n1, n2 in [(1, 1), (0, 1), (1, 0), (0, 0)]])
            sel = np.where(self.n1 > 0, np.where(self.n2 > 0, idx[0], idx[2]), np.where(self.n2 > 0, idx[1], idx[3]))
            self.common_mask[sel, np.arange(S)] = True

    def generator(self, pol):
        s = np.arange(self.S)
        mu1 = self.MU1[pol, s]; mu2 = self.MU2[pol, s]
        rows = [s[self.up1], s[self.up2], s[self.dn1], s[self.dn2], s]
        cols = [self.s_up1[self.up1], self.s_up2[self.up2], self.s_dn1[self.dn1], self.s_dn2[self.dn2], s]
        out = self.lam[0] * self.up1 + self.lam[1] * self.up2 + mu1 * self.dn1 + mu2 * self.dn2
        vals = [np.full(self.up1.sum(), self.lam[0]), np.full(self.up2.sum(), self.lam[1]),
                mu1[self.dn1], mu2[self.dn2], -out]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.S, self.S))

    # ------------------------------------------------------------------ evaluation
    def _stationary(self, Q, z):
        A = Q.T.tolil(); A[z, :] = np.ones(self.S)
        rhs = np.zeros(self.S); rhs[z] = 1.0
        return spla.spsolve(A.tocsc(), rhs)

    def evaluate(self, pol, bias=True):
        Q = self.generator(pol)
        pi = self._stationary(Q, 0)
        z = int(np.argmax(pi))
        pi = self._stationary(Q, z)                       # re-solve with a well-conditioned reference row
        pi_min = float(pi.min())
        pi = np.maximum(pi, 0.0); pi /= pi.sum()
        bal = float(np.abs(Q.T @ pi).max())
        g = float(pi @ self.c)
        h = None; res = None
        if bias:                                          # Q h = g - c with h(z) = 0, z = modal state
            A = Q.tolil(); A[z, :] = 0; A[z, z] = 1.0
            rhs = g - self.c; rhs[z] = 0.0
            h = spla.spsolve(A.tocsc(), rhs)
            res = float(np.abs(self.c + Q @ h - g).max())
        EN1, EN2 = float(pi @ self.n1), float(pi @ self.n2)
        adm1 = self.lam[0] * float(pi[self.up1].sum()); adm2 = self.lam[1] * float(pi[self.up2].sum())
        edge = float(pi[(self.n1 == self.N1) | (self.n2 == self.N2)].sum())
        return dict(g=g, EN1=EN1, EN2=EN2, ET=g / (adm1 + adm2), ET1=EN1 / adm1, ET2=EN2 / adm2,
                    ET_offered=g / self.lam.sum(), edge_mass=edge, h=h, pi=pi, ref=z, residual=res,
                    pi_min_raw=pi_min, balance_residual=bal, pol=pol)

    # ------------------------------------------------------------------ improvement
    def action_values(self, h):
        """(A, S) array of the action-dependent part of (Q_k h)(s): mu1 (h(s-e1)-h(s)) + mu2 (h(s-e2)-h(s))."""
        d1 = h[self.s_dn1] - h; d2 = h[self.s_dn2] - h
        vals = self.MU1 * d1[None, :] + self.MU2 * d2[None, :]
        vals[~self.valid] = np.inf
        return vals

    def bellman_bounds(self, h):
        arr = self.lam[0] * (h[self.s_up1] - h) + self.lam[1] * (h[self.s_up2] - h)
        Bh = self.c + arr + self.action_values(h).min(axis=0)
        return float(Bh.min()), float(Bh.max())

    def improve(self, h, pol, mask=None, tol=1e-9):
        vals = self.action_values(h)
        if mask is not None:
            vals[~mask] = np.inf
        s = np.arange(self.S)
        cur = vals[pol, s]
        newpol = vals.argmin(axis=0)
        scale = np.abs(self.MU1[pol, s] * (h[self.s_dn1] - h)) + np.abs(self.MU2[pol, s] * (h[self.s_dn2] - h)) + 1.0
        keep = vals[newpol, s] >= cur - tol * scale
        newpol[keep] = pol[keep]
        return newpol

    def policy_iteration(self, pol0, maxit=100, mask=None, tol=1e-9):
        pol = pol0.copy(); hist = []
        for it in range(maxit):
            ev = self.evaluate(pol); hist.append(ev["g"])
            new = self.improve(ev["h"], pol, mask=mask, tol=tol)
            if np.array_equal(new, pol):
                ev["converged"] = True; ev["iters"] = it + 1
                ev["bounds"] = self.bellman_bounds(ev["h"]) if mask is None else None
                return pol, ev, hist
            pol = new
        ev = self.evaluate(pol); hist.append(ev["g"])          # matched policy and evaluation
        ev["converged"] = False; ev["iters"] = maxit
        ev["bounds"] = self.bellman_bounds(ev["h"]) if mask is None else None
        return pol, ev, hist

    # ------------------------------------------------------------------ index policies
    def weighted_policy(self, W, mask=None):
        """Per-state maximiser of sum_j m_j w_j E_{k_j}(alpha_j) / tau.  W: (2,) or (S, 2) weights."""
        W = np.asarray(W, float)
        if W.ndim == 1:
            W = np.tile(W, (self.S, 1))
        num = np.empty((self.A, self.S))
        for ai, (k1, k2) in enumerate(self.actions):
            num[ai] = self.m1 * W[:, 0] * self.E[0][k1] + self.m2 * W[:, 1] * self.E[1][k2]
        vals = num / self.TAU
        vals[~self.valid] = -np.inf
        if mask is not None:
            vals[~mask] = -np.inf
        best = vals.max(axis=0)
        # smallest-depth action among ties (actions are ordered by k1, then k2)
        return np.argmax(vals >= best[None, :] * (1 - 1e-12) - 1e-300, axis=0)

    def static_policy(self, k1, k2):
        pol = np.full(self.S, self.actions.index((k1, k2)), int)
        bad = ~self.valid[pol, np.arange(self.S)]
        if bad.any():
            for s in np.flatnonzero(bad):
                kk = (k1 if self.n1[s] > 0 else 0, k2 if self.n2[s] > 0 else 0)
                pol[s] = self.actions.index(kk)
        return pol

    # ------------------------------------------------------------------ weights
    def w_token(self):
        return np.ones(2)

    def w_completion(self):
        return 1.0 / self.L

    def w_work(self):
        """b_j^eff = min_k (b_j + v_j k) / E_k(alpha_j): server time per useful token in a large batch."""
        ks = np.arange(self.K + 1)
        return np.array([np.min((self.b[j] + self.v[j] * ks) / self.E[j]) for j in range(2)])

    def w_tpt(self):
        """Time-per-token weights: c_j(M) = min_k [a + d k + M (b_j + v_j k)] / [M E_k(alpha_j)],
        M = current batch size (at least 1)."""
        ks = np.arange(self.K + 1)
        M = np.maximum(self.M, 1.0)[:, None]
        out = np.empty((self.S, 2))
        for j in range(2):
            t = (self.a + self.d * ks[None, :] + M * (self.b[j] + self.v[j] * ks[None, :])) / (M * self.E[j][None, :])
            out[:, j] = t.min(axis=1)
        return out

    def policies(self):
        """The index rules compared in the paper."""
        return {
            "token": self.weighted_policy(self.w_token()),
            "completion": self.weighted_policy(self.w_completion()),
            "work": self.weighted_policy(self.w_work()),
            "tpt": self.weighted_policy(self.w_tpt()),
            "common": self.weighted_policy(self.w_token(), mask=self.common_mask),
        }

    # ------------------------------------------------------------------ diagnostics
    def loss_decomposition(self, ev_p, ev_opt):
        """g_p - g* = sum_s pi_p(s) [c(s) + (Q_p h*)(s) - g*] (exact on the finite grid)."""
        Qp = self.generator(ev_p["pol"])
        D = self.c + Qp @ ev_opt["h"] - ev_opt["g"]
        return D * ev_p["pi"]

    def depth_stats(self, ev):
        pol, pi = ev["pol"], ev["pi"]
        k = np.array(self.actions)[pol]
        mix = self.mixed; pm = pi[mix].sum()
        unequal = float(pi[mix & (k[:, 0] != k[:, 1])].sum() / pm) if pm > 0 else np.nan
        return dict(p_mixed=float(pm), p_unequal_given_mixed=unequal,
                    mean_k1=float((pi * k[:, 0])[self.dn1].sum() / pi[self.dn1].sum()),
                    mean_k2=float((pi * k[:, 1])[self.dn2].sum() / pi[self.dn2].sum()))

    def marginal_ratio(self, ev, q=(0.05, 0.5, 0.95)):
        """Distribution, under ev's stationary law on mixed states, of
        [h(n)-h(n-e2)]/L2  /  [h(n)-h(n-e1)]/L1."""
        h, pi = ev["h"], ev["pi"]
        d1 = (h - h[self.s_dn1]) / self.L[0]; d2 = (h - h[self.s_dn2]) / self.L[1]
        mix = self.mixed & (d1 > 0)
        r = d2[mix] / d1[mix]; w = pi[mix] / pi[mix].sum()
        o = np.argsort(r); cw = np.cumsum(w[o])
        return [float(r[o][np.searchsorted(cw, x)]) for x in q]
