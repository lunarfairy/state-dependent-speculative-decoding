"""Calibration shared by all experiments (times in milliseconds).

Cost model per decoding step (Section 6.1 of the paper):
  a     fixed target time per step (weights read once)            = 2 P_t / (BW * eta_m)
  d     fixed draft time per draft position                       = 2 P_d / (BW * eta_m)
  beta  target compute per verified token                         = 2 P_t / (FLOPS * eta_c)
  kap   target KV read per cached token per step                  = kv_t / (BW * eta_m)
  kapd  draft KV read per cached token per draft position         = kv_d / (BW * eta_m)
  dc    draft compute per draft token                             = 2 P_d / (FLOPS * eta_c)
  nu    verification overhead per draft position (baseline 0.05 ms)
Per request of class j:  b_j = beta + kap * Cbar_j,  v_j = beta + dc + kapd * Cbar_j + nu,
Cbar_j = step-weighted mean KV length (prompt + half the output) in the Azure 2023 trace.

Effective acceptance (Lemma 1 of the paper): with geometric output lengths of mean L, a request
that would gain 1 + min(A, k) tokens is truncated at its end, so its expected useful tokens per step
are E_k(alpha (1 - 1/L)) and it finishes with probability E_k(alpha (1 - 1/L)) / L.  All policies and
exact formulas use alpha_eff = alpha (1 - 1/L); simulators draw acceptances with alpha itself.

Load: rho = sum_j lam_j L_j (b_j + a/B), the offered work as a fraction of the no-speculation capacity
of a full batch of B requests (for one class, rho = lam / mu(B, 0)).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

P_T, P_D = 8.03e9, 1.24e9
KV_T = 2 * 32 * 8 * 128 * 2
KV_D = 2 * 16 * 8 * 64 * 2
BW, FLOPS = 3.35e12, 989e12
ETA_M, ETA_C = 0.8, 0.5


def costs(nu=0.05):
    ms = 1e3
    return dict(a=2 * P_T / (BW * ETA_M) * ms, d=2 * P_D / (BW * ETA_M) * ms,
                beta=2 * P_T / (FLOPS * ETA_C) * ms, kap=KV_T / (BW * ETA_M) * ms,
                kapd=KV_D / (BW * ETA_M) * ms, dc=2 * P_D / (FLOPS * ETA_C) * ms, nu=nu)


# Acceptance rates: conversation 0.71 (Leviathan et al. 2023, Table 3, LaMDA 137B / 2B draft);
# code 0.85 (inverted from Chen et al. 2023, Table 1, HumanEval, K = 4; see derive_alpha_code()).
ALPHA = {"code": 0.85, "conv": 0.71}
B_CAP, K_MAX = 256, 6


def E(k, al):
    return (1 - al ** (k + 1)) / (1 - al)


def alpha_eff(alpha, L):
    """Effective acceptance alpha (1 - 1/L) for geometric output lengths with mean L."""
    return np.asarray(alpha, float) * (1.0 - 1.0 / np.asarray(L, float))


def cbar(S, C):
    """Step-weighted mean KV length (prompt + half the output) of a set of requests."""
    S = np.asarray(S, float); C = np.asarray(C, float)
    return float(np.sum(S * (C + S / 2)) / np.sum(S))


def class_costs(c, Cb):
    """Per-request step costs (b, v) at mean KV length Cb."""
    return c["beta"] + c["kap"] * Cb, c["beta"] + c["dc"] + c["kapd"] * Cb + c["nu"]


def derive_alpha(speedup, K=4, t_draft=1.8, t_target=14.1):
    """Invert speedup = E_K(alpha) * t_target / (t_target + K t_draft) (scoring time held fixed)."""
    from scipy.optimize import brentq
    tgt = speedup * (t_target + K * t_draft) / t_target
    return brentq(lambda x: E(K, x) - tgt, 1e-6, 1 - 1e-9)


def load_trace(kind):
    f = {"code": "AzureLLMInferenceTrace_code.csv", "conv": "AzureLLMInferenceTrace_conv.csv"}[kind]
    d = pd.read_csv(os.path.join(DATA, f))
    t = pd.to_datetime(d.TIMESTAMP)
    d["t_s"] = (t - t.min()).dt.total_seconds()
    d["abs_s"] = (t - pd.Timestamp("2023-11-16")).dt.total_seconds()
    return d


def class_params(nu=0.05):
    c = costs(nu)
    out = {}
    for kind in ("code", "conv"):
        d = load_trace(kind)
        S = d.GeneratedTokens.values.astype(float); C = d.ContextTokens.values.astype(float)
        Cb = cbar(S, C)
        b, v = class_costs(c, Cb)
        L = S.mean()
        out[kind] = dict(L=L, Cbar=Cb, b=b, v=v, alpha=ALPHA[kind], alpha_eff=float(alpha_eff(ALPHA[kind], L)),
                         rate_per_s=len(d) / d.t_s.max(), n=len(d))
    return c, out
