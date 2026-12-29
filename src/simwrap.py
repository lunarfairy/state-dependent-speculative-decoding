"""ctypes wrapper around libsim.so (see sim.c)."""
import ctypes as ct
import os
import numpy as np

_lib = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsim.so"))
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.simulate.argtypes = [ct.c_int, _dp, _ip, _ip, _dp, ct.c_int, _dp,
                          ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_double,
                          ct.c_int, ct.c_int, ct.c_int, _ip, _dp, _dp, ct.c_int, ct.c_ulonglong, _dp, _dp]
_lib.simulate.restype = ct.c_int

POLICY = {"static": 0, "weighted": 1, "common": 2, "tpt": 3, "work": 4}


def run(arr, S, cls, ctx, alpha, cost, B, K, policy, static_k=None, w=None, palpha=None,
        fixed_cache=False, seed=1):
    """arr: arrival times (ms, sorted); S: output tokens; cls: class ids; ctx: prompt tokens.
    alpha: acceptance probabilities used to draw accepted tokens; palpha: rates used by the policy
    (default: the effective rates alpha (1 - 1/L) must be passed explicitly by the caller).
    cost: dict with a, d, beta, kap, kapd, dc, nu (ms). Returns (response times, stats)."""
    N = len(arr); J = len(alpha)
    arr = np.ascontiguousarray(arr, np.float64); S = np.ascontiguousarray(S, np.int32)
    cls = np.ascontiguousarray(cls, np.int32); ctx = np.ascontiguousarray(ctx, np.float64)
    alpha = np.ascontiguousarray(alpha, np.float64)
    sk = np.ascontiguousarray(static_k if static_k is not None else [0] * J, np.int32)
    w = np.ascontiguousarray(w if w is not None else [1.0] * J, np.float64)
    pa = np.ascontiguousarray(palpha if palpha is not None else alpha, np.float64)
    T = np.zeros(N); st = np.zeros(4)
    _lib.simulate(N, arr, S, cls, ctx, J, alpha, cost["a"], cost["d"], cost["beta"], cost["kap"],
                  cost["kapd"], cost["dc"], cost["nu"], int(B), int(K), POLICY[policy], sk, w, pa,
                  int(bool(fixed_cache)), int(seed), T, st)
    return T, dict(mean_batch=st[0], steps=st[1], horizon=st[2], spec_token_share=st[3])
