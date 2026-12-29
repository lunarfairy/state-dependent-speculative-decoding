/* Step-level simulator of a continuous-batching decode server with speculative decoding.
 *
 * Each step: the batch holds the (at most B) earliest unfinished arrivals (FCFS admission).
 * The policy chooses a draft length k_j for each class j present.  Step time is
 *   tau = a + d * max_j k_j + sum_{i in batch} [ b_i + v_i * k_{c(i)} ],
 *   b_i = beta + kap * C_i(t),   v_i = beta + dc + kapd * C_i(t) + nu,
 * where C_i(t) = prompt length + tokens generated so far (or the prompt length alone when
 * fixed_cache = 1, so that per-request costs stay constant).  Request i then gains 1 + A_i tokens,
 * where A_i counts leading successes in k Bernoulli(alpha_{c(i)}) trials, capped by its remaining
 * output.  Requests finish at the end of the step in which they reach their output length;
 * arrivals during a step join at the next step boundary.
 *
 * Policies use the acceptance rates palpha_j (the effective rates alpha_j (1 - 1/L_j) of the paper)
 * and the current batch: n_j requests of class j, with summed costs Bsum_j and Vsum_j.
 * Policy types:
 *   0  static: k_j = static_k[j]
 *   1  weighted throughput with fixed weights w_j: maximise sum_j n_j w_j E(k_j) / tau over {0..K}^J
 *   2  common depth: one k for every class present, maximising sum_j n_j E(k, palpha_j) / tau
 *   3  time-per-token weights: w_j = min_k [a + d k + M (bbar_j + vbar_j k)] / [M E(k, palpha_j)],
 *      M = batch size, bbar_j = Bsum_j / n_j, vbar_j = Vsum_j / n_j; then as type 1
 *   4  work weights: w_j = min_k (bbar_j + vbar_j k) / E(k, palpha_j); then as type 1
 * Compile: gcc -O2 -ffp-contract=off -shared -fPIC -o libsim.so sim.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next_u64(void) {
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return result;
}
static inline double unif(void) { return (next_u64() >> 11) * 0x1.0p-53; }
static void seed_rng(uint64_t x) {
    for (int i = 0; i < 4; i++) { /* splitmix64 */
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
}

#define MAXJ 4
#define MAXK 16

static double Ek(int k, double al) { return (1.0 - pow(al, k + 1)) / (1.0 - al); }

/* brute force over {0..K}^J of sum_j n_j w_j E_j(k_j) / tau */
static void maximise_weighted(int J, int K, const int *nj, const double *w, double Etab[MAXJ][MAXK + 1],
                              double a, double d, const double *Bj, const double *Vj, int *kj)
{
    int tot = 1; for (int j = 0; j < J; j++) tot *= (K + 1);
    double best = -1.0; int bestc = 0;
    for (int code = 0; code < tot; code++) {
        int c2 = code, kk[MAXJ], m = 0, skip = 0;
        for (int j = 0; j < J; j++) { kk[j] = c2 % (K + 1); c2 /= (K + 1);
            if (nj[j] == 0 && kk[j] != 0) skip = 1;
            if (nj[j] > 0 && kk[j] > m) m = kk[j]; }
        if (skip) continue;
        double num = 0.0, den = a + d * m;
        for (int j = 0; j < J; j++) { num += nj[j] * w[j] * Etab[j][kk[j]]; den += Bj[j] + Vj[j] * kk[j]; }
        double r = num / den;
        if (r > best * (1.0 + 1e-12)) { best = r; bestc = code; }
    }
    int c2 = bestc; for (int j = 0; j < J; j++) { kj[j] = c2 % (K + 1); c2 /= (K + 1); }
}

int simulate(int N, const double *arr, const int *S, const int *cls, const double *ctx,
             int J, const double *alpha,
             double a, double d, double beta, double kap, double kapd, double dc, double nu,
             int B, int K,
             int ptype, const int *static_k, const double *w, const double *palpha,
             int fixed_cache,
             unsigned long long seed,
             double *out_T, double *out_stats)
{
    seed_rng(seed);
    int *active = (int *)malloc(sizeof(int) * (B + 1));
    double *g = (double *)calloc(N, sizeof(double));
    int nact = 0, next = 0, done = 0;
    double t = 0.0, area_batch = 0.0, steps = 0.0, tok_spec = 0.0, tok_all = 0.0;
    double Etab[MAXJ][MAXK + 1];
    for (int j = 0; j < J; j++) for (int k = 0; k <= K; k++) Etab[j][k] = Ek(k, palpha[j]);

    while (done < N) {
        if (nact == 0 && next < N && arr[next] > t) t = arr[next];
        while (next < N && arr[next] <= t && nact < B) active[nact++] = next++;
        int nj[MAXJ] = {0};
        double Bj[MAXJ] = {0}, Vj[MAXJ] = {0};
        for (int q = 0; q < nact; q++) {
            int i = active[q], c = cls[i];
            double kv = fixed_cache ? ctx[i] : ctx[i] + g[i];
            nj[c]++;
            Bj[c] += beta + kap * kv;
            Vj[c] += beta + dc + kapd * kv + nu;
        }
        int kj[MAXJ] = {0};
        if (ptype == 0) {
            for (int j = 0; j < J; j++) kj[j] = nj[j] > 0 ? static_k[j] : 0;
        } else if (ptype == 1) {
            maximise_weighted(J, K, nj, w, Etab, a, d, Bj, Vj, kj);
        } else if (ptype == 2) {
            double Bs = 0, Vs = 0;
            for (int j = 0; j < J; j++) { Bs += Bj[j]; Vs += Vj[j]; }
            double best = -1.0; int bk = 0;
            for (int k = 0; k <= K; k++) {
                double num = 0.0;
                for (int j = 0; j < J; j++) num += nj[j] * Etab[j][k];
                double r = num / (a + d * k + Bs + Vs * k);
                if (r > best * (1.0 + 1e-12)) { best = r; bk = k; }
            }
            for (int j = 0; j < J; j++) kj[j] = nj[j] > 0 ? bk : 0;
        } else {
            double wt[MAXJ];
            double M = (double)(nact > 0 ? nact : 1);
            for (int j = 0; j < J; j++) {
                wt[j] = 1.0;
                if (nj[j] == 0) continue;
                double bb = Bj[j] / nj[j], vb = Vj[j] / nj[j], best = INFINITY;
                for (int k = 0; k <= K; k++) {
                    double c3 = (ptype == 3) ? (a + d * k + M * (bb + vb * k)) / (M * Etab[j][k])
                                             : (bb + vb * k) / Etab[j][k];
                    if (c3 < best) best = c3;
                }
                wt[j] = best;
            }
            maximise_weighted(J, K, nj, wt, Etab, a, d, Bj, Vj, kj);
        }
        int m = 0; double tau = a;
        for (int j = 0; j < J; j++) { if (nj[j] > 0 && kj[j] > m) m = kj[j]; tau += Bj[j] + Vj[j] * kj[j]; }
        tau += d * m;
        double tend = t + tau;
        area_batch += nact * tau; steps += 1.0;
        for (int q = 0; q < nact; ) {
            int i = active[q], c = cls[i], k = kj[c], A = 0;
            while (A < k && unif() < alpha[c]) A++;
            double gain = A + 1.0, rem = S[i] - g[i];
            if (gain > rem) gain = rem;
            g[i] += gain; tok_all += gain; if (k > 0) tok_spec += gain;
            if (g[i] >= S[i]) {
                out_T[i] = tend - arr[i]; done++;
                active[q] = active[--nact];   /* swap-remove */
            } else q++;
        }
        t = tend;
    }
    out_stats[0] = area_batch / t;  /* time-average batch size */
    out_stats[1] = steps;
    out_stats[2] = t;
    out_stats[3] = tok_spec / tok_all; /* share of tokens generated in speculative steps */
    free(active); free(g);
    return 0;
}
