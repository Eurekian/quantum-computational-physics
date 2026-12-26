// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

// SSE core for S=1/2 Heisenberg model (1D chain & 2D square, PBC).
// Conventions are frozen in model conventions.
//
// Operator string code: s=0 -> identity; s=2*b -> diagonal on bond b (1-based);
// s=2*b+1 -> off-diagonal on bond b.  s==1 is illegal.
// Legs of an operator at position p: 4p+0 = (site i, lower/ingoing),
// 4p+1 = (site j, lower), 4p+2 = (site i, upper/outgoing), 4p+3 = (site j, upper).
// Intra-vertex pairing: v <-> v xor 1.  Vertical links: X[v] for v in 4 legs,
// -1 means "no link" (legs of identity operators are never linked).
#include "sse_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>

namespace {

const double PI = 3.14159265358979323846;

struct Rng {
    uint64_t s[4];
    static uint64_t splitmix64(uint64_t &x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    void seed(uint64_t x) { for (int i = 0; i < 4; ++i) s[i] = splitmix64(x); }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {                       // xoshiro256**
        uint64_t r = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double u01() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

enum {
    MUT_NONE = 0,
    MUT_OMIT_NB4 = 1,        // analysis-side only
    MUT_INS_NO_NB = 2,
    MUT_SWAP_INS_REM = 3,
    MUT_NO_SPIN_UPDATE = 4,
    MUT_LEG0_NULL = 5,
    MUT_INTRA_BEFORE_LINK = 6,
    MUT_NO_LOOP = 7,
    MUT_CV_NO_MINUS_N = 8,   // analysis-side only
    MUT_BETA_AS_T = 9,
    MUT_INSERT_PARALLEL_OK = 10,
    MUT_CORR_NO_1_OVER_N = 11,
    MUT_CORR_NO_STAGGER = 12, // analysis-side only
    MUT_INS_LITERAL_BETA_NB = 13,
    MUT_INS_NO_HALF = 14
};
const int MUT_MAX = 14;

} // namespace

struct SSE {
    int N, nb;
    int *bi, *bj;
    double beta;
    int M;
    int mutant;
    int *op;            // operator string, size M
    int8_t *sig;        // spins (+-1), size N, rotated basis
    int n, n2, sweep_peak;
    int *X;             // links, size 4M
    int *state;         // loop traversal marks, size 4M
    int *first, *last;  // first/last leg index per site, size N
    Rng rng;
    int err;

    int nbin, nmeas_total, meas_idx, corr_stride, want_corr;
    double *bin;        // nbin * (4 + N): sum_n, sum_n2, sum_n3, corr_cnt, acc[N]
    int *nseries;       // size nmeas_total
    double *cosT, *sinT;// N*N phase tables

    int probe;
    int adjust_on;      // 0 = freeze M (used by the exact-enumeration test)
    long long *pia, *pna, *pra, *pda;  // size M+1
};

static char g_errmsg[512] = "";
const char *sse_last_error(void) { return g_errmsg; }
static void set_err(const char *m) {
    std::snprintf(g_errmsg, sizeof(g_errmsg), "%s", m);
}

extern "C" {

SSE *sse_create(int N, int nb, const int *bi, const int *bj, double beta,
                int M0, unsigned long long seed, int mutant) {
    if (N <= 0 || nb <= 0 || !bi || !bj) { set_err("bad lattice"); return nullptr; }
    if (!(beta > 0.0)) { set_err("beta must be > 0"); return nullptr; }
    if (M0 < 4) { set_err("M0 must be >= 4"); return nullptr; }
    if (mutant < 0 || mutant > MUT_MAX) { set_err("unknown mutant id (valid 0..14)"); return nullptr; }
    SSE *S = (SSE *)std::calloc(1, sizeof(SSE));
    if (!S) { set_err("oom"); return nullptr; }
    S->N = N; S->nb = nb; S->beta = beta; S->M = M0; S->mutant = mutant;
    S->bi = (int *)std::malloc(sizeof(int) * nb);
    S->bj = (int *)std::malloc(sizeof(int) * nb);
    S->op = (int *)std::malloc(sizeof(int) * S->M);
    S->sig = (int8_t *)std::malloc(N);
    S->X = (int *)std::malloc(sizeof(int) * 4 * S->M);
    S->state = (int *)std::malloc(sizeof(int) * 4 * S->M);
    S->first = (int *)std::malloc(sizeof(int) * N);
    S->last = (int *)std::malloc(sizeof(int) * N);
    if (!S->bi || !S->bj || !S->op || !S->sig || !S->X || !S->state || !S->first || !S->last) {
        set_err("oom"); return nullptr;
    }
    std::memcpy(S->bi, bi, sizeof(int) * nb);
    std::memcpy(S->bj, bj, sizeof(int) * nb);
    for (int b = 0; b < nb; ++b) {
        if (S->bi[b] < 0 || S->bi[b] >= N || S->bj[b] < 0 || S->bj[b] >= N) {
            set_err("bond index out of range"); return nullptr;
        }
    }
    std::memset(S->op, 0, sizeof(int) * S->M);
    S->n = 0; S->n2 = 0; S->err = 0;
    S->rng.seed(seed);
    for (int i = 0; i < N; ++i)
        S->sig[i] = (S->rng.u01() < 0.5) ? (int8_t)-1 : (int8_t)1;
    S->nbin = 0; S->nmeas_total = 0; S->meas_idx = 0;
    S->corr_stride = 1; S->want_corr = 0; S->bin = nullptr; S->nseries = nullptr;
    S->cosT = S->sinT = nullptr;
    S->probe = 0; S->adjust_on = 1;
    S->pia = S->pna = S->pra = S->pda = nullptr;
    return S;
}

void sse_free(SSE *S) {
    if (!S) return;
    std::free(S->bi); std::free(S->bj); std::free(S->op); std::free(S->sig);
    std::free(S->X); std::free(S->state); std::free(S->first); std::free(S->last);
    std::free(S->bin); std::free(S->nseries); std::free(S->cosT); std::free(S->sinT);
    std::free(S->pia); std::free(S->pna); std::free(S->pra); std::free(S->pda);
    std::free(S);
}

int sse_n(SSE *S) { return S->n; }
int sse_sweep_peak(SSE *S) { return S->sweep_peak; }
int sse_n2(SSE *S) { return S->n2; }
int sse_M(SSE *S) { return S->M; }
int sse_get_err(SSE *S) { return S->err; }

// ---- one diagonal sweep -------------------------
static void diagonal_update(SSE *S) {
    const double beta = (S->mutant == MUT_BETA_AS_T) ? (1.0 / S->beta) : S->beta;
    const int nb = S->nb;
    S->sweep_peak = S->n;
    for (int p = 0; p < S->M; ++p) {
        int s = S->op[p];
        if (s == 0) {
            int b = (int)(S->rng.u01() * nb);
            if (b >= nb) b = nb - 1;
            int i = S->bi[b], j = S->bj[b];
            const bool anti = (S->sig[i] != S->sig[j]);
            if (!anti && S->mutant != MUT_INSERT_PARALLEL_OK) continue;
            double P;
            if (S->mutant == MUT_INS_NO_NB)
                P = beta / (2.0 * (double)(S->M - S->n));
            else if (S->mutant == MUT_INS_LITERAL_BETA_NB)
                P = beta * (double)nb;
            else if (S->mutant == MUT_INS_NO_HALF)
                P = beta * (double)nb / (double)(S->M - S->n);
            else
                P = beta * (double)nb / (2.0 * (double)(S->M - S->n));
            if (S->mutant == MUT_SWAP_INS_REM)
                P = 2.0 * (double)(S->M - S->n + 1) / (beta * (double)nb);
            if (S->probe) S->pia[S->n]++;
            if ((P >= 1.0) || (S->rng.u01() < P)) {
                S->op[p] = 2 * (b + 1);
                S->n++;
                if (S->n > S->sweep_peak) S->sweep_peak = S->n;
                if (S->probe) S->pna[S->n - 1]++;
            }
        } else if ((s & 1) == 0) {
            double P = 2.0 * (double)(S->M - S->n + 1) / (beta * (double)nb);
            if (S->mutant == MUT_SWAP_INS_REM)
                P = beta * (double)nb / (2.0 * (double)(S->M - S->n));
            if (S->probe) S->pra[S->n]++;
            if ((P >= 1.0) || (S->rng.u01() < P)) {
                S->op[p] = 0;
                S->n--;
                if (S->probe) S->pda[S->n + 1]++;
            }
        } else {
            int b = (s >> 1) - 1;
            S->sig[S->bi[b]] = (int8_t)-S->sig[S->bi[b]];
            S->sig[S->bj[b]] = (int8_t)-S->sig[S->bj[b]];
        }
    }
}

// ---- linked vertex storage -------------------------------------
static void build_links(SSE *S) {
    const int M = S->M, N = S->N;
    const int nul = (S->mutant == MUT_LEG0_NULL) ? 0 : -1;
    for (int v = 0; v < 4 * M; ++v) S->X[v] = nul;
    for (int i = 0; i < N; ++i) { S->first[i] = -1; S->last[i] = -1; }
    for (int p = 0; p < M; ++p) {
        int s = S->op[p];
        if (s == 0) continue;
        int b = (s >> 1) - 1;
        int i = S->bi[b], j = S->bj[b];
        int v0 = 4 * p;
        if (S->last[i] >= 0) { S->X[S->last[i]] = v0; S->X[v0] = S->last[i]; }
        else S->first[i] = v0;
        if (S->last[j] >= 0) { S->X[S->last[j]] = v0 + 1; S->X[v0 + 1] = S->last[j]; }
        else S->first[j] = v0 + 1;
        S->last[i] = v0 + 2;
        S->last[j] = v0 + 3;
    }
    for (int i = 0; i < N; ++i) {
        if (S->first[i] >= 0) {
            S->X[S->last[i]] = S->first[i];
            S->X[S->first[i]] = S->last[i];
        }
    }
}

// ---- operator loop update (slides 15-16) ---------------------------------
static void loop_update(SSE *S) {
    if (S->mutant == MUT_NO_LOOP) return;
    build_links(S);
    const int M = S->M;
    std::memset(S->state, 0, sizeof(int) * 4 * M);

    for (int v0 = 0; v0 < 4 * M; v0 += 2) {
        if (S->op[v0 >> 2] == 0) continue;
        if (S->state[v0] != 0) continue;
        int do_flip = (S->rng.u01() < 0.5);
        int mark = do_flip ? 2 : 1;
        int v = v0;
        int guard = 0;
        for (;;) {
            if (++guard > 4 * M + 4) { S->err = 2; return; }
            if (do_flip) {
                int s = S->op[v >> 2];
                S->op[v >> 2] = s ^ 1;
                S->n2 += (s & 1) ? -1 : +1;
            }
            S->state[v] = mark;
            int v2 = v ^ 1;
            S->state[v2] = mark;
            int vnext;
            if (S->mutant == MUT_INTRA_BEFORE_LINK)
                vnext = S->X[v];          // wrong order: follow link from v
            else
                vnext = S->X[v2];         // correct: pair first, then link
            if (vnext < 0 || vnext >= 4 * M) { S->err = 3; return; }
            v = vnext;
            if (v == v0) break;
        }
    }

    // spin update
    if (S->mutant != MUT_NO_SPIN_UPDATE) {
        for (int i = 0; i < S->N; ++i) {
            if (S->first[i] >= 0) {
                if (S->state[S->first[i]] == 2) S->sig[i] = (int8_t)-S->sig[i];
            } else {
                if (S->rng.u01() < 0.5) S->sig[i] = (int8_t)-S->sig[i];
            }
        }
    }
}

// ---- M self-adjustment ------------------------
static void adjust_cutoff(SSE *S) {
    if (!S->adjust_on) return;
    if (S->n <= (3 * S->M) / 4) return;
    int Mold = S->M;
    int Mnew = S->n + S->n / 3;
    if (Mnew <= Mold) Mnew = Mold + 1;
    if (Mnew > 4000000) { S->err = 6; return; }   // hard safety cap
    int *op = (int *)std::realloc(S->op, sizeof(int) * Mnew);
    int *X = (int *)std::realloc(S->X, sizeof(int) * 4 * Mnew);
    int *st = (int *)std::realloc(S->state, sizeof(int) * 4 * Mnew);
    if (op) S->op = op;
    if (X) S->X = X;
    if (st) S->state = st;
    if (!op || !X || !st) { S->err = 4; return; }
    std::memset(S->op + Mold, 0, sizeof(int) * (Mnew - Mold));
    // Sweep builds the old links before growth; new identity legs are unlinked.
    std::fill(S->X + 4 * Mold, S->X + 4 * Mnew, -1);
    if (S->pia) {
        size_t oldn = (size_t)Mold + 1, newn = (size_t)Mnew + 1;
        long long *a = (long long *)std::realloc(S->pia, sizeof(long long) * newn);
        long long *b = (long long *)std::realloc(S->pna, sizeof(long long) * newn);
        long long *c = (long long *)std::realloc(S->pra, sizeof(long long) * newn);
        long long *d = (long long *)std::realloc(S->pda, sizeof(long long) * newn);
        if (a) S->pia = a;
        if (b) S->pna = b;
        if (c) S->pra = c;
        if (d) S->pda = d;
        if (!a || !b || !c || !d) { S->err = 4; return; }
        std::memset(a + oldn, 0, sizeof(long long) * (newn - oldn));
        std::memset(b + oldn, 0, sizeof(long long) * (newn - oldn));
        std::memset(c + oldn, 0, sizeof(long long) * (newn - oldn));
        std::memset(d + oldn, 0, sizeof(long long) * (newn - oldn));
    }
    S->M = Mnew;
}

int sse_update_diag(SSE *S) { if (S->err) return S->n; diagonal_update(S); return S->n; }
int sse_update_loop(SSE *S) { if (S->err) return S->n; loop_update(S); return S->n; }

int sse_sweep(SSE *S) {
    if (S->err) return S->n;
    diagonal_update(S);
    loop_update(S);
    adjust_cutoff(S);
    return S->n;
}

// ---- independent consistency check ----------------------
int sse_check(SSE *S, char *msg, int len) {
    const int M = S->M, N = S->N;
    int n = 0, n2 = 0;
    for (int p = 0; p < M; ++p) {
        int s = S->op[p];
        if (s < 0 || s > 2 * S->nb + 1 || s == 1) {
            std::snprintf(msg, len, "bad code s=%d at p=%d", s, p);
            return 1;
        }
        if (s) { n++; if (s & 1) n2++; }
    }
    if (n != S->n || n2 != S->n2) {
        std::snprintf(msg, len, "counter mismatch: n %d/%d n2 %d/%d", S->n, n, S->n2, n2);
        return 2;
    }
    for (int v = 0; v < 4 * M; ++v) {
        int p = v >> 2;
        if (S->op[p] == 0) {
            if (S->X[v] != -1) { std::snprintf(msg, len, "identity leg %d is linked", v); return 3; }
            continue;
        }
        int w = S->X[v];
        if (w < 0 || w >= 4 * M) { std::snprintf(msg, len, "dangling leg %d", v); return 3; }
        if (S->X[w] != v) { std::snprintf(msg, len, "asymmetric link %d<->%d", v, w); return 3; }
        if (S->op[w >> 2] == 0) { std::snprintf(msg, len, "link %d points to identity", v); return 3; }
    }
    int8_t *tmp = (int8_t *)std::malloc(N);
    if (!tmp) { std::snprintf(msg, len, "oom"); return 9; }
    std::memcpy(tmp, S->sig, N);
    int bad = 0;
    for (int p = 0; p < M && !bad; ++p) {
        int s = S->op[p];
        if (!s) continue;
        int b = (s >> 1) - 1;
        int i = S->bi[b], j = S->bj[b];
        if (tmp[i] == tmp[j]) {
            std::snprintf(msg, len, "parallel pair at p=%d (bond %d)", p, b);
            bad = 1; break;
        }
        if (s & 1) { tmp[i] = (int8_t)-tmp[i]; tmp[j] = (int8_t)-tmp[j]; }
    }
    if (!bad) {
        for (int i = 0; i < N; ++i) {
            if (tmp[i] != S->sig[i]) {
                std::snprintf(msg, len, "propagation does not close at site %d", i);
                bad = 1; break;
            }
        }
    }
    std::free(tmp);
    return bad ? 4 : 0;
}

// ---- measurement ---------------------------------------------------------
void sse_reset_meas(SSE *S, int nbin, int nmeas_total, int want_corr, int corr_stride) {
    if (nbin < 1) nbin = 1;
    if (nmeas_total < 1) nmeas_total = 1;
    if (corr_stride < 1) corr_stride = 1;
    std::free(S->bin); std::free(S->nseries); std::free(S->cosT); std::free(S->sinT);
    S->nbin = nbin; S->nmeas_total = nmeas_total;
    S->meas_idx = 0; S->want_corr = want_corr; S->corr_stride = corr_stride;
    S->bin = (double *)std::calloc((size_t)nbin * (5 + S->N), sizeof(double));
    S->nseries = (int *)std::calloc((size_t)nmeas_total, sizeof(int));
    if (want_corr) {
        S->cosT = (double *)std::malloc(sizeof(double) * (size_t)S->N * S->N);
        S->sinT = (double *)std::malloc(sizeof(double) * (size_t)S->N * S->N);
        for (int i = 0; i < S->N; ++i)
            for (int k = 0; k < S->N; ++k) {
                double th = 2.0 * PI * (double)k * (double)i / (double)S->N;
                S->cosT[(size_t)i * S->N + k] = std::cos(th);
                S->sinT[(size_t)i * S->N + k] = std::sin(th);
            }
    } else { S->cosT = S->sinT = nullptr; }
}

void sse_measure_thermo(SSE *S) {
    if (!S->bin) return;
    int idx = S->meas_idx;
    if (idx >= S->nmeas_total) idx = S->nmeas_total - 1;
    int bidx = (int)((long long)idx * S->nbin / S->nmeas_total);
    if (bidx >= S->nbin) bidx = S->nbin - 1;
    double *b = S->bin + (size_t)bidx * (5 + S->N);
    b[0] += (double)S->n;
    b[1] += (double)S->n * (double)S->n;
    b[2] += (double)S->n * (double)S->n * (double)S->n;
    b[4] += 1.0;
    S->nseries[idx] = S->n;
    S->meas_idx = idx + 1;
}

// S_rot(q_k) = (1/N) * acc[k],  acc[k] = (1/4) < (1/n) sum_{op p} |m_q(p)|^2 >.
// Stored per bin as the average of acc[k] over the correlation measurements.
void sse_measure_corr(SSE *S) {
    if (!S->bin || !S->want_corr || !S->cosT) return;
    int idx = (S->meas_idx > 0) ? S->meas_idx - 1 : 0;
    if ((S->meas_idx % S->corr_stride) != 0) return;
    int bidx = (int)((long long)idx * S->nbin / S->nmeas_total);
    if (bidx >= S->nbin) bidx = S->nbin - 1;
    double *b = S->bin + (size_t)bidx * (5 + S->N);
    double *acc = b + 5;
    const int N = S->N;
    int8_t *sg = (int8_t *)std::malloc(N);
    double *mr = (double *)std::malloc(sizeof(double) * N);
    double *mi = (double *)std::malloc(sizeof(double) * N);
    if (!sg || !mr || !mi) { std::free(sg); std::free(mr); std::free(mi); S->err = 5; return; }
    std::memcpy(sg, S->sig, N);
    for (int k = 0; k < N; ++k) { mr[k] = 0.0; mi[k] = 0.0; }
    for (int i = 0; i < N; ++i) {
        double xi = (double)sg[i];
        const double *c = S->cosT + (size_t)i * N;
        const double *s = S->sinT + (size_t)i * N;
        for (int k = 0; k < N; ++k) { mr[k] += xi * c[k]; mi[k] += xi * s[k]; }
    }
    const int nops = S->n;
    double w = 0.25;                       // n==0: estimator is (1/4)|m(alpha_0)|^2
    if (nops > 0 && S->mutant != MUT_CORR_NO_1_OVER_N) w = 0.25 / (double)nops;
    if (nops == 0) {
        for (int k = 0; k < N; ++k) acc[k] += w * (mr[k] * mr[k] + mi[k] * mi[k]);
        b[3] += 1.0;
        std::free(sg); std::free(mr); std::free(mi);
        return;
    }
    for (int p = 0; p < S->M; ++p) {
        int op = S->op[p];
        if (!op) continue;
        for (int k = 0; k < N; ++k) acc[k] += w * (mr[k] * mr[k] + mi[k] * mi[k]);
        if (!(op & 1)) continue;
        int bb = (op >> 1) - 1;
        int i = S->bi[bb], j = S->bj[bb];
        double xi = (double)sg[i], xj = (double)sg[j];
        const double *ci = S->cosT + (size_t)i * N; const double *si = S->sinT + (size_t)i * N;
        const double *cj = S->cosT + (size_t)j * N; const double *sj = S->sinT + (size_t)j * N;
        for (int k = 0; k < N; ++k) {
            mr[k] += -2.0 * xi * ci[k] - 2.0 * xj * cj[k];
            mi[k] += -2.0 * xi * si[k] - 2.0 * xj * sj[k];
        }
        sg[i] = (int8_t)-sg[i];
        sg[j] = (int8_t)-sg[j];
    }
    b[3] += 1.0;
    std::free(sg); std::free(mr); std::free(mi);
}

int sse_get_bins(SSE *S, double *out, int cap) {
    int need = S->nbin * (5 + S->N);
    if (cap < need) return -need;
    std::memcpy(out, S->bin, sizeof(double) * need);
    return need;
}

int sse_get_series(SSE *S, int *out, int cap) {
    int n = S->meas_idx;
    if (cap < n) return -n;
    std::memcpy(out, S->nseries, sizeof(int) * n);
    return n;
}

int sse_get_string(SSE *S, int *out, int cap) {
    if (cap < S->M) return -S->M;
    std::memcpy(out, S->op, sizeof(int) * S->M);
    return S->M;
}

int sse_get_sigma(SSE *S, int *out, int cap) {
    if (cap < S->N) return -S->N;
    for (int i = 0; i < S->N; ++i) out[i] = S->sig[i];
    return S->N;
}

// ---- acceptance probe (check C5) ----------------------------------------
void sse_set_adjust(SSE *S, int on) { S->adjust_on = on ? 1 : 0; }
int sse_get_adjust(SSE *S) { return S->adjust_on; }

int sse_probe_on(SSE *S) {
    S->pia = (long long *)std::calloc((size_t)S->M + 1, sizeof(long long));
    S->pna = (long long *)std::calloc((size_t)S->M + 1, sizeof(long long));
    S->pra = (long long *)std::calloc((size_t)S->M + 1, sizeof(long long));
    S->pda = (long long *)std::calloc((size_t)S->M + 1, sizeof(long long));
    if (!S->pia || !S->pna || !S->pra || !S->pda) { set_err("oom"); return -1; }
    S->probe = 1;
    return 0;
}
int sse_probe_get(SSE *S, long long *ia, long long *na, long long *ra, long long *da, int cap) {
    if (!S->probe) return -1;
    if (cap < S->M + 1) return -2;
    std::memcpy(ia, S->pia, sizeof(long long) * ((size_t)S->M + 1));
    std::memcpy(na, S->pna, sizeof(long long) * ((size_t)S->M + 1));
    std::memcpy(ra, S->pra, sizeof(long long) * ((size_t)S->M + 1));
    std::memcpy(da, S->pda, sizeof(long long) * ((size_t)S->M + 1));
    return S->M + 1;
}
int sse_probe_off(SSE *S) {
    std::free(S->pia); std::free(S->pna); std::free(S->pra); std::free(S->pda);
    S->pia = S->pna = S->pra = S->pda = nullptr;
    S->probe = 0;
    return 0;
}

} // extern "C"
