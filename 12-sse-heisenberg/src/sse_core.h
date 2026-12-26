// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

/* C ABI of the SSE core.  Contract frozen; see architecture specification. */
#ifndef SSE_CORE_H
#define SSE_CORE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SSE SSE;

/* 13: literal beta*nb insertion; 14: insertion without the factor 1/2. */
/* mutant ids (anything outside 0..14 -> create fails, error message set) */
#define SSE_MUT_NONE                0
#define SSE_MUT_OMIT_NB4            1
#define SSE_MUT_INS_NO_NB           2
#define SSE_MUT_SWAP_INS_REM        3
#define SSE_MUT_NO_SPIN_UPDATE      4
#define SSE_MUT_LEG0_NULL           5
#define SSE_MUT_INTRA_BEFORE_LINK   6
#define SSE_MUT_NO_LOOP             7
#define SSE_MUT_CV_NO_MINUS_N       8
#define SSE_MUT_BETA_AS_T           9
#define SSE_MUT_INSERT_PARALLEL_OK 10
#define SSE_MUT_CORR_NO_1_OVER_N   11
#define SSE_MUT_CORR_NO_STAGGER    12
#define SSE_MUT_MAX                12

SSE *sse_create(int N, int nb, const int *bi, const int *bj, double beta,
                int M0, unsigned long long seed, int mutant);
void sse_free(SSE *S);

int sse_n(SSE *S);
int sse_n2(SSE *S);
int sse_sweep_peak(SSE *S);    /* largest n, including within the last diagonal sweep */
int sse_M(SSE *S);
int sse_get_err(SSE *S);        /* 0 = ok; non-zero after a broken traversal */
int sse_sweep(SSE *S);          /* diagonal + loop + cutoff adjust; returns n */
/* test hooks: run one half of a sweep in isolation */
int sse_update_diag(SSE *S);
int sse_update_loop(SSE *S);

/* returns 0 if ok, else an error code; msg receives a human readable reason */
int sse_check(SSE *S, char *msg, int len);

/* measurement: bins of (sum_n, sum_n2, sum_n3, corr_cnt, acc[0..N-1]) */
void sse_reset_meas(SSE *S, int nbin, int nmeas_total, int want_corr, int corr_stride);
void sse_measure_thermo(SSE *S);
void sse_measure_corr(SSE *S);
int  sse_get_bins(SSE *S, double *out, int cap);
int  sse_get_series(SSE *S, int *out, int cap);
int  sse_get_string(SSE *S, int *out, int cap);
int  sse_get_sigma(SSE *S, int *out, int cap);

/* freeze / unfreeze the M self-adjustment (exact-enumeration tests) */
void sse_set_adjust(SSE *S, int on);
int  sse_get_adjust(SSE *S);

/* acceptance probe for check C5 */
int sse_probe_on(SSE *S);
int sse_probe_get(SSE *S, long long *ia, long long *na, long long *ra, long long *da, int cap);
int sse_probe_off(SSE *S);

const char *sse_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
