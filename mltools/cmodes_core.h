// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cmodes_core.h
 * @brief   Core math solver for asynchronous decoupled inner CMODES (`milk-fpsexec-mlt-cmodes`)
 *
 * Implements:
 *   1. Noise-floor estimation (open-loop HF [0.30, 0.44] fs Welch PSD or live `wfsRecVar`)
 *      and bounded relative noise whitening `s_i in [0.5, 2.0]`.
 *   2. Hybrid `H1hp` / `H1` basis discovery:
 *        - High-pass closed-loop (or post-EOF residual) PCA with Marchenko-Pastur cutoff
 *          isolating `k_cl <= nbnotch` coherent vibration / cross-mode residual patterns.
 *        - Adaptively diagonal-shrunk PSOL-PCA in the exact orthogonal complement.
 *        - Greedy sign & permutation alignment to `Q_prev` + hysteresis gate.
 *   3. Spectral-line-gated (`> vib_snr_db` local PSD excess) and causally Fold-2
 *      out-of-sample validated `AR(P)` narrowband notch synthesis (`alpha_ar = 0` on
 *      pure white noise -> exact 1.000x noise-floor invariance).
 */

#ifndef MILK_MLTOOLS_CMODES_CORE_H
#define MILK_MLTOOLS_CMODES_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define CMODES_MAX_M       256u
#define CMODES_MAX_NOTCH   32u
#define CMODES_MAX_P       128u
#define CMODES_PSTRIDE     (4u + CMODES_MAX_P) /* [g_rot, a_rot, alpha_ar, flags, w[0..127]] */

typedef struct
{
    uint32_t M;            /* rotated subspace size (<= 256) */
    uint32_t nbnotch;      /* max channels eligible for AR(P) notch (<= 32) */
    uint32_t notch_order;  /* AR(P) tap depth P (1..64) */
    float    fs_hz;        /* loop frame rate [Hz] */
    float    latency_fr;   /* loop delay [frames] */
    float    cl_hp_hz;     /* 2nd-order Butterworth HP cutoff [Hz] for H1hp (0 = H1 full-band) */
    float    vib_snr_db;   /* narrowband spectral-line excess threshold [dB] (default 6.0) */
    float    oos_gain_min; /* minimum Fold-2 OOS fractional MSE reduction (default 0.03) */
    float    ar_reg;       /* relative trace ridge for AR(P) normal equations (default 0.02) */
    float    swap_thresh;  /* minimum subspace drift to accept new Q (default 0.08) */
    int      use_whiten;   /* 1 = bounded relative noise whitening, 0 = pure orthogonal Q */
    int      psol_pca;     /* 1 = shrunk PSOL-PCA in complement, 0 = identity complement */
    int      pf_active;    /* 1 = target is post-EOF residual, 0 = target is HP PSOL (>5 Hz) */
    int      allow_q_swap; /* 1 = allowed to swap Q if drift >= swap_thresh, 0 = hold Q_prev */
} cmodes_cfg_t;

typedef struct
{
    uint32_t k_cl;           /* number of MP-significant CL-PCA modes found */
    uint32_t n_notch_active; /* number of channels passing both >dB and OOS MSE gates */
    int      q_swapped;      /* 1 if A_in / A_out updated to a new rotation */
    float    drift;          /* subspace drift metric vs Q_prev */
    float    orth_err;       /* ||A_in * A_out - I||_F / sqrt(M) */
    float    max_vib_db;     /* strongest spectral-line excess observed across top channels [dB] */
    float    notch_vr_pct;   /* mean Fold-2 OOS variance reduction on active notch channels [%] */
    float    rho_shrink;     /* adaptive PSOL-PCA diagonal shrinkage applied */
} cmodes_diag_t;

/**
 * @brief Solve for inner rotation `[A_in, A_out]` and selective `AR(P)` notch weights.
 *
 * @param cfg          Algorithm configuration.
 * @param x_ol         Row-major `[T x M]` outer PSOL history (oldest at row 0, newest at row T-1).
 * @param x_cl         Row-major `[T x M]` outer CL residual (post-EOF residual if pf_active, else WFS).
 * @param T            Number of history frames (`>= 256`).
 * @param recvar_opt   Optional `[M]` live reconstructor noise variance (`NULL` -> HF PSD estimate).
 * @param mopt_ga_opt  Optional `[2 * M]` rotated `(g_rot, a_rot)` from `modalopt .inQ` (`NULL` -> 0).
 * @param has_prev     1 if `Q_io`, `A_in_io`, `A_out_io` hold valid prior basis; 0 on first solve.
 * @param Q_io         In/out `[M x M]` orthonormal columns `Q` (col-indexed as `Q[row*M + col]`).
 * @param A_in_io      In/out `[M x M]` row-major forward transform `A_in = Q^T * diag(s)`.
 * @param A_out_io     In/out `[M x M]` row-major inverse transform `A_out = diag(1/s) * Q`.
 * @param params_out   Out `[M x CMODES_PSTRIDE]` float32 params rows `[g, a, alpha, flags, w[0..63]]`.
 * @param diag_out     Out diagnostics summary.
 * @return             0 on success, -1 on allocation or LAPACK error.
 */
int cmodes_solve_all(const cmodes_cfg_t *cfg,
                     const float        *x_ol,
                     const float        *x_cl,
                     uint32_t            T,
                     const float        *recvar_opt,
                     const float        *mopt_ga_opt,
                     int                 has_prev,
                     float              *Q_io,
                     float              *A_in_io,
                     float              *A_out_io,
                     float              *params_out,
                     cmodes_diag_t      *diag_out);

#ifdef __cplusplus
}
#endif

#endif /* MILK_MLTOOLS_CMODES_CORE_H */
