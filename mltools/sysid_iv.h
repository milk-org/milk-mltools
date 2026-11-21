// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    sysid_iv.h
 * @brief   Exposure-overlap alignment, Stage-2 dynamic DM kernel, Differenced Lagged-A 2SLS,
 *          circular moving-block bootstrap, and multivariate Lagged-A level-IV helpers for
 *          2-WFS + 1-DM closed-loop system identification (`mlt.sysid`).
 */

#ifndef MILK_MLTOOLS_SYSID_IV_H
#define MILK_MLTOOLS_SYSID_IV_H

#include <stddef.h>
#include <stdint.h>

#include "libmilkcommon/milkDebugTools.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        int     mode;        /* 0=none, 1=1D [L], 2=2D diag [M,L], 3=3D MIMO [M,M,L] */
        size_t  nmode;       /* Mode dimension M (1 for 1D broadcast) */
        size_t  ntaps;       /* Number of causal FIR taps L */
        double *data;        /* Row-major float64 kernel taps */
        double  centroid_fr; /* Diagonal impulse centroid latency [WFS B frames] */
    } mlt_dm_kernel;

    typedef struct
    {
        double      per_a_s;
        double      per_b_s;
        double      b_offset_us;
        const char *clock_mode;   /* "auto", "counter", or "hw" */
        int64_t     n_b_ovr;      /* <=0 = auto choose_windows */
        int64_t     anchor_ovr;   /* <0 = auto choose_windows */
        int         interp_order; /* 0 = piecewise constant, 1 = piecewise linear */
        const char *dm_kernel;    /* Optional H_mimo.fits / H_diag.fits path or SHM */
        double      dm_lag_fr;    /* <0 = auto 2-lag IV latency, >=0 = explicit 2-tap lag */
        int64_t     lag0_ovr;     /* <=0 = auto (2 uncut / 3 cut) */
        int64_t     nlag;         /* Number of instrument lags (default 8) */
        double      iv_ridge_a;   /* Relative diagonal ridge on A'A for Mab0 (default 0.01) */
    } mlt_iv_align_cfg;

    typedef struct
    {
        size_t  n_win;
        int64_t first_b;
        int64_t b_per_win;
        int     a_cut;
        int64_t lag0_auto;
        int     used_counter;
        int     used_dm_kernel;
        double  window_s;
        double  per_a_s;
        double  per_b_s;
        double  lat_dm_eff;
        int64_t off_d;
        double  off_d_frac;
        int64_t off_a;
        double  off_a_frac;
    } mlt_iv_align_info;

    /**
     * mlt_dm_kernel_load - Load a 1D/2D/3D Stage-2 dynamic DM impulse kernel (`H_diag`/`H_mimo`)
     */
    errno_t mlt_dm_kernel_load(const char *spec, mlt_dm_kernel *kern);

    /**
     * mlt_dm_kernel_free - Release memory owned by an `mlt_dm_kernel`
     */
    void mlt_dm_kernel_free(mlt_dm_kernel *kern);

    /**
     * mlt_iv_align_raw - Align unaligned raw `(A, B, D)` streams onto a common exposure timeline
     *
     * Implements `choose_windows`, `overlap_average`, jitter-immune `nearest_idx` counter pairing,
     * dynamic Stage-2 `H_eff` DM2 convolution (or passive 2-lag IV latency detection), and window
     * averaging onto common whole-WFS-B windows.
     */
    errno_t mlt_iv_align_raw(const double           *A,
                             size_t                  nA,
                             size_t                  dA,
                             const char             *a_t_spec,
                             const double           *B,
                             size_t                  nB,
                             size_t                  dB,
                             const char             *b_t_spec,
                             const double           *D,
                             size_t                  nD,
                             size_t                  dD,
                             const char             *d_t_spec,
                             const mlt_iv_align_cfg *cfg,
                             double                **Aw_out,
                             double                **Bw_out,
                             double                **Dw_out,
                             mlt_iv_align_info      *info_out);

    /**
     * mlt_ivdiff_estimate - Per-mode Differenced Lagged-A 2SLS + circular block bootstrap
     *
     * Operates on aligned, zero-mean matrices `Ac (N x dA)`, `Bc (N x dB)`, `Dc (N x dD)`.
     * Writes per-mode `g_iv[d_diag]`, `c_iv[d_diag]`, `usable[d_diag]`, and (when `n_boot > 1`)
     * `og_se[d_diag]` plus `*mdb_med_se_out` (bootstrap 1-sigma of the median gain).
     */
    errno_t mlt_ivdiff_estimate(const double *Ac,
                                const double *Bc,
                                const double *Dc,
                                size_t        N,
                                size_t        dA,
                                size_t        dB,
                                size_t        dD,
                                const double *g_start,
                                int           lag0,
                                int           nlag,
                                double        iv_ridge_a,
                                int           n_boot,
                                int           boot_block_len,
                                uint64_t      boot_seed,
                                double       *g_iv_out,
                                double       *c_iv_out,
                                double       *usable_out,
                                double       *og_se_out,
                                double       *mdb_med_se_out);

    /**
     * mlt_iv_level_matrices - Multivariate Lagged-A level-IV solver for `Mab`, `Mba`, & `Mda_virt`
     *
     * Uses lagged `Z = [A[t-1] ... A[t-L]]` instruments (`L <= 4`) to solve:
     *   1. `B[t] - diag(g_iv) D[t] = Mab * A[t]`
     *   2. `A[t] = Mba * B[t] - Mda_virt * D[t]`
     */
    errno_t mlt_iv_level_matrices(const double *Ac,
                                  const double *Bc,
                                  const double *Dc,
                                  size_t        N,
                                  size_t        dA,
                                  size_t        dB,
                                  size_t        dD,
                                  const double *g_iv,
                                  double       *Mab_out,
                                  double       *Mba_out,
                                  double       *Mda_virt_out);

#ifdef __cplusplus
}
#endif

#endif /* MILK_MLTOOLS_SYSID_IV_H */
