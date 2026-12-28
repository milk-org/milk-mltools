// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cmodes_core.c
 * @brief   Core math solver for `milk-fpsexec-mlt-cmodes` (H1hp/H1 PCA + gated AR(P) notch)
 */

// MILK_CMAKE_MANDATE_LAPACKE
// MILK_CMAKE_REQUEST_BLAS

#ifdef _OPENMP
#    include <omp.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "milk_blas_lapacke.h"
#include "ao_math.h"
#include "cmodes_core.h"

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *) a;
    double db = *(const double *) b;
    return (da > db) - (da < db);
}

static double median_copy_d(const double *arr, uint32_t n)
{
    if (n == 0u)
    {
        return 0.0;
    }
    double *tmp = (double *) malloc(sizeof(double) * n);
    if (tmp == NULL)
    {
        return arr[0];
    }
    memcpy(tmp, arr, sizeof(double) * n);
    qsort(tmp, n, sizeof(double), cmp_double_asc);
    double med = (n & 1u) ? tmp[n / 2u] : (0.5 * (tmp[n / 2u - 1u] + tmp[n / 2u]));
    free(tmp);
    return med;
}

/**
 * @brief 2nd-order Butterworth high-pass biquad filter (forward-backward zero-phase)
 *        applied along column `col` of row-major `[T x M]` array into `out[0..T-1]`.
 */
static void butter_hp2_filtfilt(const double *src_col, uint32_t T, double fc_hz, double fs_hz,
                                double *out, double *tmp)
{
    if (fc_hz <= 0.1 || fs_hz <= 1.0 || fc_hz >= 0.45 * fs_hz || T < 16u)
    {
        memcpy(out, src_col, sizeof(double) * T);
        return;
    }

    double k   = tan(M_PI * fc_hz / fs_hz);
    double k2  = k * k;
    double s2k = sqrt(2.0) * k;
    double d   = 1.0 + s2k + k2;
    double b0  = 1.0 / d;
    double b1  = -2.0 / d;
    double b2  = 1.0 / d;
    double a1  = 2.0 * (k2 - 1.0) / d;
    double a2  = (1.0 - s2k + k2) / d;

    /* Forward pass initialized at steady-state zero for DC (src_col is already demeaned) */
    double z1 = 0.0, z2 = 0.0;
    double x0 = src_col[0];
    /* Seed filter state with reflected prefix to suppress edge ringing */
    uint32_t pad = (T > 32u) ? 32u : (T - 1u);
    for (uint32_t i = pad; i > 0u; i--)
    {
        double x = 2.0 * x0 - src_col[i];
        double y = b0 * x + z1;
        z1       = b1 * x - a1 * y + z2;
        z2       = b2 * x - a2 * y;
    }
    for (uint32_t t = 0; t < T; t++)
    {
        double x = src_col[t];
        double y = b0 * x + z1;
        z1       = b1 * x - a1 * y + z2;
        z2       = b2 * x - a2 * y;
        tmp[t]   = y;
    }

    /* Backward pass for exact zero phase */
    z1 = 0.0;
    z2 = 0.0;
    double xe = tmp[T - 1u];
    for (uint32_t i = 1u; i <= pad; i++)
    {
        double x = 2.0 * xe - tmp[T - 1u - i];
        double y = b0 * x + z1;
        z1       = b1 * x - a1 * y + z2;
        z2       = b2 * x - a2 * y;
    }
    for (int32_t t = (int32_t) T - 1; t >= 0; t--)
    {
        double x = tmp[t];
        double y = b0 * x + z1;
        z1       = b1 * x - a1 * y + z2;
        z2       = b2 * x - a2 * y;
        out[t]   = y;
    }
}

/**
 * @brief Compute 1-sided Hann Welch PSD of a 1D signal `x[0..T-1]` (already demeaned)
 *        into `psd[0..nfft/2]`. Returns bin count `nf = nfft/2 + 1`.
 */
static uint32_t compute_welch_psd(const double *x, uint32_t T, uint32_t nfft, double *psd_out)
{
    uint32_t nf = nfft / 2u + 1u;
    memset(psd_out, 0, sizeof(double) * nf);
    if (T < nfft)
    {
        return nf;
    }

    float *fft_buf = (float *) malloc(sizeof(float) * 2u * nfft);
    double *win    = (double *) malloc(sizeof(double) * nfft);
    if (fft_buf == NULL || win == NULL)
    {
        free(fft_buf);
        free(win);
        return nf;
    }

    double w_s2 = 0.0;
    for (uint32_t i = 0; i < nfft; i++)
    {
        double w = 0.5 * (1.0 - cos(2.0 * M_PI * (double) i / (double) nfft));
        win[i]   = w;
        w_s2    += w * w;
    }

    uint32_t step = nfft / 2u;
    uint32_t nwin = 1u + (T - nfft) / step;
    double   sc   = 1.0 / ((double) nfft * w_s2 * (double) nwin);

    for (uint32_t w = 0; w < nwin; w++)
    {
        uint32_t off = w * step;
        double   mu  = 0.0;
        for (uint32_t i = 0; i < nfft; i++)
        {
            mu += x[off + i];
        }
        mu /= (double) nfft;
        for (uint32_t i = 0; i < nfft; i++)
        {
            fft_buf[2u * i]      = (float) ((x[off + i] - mu) * win[i]);
            fft_buf[2u * i + 1u] = 0.0f;
        }
        mlt_fft1d_c2c(fft_buf, nfft, 0);
        for (uint32_t k = 0; k < nf; k++)
        {
            double f2 = (k > 0u && k < nf - 1u) ? 2.0 : 1.0;
            double re = (double) fft_buf[2u * k];
            double im = (double) fft_buf[2u * k + 1u];
            psd_out[k] += (re * re + im * im) * sc * f2;
        }
    }

    free(win);
    free(fft_buf);
    return nf;
}

/**
 * @brief Measure strongest narrowband spectral-line excess [dB] above local median PSD
 *        across `[f_min_hz, 0.45 * fs_hz]`.
 */
static double measure_line_excess_db(const double *psd, uint32_t nfft, double fs_hz, double f_min_hz)
{
    uint32_t nf   = nfft / 2u + 1u;
    double   df   = fs_hz / (double) nfft;
    uint32_t k0   = (uint32_t) ceil(f_min_hz / df);
    uint32_t k1   = (uint32_t) floor(0.45 * (double) nfft);
    if (k0 < 3u) k0 = 3u;
    if (k1 >= nf - 2u) k1 = nf - 3u;
    if (k1 <= k0 + 4u)
    {
        return 0.0;
    }

    double bg_buf[48];
    double max_db = 0.0;
    for (uint32_t k = k0; k <= k1; k++)
    {
        uint32_t n_bg = 0u;
        int32_t  lo   = (int32_t) k - 12;
        int32_t  hi   = (int32_t) k + 12;
        if (lo < 2) lo = 2;
        if (hi >= (int32_t) nf - 1) hi = (int32_t) nf - 2;
        for (int32_t j = lo; j <= hi && n_bg < 48u; j++)
        {
            if (abs(j - (int32_t) k) <= 2)
            {
                continue;
            }
            bg_buf[n_bg++] = psd[j];
        }
        if (n_bg < 4u)
        {
            continue;
        }
        qsort(bg_buf, n_bg, sizeof(double), cmp_double_asc);
        double bg = bg_buf[n_bg / 2u];
        if (bg > 1.0e-24 && psd[k] > bg)
        {
            double db = 10.0 * log10(psd[k] / bg);
            if (db > max_db)
            {
                max_db = db;
            }
        }
    }
    return max_db;
}

/**
 * @brief Two-pass Modified Gram-Schmidt orthonormalization of columns of `Q[M x M]`
 *        (col `c` stored at `Q[r*M + c]`). Preserves leading `n_keep` columns if already ortho.
 */
static void orthonormalize_cols(double *Q, uint32_t M)
{
    for (uint32_t c = 0; c < M; c++)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            for (uint32_t p = 0; p < c; p++)
            {
                double dot = 0.0;
                for (uint32_t r = 0; r < M; r++)
                {
                    dot += Q[(size_t) r * M + p] * Q[(size_t) r * M + c];
                }
                for (uint32_t r = 0; r < M; r++)
                {
                    Q[(size_t) r * M + c] -= dot * Q[(size_t) r * M + p];
                }
            }
        }
        double n2 = 0.0;
        for (uint32_t r = 0; r < M; r++)
        {
            double v = Q[(size_t) r * M + c];
            n2 += v * v;
        }
        double nrm = sqrt(n2);
        if (nrm > 1.0e-12)
        {
            double inv = 1.0 / nrm;
            for (uint32_t r = 0; r < M; r++)
            {
                Q[(size_t) r * M + c] *= inv;
            }
        }
        else
        {
            /* Fallback: pick canonical basis vector with largest residual norm */
            uint32_t best_e = c;
            double   best_r = -1.0;
            for (uint32_t e = 0; e < M; e++)
            {
                double proj2 = 0.0;
                for (uint32_t p = 0; p < c; p++)
                {
                    double qep = Q[(size_t) e * M + p];
                    proj2 += qep * qep;
                }
                double rem = 1.0 - proj2;
                if (rem > best_r)
                {
                    best_r = rem;
                    best_e = e;
                }
            }
            for (uint32_t r = 0; r < M; r++)
            {
                Q[(size_t) r * M + c] = (r == best_e) ? 1.0 : 0.0;
            }
            for (int pass = 0; pass < 2; pass++)
            {
                for (uint32_t p = 0; p < c; p++)
                {
                    double dot = 0.0;
                    for (uint32_t r = 0; r < M; r++)
                    {
                        dot += Q[(size_t) r * M + p] * Q[(size_t) r * M + c];
                    }
                    for (uint32_t r = 0; r < M; r++)
                    {
                        Q[(size_t) r * M + c] -= dot * Q[(size_t) r * M + p];
                    }
                }
            }
            double rn2 = 0.0;
            for (uint32_t r = 0; r < M; r++)
            {
                double v = Q[(size_t) r * M + c];
                rn2 += v * v;
            }
            double inv = (rn2 > 1.0e-24) ? (1.0 / sqrt(rn2)) : 1.0;
            for (uint32_t r = 0; r < M; r++)
            {
                Q[(size_t) r * M + c] *= inv;
            }
        }
    }
}

/**
 * @brief Greedy sign + permutation alignment of columns `[c0 .. c1-1]` of `Q_new`
 *        against `Q_prev` to maintain temporal channel continuity across swaps.
 */
static void align_block_to_prev(double *Q_new, const float *Q_prev, uint32_t M,
                                uint32_t c0, uint32_t c1)
{
    if (c1 <= c0)
    {
        return;
    }
    uint32_t nb   = c1 - c0;
    double  *ov   = (double *) malloc(sizeof(double) * nb * nb);
    double  *tmp  = (double *) malloc(sizeof(double) * M * nb);
    uint8_t *used = (uint8_t *) calloc(nb, sizeof(uint8_t));
    if (ov == NULL || tmp == NULL || used == NULL)
    {
        free(ov);
        free(tmp);
        free(used);
        return;
    }

    for (uint32_t a = 0; a < nb; a++)
    {
        for (uint32_t b = 0; b < nb; b++)
        {
            double s = 0.0;
            for (uint32_t r = 0; r < M; r++)
            {
                s += (double) Q_prev[(size_t) r * M + (c0 + a)] * Q_new[(size_t) r * M + (c0 + b)];
            }
            ov[(size_t) a * nb + b] = s;
        }
    }

    for (uint32_t a = 0; a < nb; a++)
    {
        uint32_t best_b = 0;
        double   best_v = -1.0;
        double   best_s = 1.0;
        for (uint32_t b = 0; b < nb; b++)
        {
            if (used[b]) continue;
            double v  = ov[(size_t) a * nb + b];
            double av = fabs(v);
            if (av > best_v)
            {
                best_v = av;
                best_b = b;
                best_s = (v < 0.0) ? -1.0 : 1.0;
            }
        }
        used[best_b] = 1u;
        for (uint32_t r = 0; r < M; r++)
        {
            tmp[(size_t) r * nb + a] = best_s * Q_new[(size_t) r * M + (c0 + best_b)];
        }
    }

    for (uint32_t a = 0; a < nb; a++)
    {
        for (uint32_t r = 0; r < M; r++)
        {
            Q_new[(size_t) r * M + (c0 + a)] = tmp[(size_t) r * nb + a];
        }
    }

    free(used);
    free(tmp);
    free(ov);
}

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
                     cmodes_diag_t      *diag_out)
{
    if (cfg == NULL || x_ol == NULL || x_cl == NULL || Q_io == NULL || A_in_io == NULL ||
        A_out_io == NULL || params_out == NULL || diag_out == NULL)
    {
        return -1;
    }
    memset(diag_out, 0, sizeof(*diag_out));

    const uint32_t M = (cfg->M > 0u && cfg->M <= CMODES_MAX_M) ? cfg->M : 128u;
    if (T < 128u || M < 2u)
    {
        return -1;
    }
    uint32_t nbnotch = cfg->nbnotch;
    if (nbnotch > CMODES_MAX_NOTCH) nbnotch = CMODES_MAX_NOTCH;
    if (nbnotch > M) nbnotch = M;
    uint32_t P = cfg->notch_order;
    if (P < 1u) P = 1u;
    if (P > CMODES_MAX_P) P = CMODES_MAX_P;
    double fs_hz = (cfg->fs_hz > 10.0f) ? (double) cfg->fs_hz : 1000.0;
    double lat   = (cfg->latency_fr >= 1.0f && cfg->latency_fr <= 24.0f)
                       ? (double) cfg->latency_fr
                       : 2.5;

    /* Workspace allocations */
    double *sigma_n = (double *) calloc(M, sizeof(double));
    double *scale_s = (double *) calloc(M, sizeof(double));
    double *Y_ol    = (double *) calloc((size_t) T * M, sizeof(double));
    double *Y_cl_hp = (double *) calloc((size_t) T * M, sizeof(double));
    double *C_cl    = (double *) calloc((size_t) M * M, sizeof(double));
    double *C_ol    = (double *) calloc((size_t) M * M, sizeof(double));
    double *Q_cand  = (double *) calloc((size_t) M * M, sizeof(double));
    double *eigv    = (double *) calloc(M, sizeof(double));
    if (!sigma_n || !scale_s || !Y_ol || !Y_cl_hp || !C_cl || !C_ol || !Q_cand || !eigv)
    {
        free(sigma_n);
        free(scale_s);
        free(Y_ol);
        free(Y_cl_hp);
        free(C_cl);
        free(C_ol);
        free(Q_cand);
        free(eigv);
        return -1;
    }

    /* 1. Demean OL/CL, apply HP filter to CL, and estimate per-mode noise std sigma_n */
    uint32_t nfft_w = 256u;
    while (nfft_w > T / 2u && nfft_w > 32u)
    {
        nfft_w >>= 1u;
    }
    uint32_t nf_w  = nfft_w / 2u + 1u;
    uint32_t k_nf0 = (uint32_t) ceil(0.30 * (double) nfft_w);
    uint32_t k_nf1 = (uint32_t) floor(0.44 * (double) nfft_w);
    if (k_nf0 < 1u) k_nf0 = 1u;
    if (k_nf1 >= nf_w - 1u) k_nf1 = nf_w - 2u;
    double nf_bw_frac = (k_nf1 >= k_nf0)
                            ? ((double) (k_nf1 - k_nf0 + 1u) / (double) (nfft_w / 2u))
                            : 0.25;

#pragma omp parallel
    {
        double *col_in  = (double *) malloc(sizeof(double) * T);
        double *col_out = (double *) malloc(sizeof(double) * T);
        double *col_tmp = (double *) malloc(sizeof(double) * T);
        double *psd     = (double *) malloc(sizeof(double) * nf_w);
        if (col_in && col_out && col_tmp && psd)
        {
#pragma omp for schedule(static)
            for (uint32_t m = 0; m < M; m++)
            {
                double mu_ol = 0.0, mu_cl = 0.0;
                for (uint32_t t = 0; t < T; t++)
                {
                    mu_ol += (double) x_ol[(size_t) t * M + m];
                    mu_cl += (double) x_cl[(size_t) t * M + m];
                }
                mu_ol /= (double) T;
                mu_cl /= (double) T;
                for (uint32_t t = 0; t < T; t++)
                {
                    double vo                = (double) x_ol[(size_t) t * M + m] - mu_ol;
                    Y_ol[(size_t) t * M + m] = vo;
                    col_in[t]                = vo;
                }

                if (recvar_opt != NULL && isfinite(recvar_opt[m]) && recvar_opt[m] > 1.0e-18f)
                {
                    sigma_n[m] = sqrt((double) recvar_opt[m]);
                }
                else
                {
                    compute_welch_psd(col_in, T, nfft_w, psd);
                    double hf = 0.0;
                    for (uint32_t k = k_nf0; k <= k_nf1; k++)
                    {
                        hf += psd[k];
                    }
                    double nvar = hf / nf_bw_frac;
                    sigma_n[m]  = (nvar > 1.0e-18) ? sqrt(nvar) : 1.0e-6;
                }

                for (uint32_t t = 0; t < T; t++)
                {
                    col_in[t] = (double) x_cl[(size_t) t * M + m] - mu_cl;
                }
                if (cfg->cl_hp_hz > 0.5f)
                {
                    butter_hp2_filtfilt(col_in, T, (double) cfg->cl_hp_hz, fs_hz, col_out, col_tmp);
                }
                else
                {
                    memcpy(col_out, col_in, sizeof(double) * T);
                }
                for (uint32_t t = 0; t < T; t++)
                {
                    Y_cl_hp[(size_t) t * M + m] = col_out[t];
                }
            }
        }
        free(psd);
        free(col_tmp);
        free(col_out);
        free(col_in);
    }

    /* Bounded relative noise whitening scale s_m in [0.5, 2.0] preserving physical DM um units */
    double med_sig = median_copy_d(sigma_n, M);
    if (!(med_sig > 1.0e-12 && isfinite(med_sig)))
    {
        med_sig = 1.0;
    }
    for (uint32_t m = 0; m < M; m++)
    {
        double s = 1.0;
        if (cfg->use_whiten)
        {
            s = med_sig / ((sigma_n[m] > 1.0e-12) ? sigma_n[m] : med_sig);
            if (s < 0.5) s = 0.5;
            if (s > 2.0) s = 2.0;
        }
        scale_s[m] = s;
    }
    if (cfg->use_whiten)
    {
        for (uint32_t t = 0; t < T; t++)
        {
            double *yo = &Y_ol[(size_t) t * M];
            double *yc = &Y_cl_hp[(size_t) t * M];
            for (uint32_t m = 0; m < M; m++)
            {
                yo[m] *= scale_s[m];
                yc[m] *= scale_s[m];
            }
        }
    }

    /* 2. H1hp Closed-Loop PCA + Marchenko-Pastur rank cutoff k_cl <= nbnotch */
    double inv_T = 1.0 / (double) T;
#ifdef HAVE_BLAS
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int) M, (int) T, inv_T, Y_cl_hp, (int) M,
                0.0, C_cl, (int) M);
#else
    for (uint32_t i = 0; i < M; i++)
    {
        for (uint32_t j = i; j < M; j++)
        {
            double s = 0.0;
            for (uint32_t t = 0; t < T; t++)
            {
                s += Y_cl_hp[(size_t) t * M + i] * Y_cl_hp[(size_t) t * M + j];
            }
            C_cl[(size_t) i * M + j] = s * inv_T;
        }
    }
#endif
    for (uint32_t i = 0; i < M; i++)
    {
        for (uint32_t j = i + 1u; j < M; j++)
        {
            C_cl[(size_t) j * M + i] = C_cl[(size_t) i * M + j];
        }
    }

    lapack_int info =
        LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', (lapack_int) M, C_cl, (lapack_int) M, eigv);
    if (info != 0)
    {
        free(sigma_n);
        free(scale_s);
        free(Y_ol);
        free(Y_cl_hp);
        free(C_cl);
        free(C_ol);
        free(Q_cand);
        free(eigv);
        return -1;
    }

    /* Effective sample size accounting for high-pass filter DOF reduction */
    double hp_frac = (cfg->cl_hp_hz > 0.5f)
                         ? fmax(0.25, 1.0 - 2.0 * (double) cfg->cl_hp_hz / fs_hz)
                         : 1.0;
    double T_eff   = fmax((double) M + 16.0, (double) T * hp_frac);
    double med_lam = eigv[M / 2u];
    double mp_edge = med_lam * (1.0 + sqrt((double) M / T_eff)) * (1.0 + sqrt((double) M / T_eff));
    double mp_thr  = 1.25 * mp_edge;

    uint32_t k_cl = 0u;
    for (int32_t idx = (int32_t) M - 1; idx >= 0 && k_cl < nbnotch; idx--)
    {
        if (eigv[idx] > mp_thr && eigv[idx] > 1.0e-18)
        {
            for (uint32_t r = 0; r < M; r++)
            {
                Q_cand[(size_t) r * M + k_cl] = C_cl[(size_t) r * M + (uint32_t) idx];
            }
            k_cl++;
        }
        else
        {
            break;
        }
    }
    diag_out->k_cl = k_cl;

    /* 3. Adaptively-shrunk PSOL-PCA in exact orthogonal complement of Q_CL */
    double T_sec = (double) T / fs_hz;
    double rho   = (double) M / ((double) M + 45.0 * T_sec);
    if (rho < 0.20) rho = 0.20;
    if (rho > 0.85) rho = 0.85;
    diag_out->rho_shrink = (float) rho;

    if (k_cl < M)
    {
        if (cfg->psol_pca)
        {
#ifdef HAVE_BLAS
            cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int) M, (int) T, inv_T, Y_ol,
                        (int) M, 0.0, C_ol, (int) M);
#else
            for (uint32_t i = 0; i < M; i++)
            {
                for (uint32_t j = i; j < M; j++)
                {
                    double s = 0.0;
                    for (uint32_t t = 0; t < T; t++)
                    {
                        s += Y_ol[(size_t) t * M + i] * Y_ol[(size_t) t * M + j];
                    }
                    C_ol[(size_t) i * M + j] = s * inv_T;
                }
            }
#endif
            for (uint32_t i = 0; i < M; i++)
            {
                for (uint32_t j = i + 1u; j < M; j++)
                {
                    double v                 = (1.0 - rho) * C_ol[(size_t) i * M + j];
                    C_ol[(size_t) i * M + j] = v;
                    C_ol[(size_t) j * M + i] = v;
                }
            }

            /* Project C_ol into exact orthogonal complement of Q_CL: P_perp C_ol P_perp */
            if (k_cl > 0u)
            {
                double *P_perp = (double *) calloc((size_t) M * M, sizeof(double));
                double *W_tmp  = (double *) calloc((size_t) M * M, sizeof(double));
                if (P_perp && W_tmp)
                {
                    for (uint32_t i = 0; i < M; i++)
                    {
                        for (uint32_t j = 0; j < M; j++)
                        {
                            double qdot = 0.0;
                            for (uint32_t c = 0; c < k_cl; c++)
                            {
                                qdot += Q_cand[(size_t) i * M + c] * Q_cand[(size_t) j * M + c];
                            }
                            P_perp[(size_t) i * M + j] = ((i == j) ? 1.0 : 0.0) - qdot;
                        }
                    }
#ifdef HAVE_BLAS
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) M, (int) M,
                                (int) M, 1.0, P_perp, (int) M, C_ol, (int) M, 0.0, W_tmp, (int) M);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) M, (int) M,
                                (int) M, 1.0, W_tmp, (int) M, P_perp, (int) M, 0.0, C_ol, (int) M);
#else
                    for (uint32_t i = 0; i < M; i++)
                    {
                        for (uint32_t j = 0; j < M; j++)
                        {
                            double s = 0.0;
                            for (uint32_t k = 0; k < M; k++)
                            {
                                s += P_perp[(size_t) i * M + k] * C_ol[(size_t) k * M + j];
                            }
                            W_tmp[(size_t) i * M + j] = s;
                        }
                    }
                    for (uint32_t i = 0; i < M; i++)
                    {
                        for (uint32_t j = 0; j < M; j++)
                        {
                            double s = 0.0;
                            for (uint32_t k = 0; k < M; k++)
                            {
                                s += W_tmp[(size_t) i * M + k] * P_perp[(size_t) k * M + j];
                            }
                            C_ol[(size_t) i * M + j] = s;
                        }
                    }
#endif
                    for (uint32_t i = 0; i < M; i++)
                    {
                        for (uint32_t j = i + 1u; j < M; j++)
                        {
                            double v                 = 0.5 * (C_ol[(size_t) i * M + j] +
                                                              C_ol[(size_t) j * M + i]);
                            C_ol[(size_t) i * M + j] = v;
                            C_ol[(size_t) j * M + i] = v;
                        }
                    }
                }
                free(W_tmp);
                free(P_perp);
            }

            info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', (lapack_int) M, C_ol,
                                  (lapack_int) M, eigv);
            if (info == 0)
            {
                uint32_t n_rem = M - k_cl;
                for (uint32_t c = 0; c < n_rem; c++)
                {
                    uint32_t ecol = M - 1u - c;
                    for (uint32_t r = 0; r < M; r++)
                    {
                        Q_cand[(size_t) r * M + (k_cl + c)] = C_ol[(size_t) r * M + ecol];
                    }
                }
            }
            else
            {
                for (uint32_t c = k_cl; c < M; c++)
                {
                    Q_cand[(size_t) c * M + c] = 1.0;
                }
            }
        }
        else
        {
            /* Identity completion in complement of Q_CL (minimal rotation when psol_pca=OFF) */
            for (uint32_t c = k_cl; c < M; c++)
            {
                for (uint32_t r = 0; r < M; r++)
                {
                    Q_cand[(size_t) r * M + c] = (r == c) ? 1.0 : 0.0;
                }
            }
        }
    }

    orthonormalize_cols(Q_cand, M);

    /* Canonicalize signs on first solve or align to Q_prev with hysteresis */
    double drift = 1.0;
    if (has_prev)
    {
        if (k_cl > 0u)
        {
            align_block_to_prev(Q_cand, Q_io, M, 0u, k_cl);
        }
        align_block_to_prev(Q_cand, Q_io, M, k_cl, M);

        double diag_sum = 0.0;
        for (uint32_t c = 0; c < M; c++)
        {
            double dot = 0.0;
            for (uint32_t r = 0; r < M; r++)
            {
                dot += (double) Q_io[(size_t) r * M + c] * Q_cand[(size_t) r * M + c];
            }
            diag_sum += fabs(dot);
        }
        drift = 1.0 - (diag_sum / (double) M);
        if (drift < 0.0) drift = 0.0;
    }
    else
    {
        for (uint32_t c = 0; c < M; c++)
        {
            double max_a = 0.0, max_v = 1.0;
            for (uint32_t r = 0; r < M; r++)
            {
                double v = Q_cand[(size_t) r * M + c];
                if (fabs(v) > max_a)
                {
                    max_a = fabs(v);
                    max_v = v;
                }
            }
            if (max_v < 0.0)
            {
                for (uint32_t r = 0; r < M; r++)
                {
                    Q_cand[(size_t) r * M + c] = -Q_cand[(size_t) r * M + c];
                }
            }
        }
    }
    diag_out->drift = (float) drift;

    /* Decide whether to swap Q (respecting hysteresis & k_cl==0 white-noise hold) */
    int do_swap = 0;
    if (!has_prev)
    {
        /* On first solve, only rotate away from identity if k_cl > 0 or psol_pca enabled */
        do_swap = (k_cl > 0u || cfg->psol_pca);
        if (!do_swap)
        {
            /* Keep exact identity on pure white noise */
            memset(Q_io, 0, sizeof(float) * M * M);
            memset(A_in_io, 0, sizeof(float) * M * M);
            memset(A_out_io, 0, sizeof(float) * M * M);
            for (uint32_t i = 0; i < M; i++)
            {
                Q_io[(size_t) i * M + i]     = 1.0f;
                A_in_io[(size_t) i * M + i]  = 1.0f;
                A_out_io[(size_t) i * M + i] = 1.0f;
            }
        }
    }
    else if (cfg->allow_q_swap && drift >= (double) cfg->swap_thresh)
    {
        do_swap = 1;
    }

    if (do_swap)
    {
        /* Build A_in = Q^T * diag(s), A_out = diag(1/s) * Q */
        double err2 = 0.0;
        for (uint32_t i = 0; i < M; i++)
        {
            for (uint32_t j = 0; j < M; j++)
            {
                Q_io[(size_t) i * M + j]     = (float) Q_cand[(size_t) i * M + j];
                A_in_io[(size_t) j * M + i]  = (float) (Q_cand[(size_t) i * M + j] * scale_s[i]);
                A_out_io[(size_t) i * M + j] = (float) (Q_cand[(size_t) i * M + j] / scale_s[i]);
            }
        }
        /* Verify invertibility ||A_in * A_out - I||_F / sqrt(M) */
        for (uint32_t i = 0; i < M; i++)
        {
            for (uint32_t j = 0; j < M; j++)
            {
                double s = 0.0;
                for (uint32_t k = 0; k < M; k++)
                {
                    s += (double) A_in_io[(size_t) i * M + k] *
                         (double) A_out_io[(size_t) k * M + j];
                }
                double d = s - ((i == j) ? 1.0 : 0.0);
                err2 += d * d;
            }
        }
        diag_out->orth_err  = (float) sqrt(err2 / (double) M);
        diag_out->q_swapped = 1;
    }

    /* 4. Selective Spectral-Line-Gated & OOS-Validated AR(P) Notch in active A_in basis */
    memset(params_out, 0, sizeof(float) * (size_t) M * CMODES_PSTRIDE);
    for (uint32_t j = 0; j < M; j++)
    {
        float *prow = &params_out[(size_t) j * CMODES_PSTRIDE];
        if (mopt_ga_opt != NULL)
        {
            prow[0] = mopt_ga_opt[j];
            prow[1] = mopt_ga_opt[M + j];
        }
        else
        {
            prow[0] = 0.0f; /* inherit modalopt outer mg projected into rotated basis */
            prow[1] = 0.0f; /* inherit modalopt outer mm projected into rotated basis */
        }
        prow[2] = 0.0f; /* alpha_ar = 0 by default (safe bypass) */
        prow[3] = cfg->pf_active ? 1.0f : 0.0f;
    }

    if (nbnotch > 0u && T > P + 64u)
    {
        /* Project raw outer x_ol and x_cl into active rotated basis for leading nbnotch channels */
        double *Z_ol  = (double *) calloc((size_t) T * nbnotch, sizeof(double));
        double *Z_tgt = (double *) calloc((size_t) T * nbnotch, sizeof(double));
        if (Z_ol && Z_tgt)
        {
#pragma omp parallel for schedule(static)
            for (uint32_t j = 0; j < nbnotch; j++)
            {
                const float *arow = &A_in_io[(size_t) j * M];
                for (uint32_t t = 0; t < T; t++)
                {
                    const float *xo = &x_ol[(size_t) t * M];
                    const float *xc = &x_cl[(size_t) t * M];
                    double       so = 0.0, sc = 0.0;
                    for (uint32_t i = 0; i < M; i++)
                    {
                        double a = (double) arow[i];
                        so += a * (double) xo[i];
                        sc += a * (double) xc[i];
                    }
                    Z_ol[(size_t) t * nbnotch + j]  = so;
                    Z_tgt[(size_t) t * nbnotch + j] = cfg->pf_active ? sc : so;
                }
            }

            uint32_t d_int  = (uint32_t) floor(lat);
            double   d_frac = lat - (double) d_int;
            if (d_int < 1u) d_int = 1u;
            uint32_t t_beg = P - 1u;
            uint32_t t_end = (T > d_int + 2u) ? (T - d_int - 1u) : t_beg;
            uint32_t n_s   = (t_end > t_beg) ? (t_end - t_beg) : 0u;
            uint32_t n_tr  = (uint32_t) (0.65 * (double) n_s);
            uint32_t n_va  = (n_s > n_tr) ? (n_s - n_tr) : 0u;

            double   max_db_all = 0.0;
            uint32_t n_act_n    = 0u;
            double   vr_sum     = 0.0;

            if (n_tr >= P + 32u && n_va >= 64u)
            {
                uint32_t nfft_v = 512u;
                while (nfft_v > T / 2u && nfft_v > 64u)
                {
                    nfft_v >>= 1u;
                }
                uint32_t nf_v = nfft_v / 2u + 1u;

                double *z_col   = (double *) malloc(sizeof(double) * T);
                double *y_col   = (double *) malloc(sizeof(double) * T);
                double *hp_tmp  = (double *) malloc(sizeof(double) * T);
                double *psd_v   = (double *) malloc(sizeof(double) * nf_v);
                double *G_mat   = (double *) malloc(sizeof(double) * P * P);
                double *rhs_vec = (double *) malloc(sizeof(double) * P);

                if (z_col && y_col && hp_tmp && psd_v && G_mat && rhs_vec)
                {
                    double f_search_lo = fmax(5.0, 0.5 * (double) cfg->cl_hp_hz);
                    for (uint32_t j = 0; j < nbnotch; j++)
                    {
                        double mu_z = 0.0, mu_y = 0.0;
                        for (uint32_t t = 0; t < T; t++)
                        {
                            z_col[t] = Z_ol[(size_t) t * nbnotch + j];
                            y_col[t] = Z_tgt[(size_t) t * nbnotch + j];
                            mu_z    += z_col[t];
                            mu_y    += y_col[t];
                        }
                        mu_z /= (double) T;
                        mu_y /= (double) T;
                        for (uint32_t t = 0; t < T; t++)
                        {
                            z_col[t] -= mu_z;
                            y_col[t] -= mu_y;
                        }

                        /* In integrator-only mode, high-pass target above 5 Hz so feedforward
                         * notch targets vibrations without fighting integrator DC tracking. */
                        if (!cfg->pf_active)
                        {
                            butter_hp2_filtfilt(y_col, T, 5.0, fs_hz, hp_tmp, y_col);
                            memcpy(y_col, hp_tmp, sizeof(double) * T);
                        }

                        /* GATE 1: Narrowband spectral-line excess > vib_snr_db */
                        compute_welch_psd(y_col, T, nfft_v, psd_v);
                        double line_db = measure_line_excess_db(psd_v, nfft_v, fs_hz, f_search_lo);
                        if (line_db > max_db_all)
                        {
                            max_db_all = line_db;
                        }
                        if (line_db < (double) cfg->vib_snr_db)
                        {
                            continue;
                        }

                        /* Fit causal ridge AR(P) on Fold 1 [t_beg .. t_beg + n_tr - 1] */
                        memset(G_mat, 0, sizeof(double) * P * P);
                        memset(rhs_vec, 0, sizeof(double) * P);
                        for (uint32_t s = 0; s < n_tr; s++)
                        {
                            uint32_t t = t_beg + s;
                            double   yt = (1.0 - d_frac) * y_col[t + d_int] +
                                          d_frac * y_col[t + d_int + 1u];
                            for (uint32_t a = 0; a < P; a++)
                            {
                                double za = z_col[t - a];
                                rhs_vec[a] += za * yt;
                                for (uint32_t b = a; b < P; b++)
                                {
                                    G_mat[(size_t) a * P + b] += za * z_col[t - b];
                                }
                            }
                        }
                        double tr = 0.0;
                        for (uint32_t a = 0; a < P; a++)
                        {
                            tr += G_mat[(size_t) a * P + a];
                            for (uint32_t b = a + 1u; b < P; b++)
                            {
                                G_mat[(size_t) b * P + a] = G_mat[(size_t) a * P + b];
                            }
                        }
                        if (!(tr > 1.0e-18))
                        {
                            continue;
                        }
                        double reg = ((cfg->ar_reg > 1.0e-4f) ? (double) cfg->ar_reg : 0.02) *
                                     (tr / (double) P);
                        for (uint32_t a = 0; a < P; a++)
                        {
                            G_mat[(size_t) a * P + a] += reg;
                        }

                        lapack_int cinfo =
                            LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', (lapack_int) P, G_mat,
                                           (lapack_int) P);
                        if (cinfo == 0)
                        {
                            cinfo = LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'U', (lapack_int) P, 1, G_mat,
                                                   (lapack_int) P, rhs_vec, 1);
                        }
                        if (cinfo != 0)
                        {
                            continue;
                        }

                        /* Zero-DC projection on integrator feedforward + L2 norm safety cap */
                        if (!cfg->pf_active)
                        {
                            double wmean = 0.0;
                            for (uint32_t a = 0; a < P; a++) wmean += rhs_vec[a];
                            wmean /= (double) P;
                            for (uint32_t a = 0; a < P; a++) rhs_vec[a] -= wmean;
                        }
                        double wnorm2 = 0.0;
                        for (uint32_t a = 0; a < P; a++)
                        {
                            wnorm2 += rhs_vec[a] * rhs_vec[a];
                        }
                        if (wnorm2 > 6.25)
                        {
                            double sc = 2.5 / sqrt(wnorm2);
                            for (uint32_t a = 0; a < P; a++) rhs_vec[a] *= sc;
                        }

                        /* GATE 2: Held-out Fold-2 causal OOS validation + optimal shrinkage */
                        double yy = 0.0, yh = 0.0, hh = 0.0;
                        for (uint32_t s = n_tr; s < n_s; s++)
                        {
                            uint32_t t  = t_beg + s;
                            double   yt = (1.0 - d_frac) * y_col[t + d_int] +
                                          d_frac * y_col[t + d_int + 1u];
                            double pred = 0.0;
                            for (uint32_t a = 0; a < P; a++)
                            {
                                pred += rhs_vec[a] * z_col[t - a];
                            }
                            yy += yt * yt;
                            yh += yt * pred;
                            hh += pred * pred;
                        }
                        if (!(yy > 1.0e-18 && hh > 1.0e-18 && yh > 0.0))
                        {
                            continue;
                        }
                        double alpha_opt = yh / hh;
                        if (alpha_opt > 1.0) alpha_opt = 1.0;
                        if (alpha_opt < 0.0) alpha_opt = 0.0;

                        double mse_opt = yy - 2.0 * alpha_opt * yh + alpha_opt * alpha_opt * hh;
                        double vr      = (yy - mse_opt) / yy;
                        if (vr < (double) cfg->oos_gain_min)
                        {
                            continue;
                        }

                        /* Both gates passed: populate active rotated notch row */
                        float *prow = &params_out[(size_t) j * CMODES_PSTRIDE];
                        prow[2]     = (float) alpha_opt;
                        for (uint32_t a = 0; a < P; a++)
                        {
                            prow[4u + a] = (float) rhs_vec[a];
                        }
                        n_act_n++;
                        vr_sum += 100.0 * vr;
                    }
                }
                free(rhs_vec);
                free(G_mat);
                free(psd_v);
                free(hp_tmp);
                free(y_col);
                free(z_col);
            }

            diag_out->max_vib_db     = (float) max_db_all;
            diag_out->n_notch_active = n_act_n;
            diag_out->notch_vr_pct   = (n_act_n > 0u) ? (float) (vr_sum / (double) n_act_n) : 0.0f;
        }
        free(Z_tgt);
        free(Z_ol);
    }

    free(sigma_n);
    free(scale_s);
    free(Y_ol);
    free(Y_cl_hp);
    free(C_cl);
    free(C_ol);
    free(Q_cand);
    free(eigv);
    return 0;
}
