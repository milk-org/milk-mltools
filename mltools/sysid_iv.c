// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    sysid_iv.c
 * @brief   Exposure-overlap alignment, Stage-2 dynamic DM kernel, Differenced Lagged-A 2SLS,
 *          circular moving-block bootstrap, and multivariate Lagged-A level-IV solver.
 */

// MILK_CMAKE_MANDATE_CFITSIO
// MILK_CMAKE_MANDATE_BLAS
// MILK_CMAKE_MANDATE_LAPACKE

#include "sysid_iv.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "milk_blas_lapacke.h"
#include "ao_math.h"
#include "tlm_fileset.h"

#define IV_MAX_NLAG 32

/* ---------------------------------------------------------------------------
 * Small numeric & sorting helpers
 * --------------------------------------------------------------------------- */

static int cmp_f64_asc(const void *a, const void *b)
{
    double va = *(const double *) a;
    double vb = *(const double *) b;
    return (va > vb) - (va < vb);
}

static int cmp_i64_asc(const void *a, const void *b)
{
    int64_t va = *(const int64_t *) a;
    int64_t vb = *(const int64_t *) b;
    return (va > vb) - (va < vb);
}

static double median_f64(const double *arr, size_t n)
{
    if (n == 0)
    {
        return 0.0;
    }
    double *tmp = (double *) malloc(n * sizeof(double));
    if (tmp == NULL)
    {
        return 0.0;
    }
    size_t nf = 0;
    for (size_t i = 0; i < n; i++)
    {
        if (isfinite(arr[i]))
        {
            tmp[nf++] = arr[i];
        }
    }
    double out = 0.0;
    if (nf > 0)
    {
        qsort(tmp, nf, sizeof(double), cmp_f64_asc);
        if ((nf & 1u) != 0u)
        {
            out = tmp[nf / 2];
        }
        else
        {
            out = 0.5 * (tmp[nf / 2 - 1] + tmp[nf / 2]);
        }
    }
    free(tmp);
    return out;
}

static int64_t mode_i64(const int64_t *arr, size_t n, double *frac_out)
{
    if (n == 0)
    {
        if (frac_out != NULL)
        {
            *frac_out = 0.0;
        }
        return 0;
    }
    int64_t *tmp = (int64_t *) malloc(n * sizeof(int64_t));
    if (tmp == NULL)
    {
        if (frac_out != NULL)
        {
            *frac_out = 0.0;
        }
        return arr[0];
    }
    memcpy(tmp, arr, n * sizeof(int64_t));
    qsort(tmp, n, sizeof(int64_t), cmp_i64_asc);

    int64_t best_val = tmp[0];
    size_t  best_cnt = 1;
    size_t  cur_cnt  = 1;
    for (size_t i = 1; i < n; i++)
    {
        if (tmp[i] == tmp[i - 1])
        {
            cur_cnt++;
        }
        else
        {
            if (cur_cnt > best_cnt)
            {
                best_cnt = cur_cnt;
                best_val = tmp[i - 1];
            }
            cur_cnt = 1;
        }
    }
    if (cur_cnt > best_cnt)
    {
        best_cnt = cur_cnt;
        best_val = tmp[n - 1];
    }
    free(tmp);
    if (frac_out != NULL)
    {
        *frac_out = (double) best_cnt / (double) n;
    }
    return best_val;
}

static size_t lower_bound_f64(const double *arr, size_t n, double val)
{
    size_t lo = 0;
    size_t hi = n;
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < val)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

static size_t nearest_idx_f64(const double *arr, size_t n, double val)
{
    if (n <= 1)
    {
        return 0;
    }
    size_t i1 = lower_bound_f64(arr, n, val);
    if (i1 == 0)
    {
        return 0;
    }
    if (i1 >= n)
    {
        return n - 1;
    }
    size_t i0 = i1 - 1;
    return (fabs(arr[i1] - val) < fabs(arr[i0] - val)) ? i1 : i0;
}

static double median_dt_f64(const double *t, size_t n)
{
    if (n < 2)
    {
        return 0.0;
    }
    double *dt = (double *) malloc((n - 1) * sizeof(double));
    if (dt == NULL)
    {
        return (t[n - 1] - t[0]) / (double) (n - 1);
    }
    for (size_t i = 0; i + 1 < n; i++)
    {
        dt[i] = t[i + 1] - t[i];
    }
    double med = median_f64(dt, n - 1);
    free(dt);
    return med;
}

static size_t count_counter_gaps(const MILK_TLM_ROW *rows, size_t n)
{
    if (rows == NULL || n < 2)
    {
        return 0;
    }
    size_t gaps = 0;
    for (size_t i = 1; i < n; i++)
    {
        int64_t dc = (int64_t) rows[i].cnt0 - (int64_t) rows[i - 1].cnt0;
        if (dc != 1)
        {
            gaps++;
        }
    }
    return gaps;
}

static void add_rel_diag_ridge(double *S, size_t d, double reg)
{
    double tr = 0.0;
    for (size_t i = 0; i < d; i++)
    {
        tr += fabs(S[i * d + i]);
    }
    double avg   = (d > 0) ? (tr / (double) d) : 1.0;
    double floor = 1e-12 * ((avg > 0.0) ? avg : 1.0);
    if (floor < 1e-18)
    {
        floor = 1e-18;
    }
    for (size_t i = 0; i < d; i++)
    {
        double di = fabs(S[i * d + i]);
        S[i * d + i] += reg * ((di > floor) ? di : floor);
    }
}

static int solve_spd_inplace(double *S, size_t d, size_t nrhs, double *rhs)
{
    double *copy = (double *) malloc(d * d * sizeof(double));
    if (copy == NULL)
    {
        return -1;
    }
    memcpy(copy, S, d * d * sizeof(double));
    lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', (lapack_int) d, (lapack_int) nrhs, copy,
                                    (lapack_int) d, rhs, (lapack_int) nrhs);
    if (info != 0)
    {
        double tr = 0.0;
        for (size_t i = 0; i < d; i++)
        {
            tr += fabs(S[i * d + i]);
        }
        double jit = 1e-6 * ((d > 0 && tr > 0.0) ? (tr / (double) d) : 1.0);
        memcpy(copy, S, d * d * sizeof(double));
        for (size_t i = 0; i < d; i++)
        {
            copy[i * d + i] += jit;
        }
        info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', (lapack_int) d, (lapack_int) nrhs, copy,
                             (lapack_int) d, rhs, (lapack_int) nrhs);
    }
    free(copy);
    return (int) info;
}

static void transpose_mat(const double *src, size_t rows, size_t cols, double *dst)
{
    for (size_t r = 0; r < rows; r++)
    {
        for (size_t c = 0; c < cols; c++)
        {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

static uint64_t xorshift64star(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

/* ---------------------------------------------------------------------------
 * 1. Stage-2 dynamic DM impulse kernel (`H_diag.fits` / `H_mimo.fits`)
 * --------------------------------------------------------------------------- */

errno_t mlt_dm_kernel_load(const char *spec, mlt_dm_kernel *kern)
{
    memset(kern, 0, sizeof(*kern));
    if (spec == NULL || spec[0] == '\0')
    {
        return RETURN_SUCCESS;
    }
    float   *raw = NULL;
    uint32_t nx  = 0;
    uint32_t ny  = 0;
    uint32_t nz  = 0;
    if (mlt_load_array_f32(spec, NULL, &raw, &nx, &ny, &nz) != RETURN_SUCCESS)
    {
        fprintf(stderr, "ERROR: mlt.sysid failed to load dm_kernel '%s'\n", spec);
        return RETURN_FAILURE;
    }

    size_t ntot = (size_t) nx * (size_t) ny * (size_t) nz;
    if (ntot == 0)
    {
        free(raw);
        fprintf(stderr, "ERROR: dm_kernel '%s' is empty\n", spec);
        return RETURN_FAILURE;
    }

    if (nz > 1u)
    {
        if (nx != ny)
        {
            free(raw);
            fprintf(stderr, "ERROR: 3D dm_kernel '%s' must be square [M,M,L], got [%u,%u,%u]\n",
                    spec, nx, ny, nz);
            return RETURN_FAILURE;
        }
        kern->mode  = 3;
        kern->nmode = (size_t) nx;
        kern->ntaps = (size_t) nz;
    }
    else if (ny > 1u)
    {
        kern->mode  = (nx == 1u) ? 1 : 2;
        kern->nmode = (size_t) nx;
        kern->ntaps = (size_t) ny;
    }
    else
    {
        kern->mode  = 1;
        kern->nmode = 1;
        kern->ntaps = (size_t) nx;
    }

    kern->data = (double *) malloc(ntot * sizeof(double));
    if (kern->data == NULL)
    {
        free(raw);
        memset(kern, 0, sizeof(*kern));
        return RETURN_FAILURE;
    }
    for (size_t i = 0; i < ntot; i++)
    {
        double v      = (double) raw[i];
        kern->data[i] = isfinite(v) ? v : 0.0;
    }
    free(raw);

    /* Compute diagonal impulse centroid latency [WFS B frames]. */
    double num = 0.0;
    double den = 0.0;
    for (size_t l = 0; l < kern->ntaps; l++)
    {
        double h_mean = 0.0;
        if (kern->mode == 1)
        {
            h_mean = kern->data[l];
        }
        else if (kern->mode == 2)
        {
            for (size_t m = 0; m < kern->nmode; m++)
            {
                h_mean += kern->data[l * kern->nmode + m];
            }
            h_mean /= (double) kern->nmode;
        }
        else
        {
            size_t mm = kern->nmode;
            for (size_t m = 0; m < mm; m++)
            {
                h_mean += kern->data[l * mm * mm + m * mm + m];
            }
            h_mean /= (double) mm;
        }
        num += (double) l * h_mean;
        den += h_mean;
    }
    kern->centroid_fr = (fabs(den) > 1e-9) ? (num / den) : 2.0;
    return RETURN_SUCCESS;
}

void mlt_dm_kernel_free(mlt_dm_kernel *kern)
{
    if (kern != NULL)
    {
        free(kern->data);
        memset(kern, 0, sizeof(*kern));
    }
}

static void apply_dm_eff(const double        *D,
                         size_t               nD,
                         size_t               dD,
                         const int64_t       *kD,
                         size_t               nB,
                         const mlt_dm_kernel *kern,
                         double               lat_2tap,
                         double              *Deff_out,
                         uint8_t             *valid_out)
{
    int     use_k = (kern != NULL && kern->mode > 0 && kern->ntaps > 0);
    double  lat   = (lat_2tap >= 0.0) ? lat_2tap : (use_k ? kern->centroid_fr : 2.0);
    int64_t L2    = (int64_t) floor(lat);
    double  frac  = lat - (double) L2;
    double  w0    = 1.0 - frac;
    double  w1    = frac;

    int64_t max_lag = use_k ? (int64_t) (kern->ntaps - 1) : (L2 + ((w1 > 1e-12) ? 1 : 0));
    if (use_k && kern->mode >= 2 && kern->nmode < dD)
    {
        int64_t fb_lag = L2 + ((w1 > 1e-12) ? 1 : 0);
        if (fb_lag > max_lag)
        {
            max_lag = fb_lag;
        }
    }

    size_t k;
#pragma omp parallel for schedule(static) if (nB * dD > 16384)
    for (k = 0; k < nB; k++)
    {
        int64_t kd  = kD[k];
        double *dst = Deff_out + k * dD;
        if (kd - max_lag < 0 || kd >= (int64_t) nD)
        {
            valid_out[k] = 0;
            memset(dst, 0, dD * sizeof(double));
            continue;
        }
        valid_out[k] = 1;

        if (!use_k)
        {
            const double *d0 = D + (size_t) (kd - L2) * dD;
            if (w1 > 1e-12)
            {
                const double *d1 = D + (size_t) (kd - L2 - 1) * dD;
                for (size_t m = 0; m < dD; m++)
                {
                    dst[m] = w0 * d0[m] + w1 * d1[m];
                }
            }
            else
            {
                memcpy(dst, d0, dD * sizeof(double));
            }
            continue;
        }

        size_t L = kern->ntaps;
        if (kern->mode == 1)
        {
            memset(dst, 0, dD * sizeof(double));
            for (size_t l = 0; l < L; l++)
            {
                double        hl = kern->data[l];
                const double *dl = D + (size_t) (kd - (int64_t) l) * dD;
                for (size_t m = 0; m < dD; m++)
                {
                    dst[m] += hl * dl[m];
                }
            }
        }
        else if (kern->mode == 2)
        {
            size_t mk = (kern->nmode < dD) ? kern->nmode : dD;
            memset(dst, 0, mk * sizeof(double));
            for (size_t l = 0; l < L; l++)
            {
                const double *hl = kern->data + l * kern->nmode;
                const double *dl = D + (size_t) (kd - (int64_t) l) * dD;
                for (size_t m = 0; m < mk; m++)
                {
                    dst[m] += hl[m] * dl[m];
                }
            }
            if (mk < dD)
            {
                const double *d0 = D + (size_t) (kd - L2) * dD;
                const double *d1 = (w1 > 1e-12) ? (D + (size_t) (kd - L2 - 1) * dD) : d0;
                for (size_t m = mk; m < dD; m++)
                {
                    dst[m] = w0 * d0[m] + w1 * d1[m];
                }
            }
        }
        else
        {
            size_t mk = (kern->nmode < dD) ? kern->nmode : dD;
            size_t mm = kern->nmode;
            memset(dst, 0, mk * sizeof(double));
            for (size_t l = 0; l < L; l++)
            {
                const double *Hl = kern->data + l * mm * mm;
                const double *dl = D + (size_t) (kd - (int64_t) l) * dD;
                for (size_t r = 0; r < mk; r++)
                {
                    const double *row = Hl + r * mm;
                    double        acc = 0.0;
                    for (size_t c = 0; c < mk; c++)
                    {
                        acc += row[c] * dl[c];
                    }
                    dst[r] += acc;
                }
            }
            if (mk < dD)
            {
                const double *d0 = D + (size_t) (kd - L2) * dD;
                const double *d1 = (w1 > 1e-12) ? (D + (size_t) (kd - L2 - 1) * dD) : d0;
                for (size_t m = mk; m < dD; m++)
                {
                    dst[m] = w0 * d0[m] + w1 * d1[m];
                }
            }
        }
    }
}

/* ---------------------------------------------------------------------------
 * 2. Exposure-overlap window selection & averaging (`ALGORITHM.md` Step 3)
 * --------------------------------------------------------------------------- */

static int on_a_edges(double s_b, double eA0, double per_a, double per_b, int64_t first, int64_t n)
{
    const double tol = 1e-3;
    double       r   = (double) n * per_b / per_a;
    double       p   = (s_b + (double) first * per_b - eA0) / per_a;
    return (fabs(r - round(r)) < tol) && (fabs(p - round(p)) < tol);
}

static void choose_windows(double   eA0,
                           double   per_a,
                           double   eB0,
                           double   per_b,
                           int64_t  n_b_ovr,
                           int64_t  anchor_ovr,
                           int64_t *first_out,
                           int64_t *n_out,
                           int     *cut_out)
{
    const double tol   = 1e-3;
    double       s_b   = eB0 - per_b;
    int64_t      n_min = (per_a <= per_b * (1.0 + tol)) ? 1 : 2;
    int64_t      n_cut = (int64_t) ceil(2.0 * per_a / per_b - tol);
    if (n_cut < 2)
    {
        n_cut = 2;
    }

    int64_t n_lo = (n_b_ovr > 0) ? n_b_ovr : n_min;
    int64_t n_hi = (n_b_ovr > 0) ? n_b_ovr : n_cut;

    for (int64_t n = n_lo; n <= n_hi; n++)
    {
        if (n_b_ovr <= 0 && (double) n * per_b <= per_a * (1.0 - tol))
        {
            continue;
        }
        if (anchor_ovr >= 0)
        {
            int64_t first = anchor_ovr % n;
            if (on_a_edges(s_b, eA0, per_a, per_b, first, n))
            {
                *first_out = first;
                *n_out     = n;
                *cut_out   = 0;
                return;
            }
        }
        else
        {
            for (int64_t first = 0; first < n; first++)
            {
                if (on_a_edges(s_b, eA0, per_a, per_b, first, n))
                {
                    *first_out = first;
                    *n_out     = n;
                    *cut_out   = 0;
                    return;
                }
            }
        }
    }

    int64_t n_use = (n_b_ovr > 0) ? n_b_ovr : n_cut;
    *first_out    = (anchor_ovr >= 0) ? (anchor_ovr % n_use) : 0;
    *n_out        = n_use;
    *cut_out      = 1;
}

static errno_t overlap_average(const double *vals,
                               size_t        nA,
                               size_t        dA,
                               const double *f_end,
                               double        f_len,
                               const double *w0,
                               const double *w1,
                               size_t        nw,
                               int           order,
                               double       *out)
{
    double *mean  = (double *) calloc(dA, sizeof(double));
    double *v     = (double *) malloc(nA * dA * sizeof(double));
    double *cs    = (double *) calloc((nA + 1) * dA, sizeof(double));
    double *slope = (order == 1) ? (double *) calloc(nA * dA, sizeof(double)) : NULL;
    if (!mean || !v || !cs || (order == 1 && !slope))
    {
        free(mean);
        free(v);
        free(cs);
        free(slope);
        return RETURN_FAILURE;
    }

    for (size_t i = 0; i < nA; i++)
    {
        const double *row = vals + i * dA;
        for (size_t c = 0; c < dA; c++)
        {
            mean[c] += row[c];
        }
    }
    double inv_nA = 1.0 / (double) nA;
    for (size_t c = 0; c < dA; c++)
    {
        mean[c] *= inv_nA;
    }

    for (size_t i = 0; i < nA; i++)
    {
        const double *src  = vals + i * dA;
        double       *vdst = v + i * dA;
        const double *cprv = cs + i * dA;
        double       *cnxt = cs + (i + 1) * dA;
        for (size_t c = 0; c < dA; c++)
        {
            double dv = src[c] - mean[c];
            vdst[c]   = dv;
            cnxt[c]   = cprv[c] + dv;
        }
    }

    if (order == 1 && nA >= 3)
    {
        double inv_2l = 1.0 / (2.0 * f_len);
        for (size_t i = 1; i + 1 < nA; i++)
        {
            const double *vp  = v + (i + 1) * dA;
            const double *vm  = v + (i - 1) * dA;
            double       *slp = slope + i * dA;
            for (size_t c = 0; c < dA; c++)
            {
                slp[c] = (vp[c] - vm[c]) * inv_2l;
            }
        }
    }

    size_t w;
#pragma omp parallel for schedule(static) if (nw * dA > 16384)
    for (w = 0; w < nw; w++)
    {
        double t0 = w0[w];
        double t1 = w1[w];
        double dt = t1 - t0;
        if (dt <= 1e-15)
        {
            dt = f_len;
        }
        size_t k0 = lower_bound_f64(f_end, nA, t0);
        if (k0 >= nA)
        {
            k0 = nA - 1;
        }
        size_t k1 = lower_bound_f64(f_end, nA, t1);
        if (k1 >= nA)
        {
            k1 = nA - 1;
        }

        double x0 = t0 - (f_end[k0] - f_len);
        if (x0 < 0.0)
        {
            x0 = 0.0;
        }
        if (x0 > f_len)
        {
            x0 = f_len;
        }

        double x1 = t1 - (f_end[k1] - f_len);
        if (x1 < 0.0)
        {
            x1 = 0.0;
        }
        if (x1 > f_len)
        {
            x1 = f_len;
        }

        double        q0   = 0.5 * ((x0 - 0.5 * f_len) * (x0 - 0.5 * f_len) - 0.25 * f_len * f_len);
        double        q1   = 0.5 * ((x1 - 0.5 * f_len) * (x1 - 0.5 * f_len) - 0.25 * f_len * f_len);
        const double *cs0  = cs + k0 * dA;
        const double *cs1  = cs + k1 * dA;
        const double *v0   = v + k0 * dA;
        const double *v1   = v + k1 * dA;
        const double *sl0  = (order == 1) ? (slope + k0 * dA) : NULL;
        const double *sl1  = (order == 1) ? (slope + k1 * dA) : NULL;
        double       *dst  = out + w * dA;
        double        invd = 1.0 / dt;

        for (size_t c = 0; c < dA; c++)
        {
            double I0 = cs0[c] * f_len + v0[c] * x0 + ((order == 1) ? (sl0[c] * q0) : 0.0);
            double I1 = cs1[c] * f_len + v1[c] * x1 + ((order == 1) ? (sl1[c] * q1) : 0.0);
            dst[c]    = mean[c] + (I1 - I0) * invd;
        }
    }

    free(mean);
    free(v);
    free(cs);
    free(slope);
    return RETURN_SUCCESS;
}

/* ---------------------------------------------------------------------------
 * 3. Core QR-2SLS solver & psi projection
 * --------------------------------------------------------------------------- */

/*
 * Solve y ~ X * beta instrumented by Z via QR factorization of Z:
 *   y: length T
 *   X: T x p (row-major, p <= 6)
 *   Z: T x K (row-major, K <= IV_MAX_NLAG)
 * Optionally computes usable_frac for p == 2 (`X = [dP, dD]`).
 */
static int solve_tsls_qr(const double *y,
                         const double *X,
                         const double *Z,
                         size_t        T,
                         size_t        p,
                         size_t        K,
                         double       *beta_out,
                         double       *usable_out)
{
    if (T <= K + p || K < p || p == 0 || p > 6 || K > IV_MAX_NLAG)
    {
        return -1;
    }

    /* Column-major buffers for LAPACKE_dgeqrf / LAPACKE_dormqr. */
    double *Zc = (double *) malloc(T * K * sizeof(double));
    double *Xc = (double *) malloc(T * (p + 1) * sizeof(double));
    double  tau[IV_MAX_NLAG];
    if (!Zc || !Xc)
    {
        free(Zc);
        free(Xc);
        return -1;
    }

    for (size_t j = 0; j < K; j++)
    {
        double *col = Zc + j * T;
        for (size_t t = 0; t < T; t++)
        {
            col[t] = Z[t * K + j];
        }
    }
    for (size_t j = 0; j < p; j++)
    {
        double *col = Xc + j * T;
        for (size_t t = 0; t < T; t++)
        {
            col[t] = X[t * p + j];
        }
    }
    memcpy(Xc + p * T, y, T * sizeof(double));

    lapack_int m_l  = (lapack_int) T;
    lapack_int k_l  = (lapack_int) K;
    lapack_int np_l = (lapack_int) (p + 1);
    lapack_int info = LAPACKE_dgeqrf(LAPACK_COL_MAJOR, m_l, k_l, Zc, m_l, tau);
    if (info == 0)
    {
        info = LAPACKE_dormqr(LAPACK_COL_MAJOR, 'L', 'T', m_l, np_l, k_l, Zc, m_l, tau, Xc, m_l);
    }
    free(Zc);
    if (info != 0)
    {
        free(Xc);
        return -1;
    }

    /* Top K rows of Xc hold U = Q^T X (cols 0..p-1) and v = Q^T y (col p). */
    double G[36];
    double rhs[6];
    for (size_t a = 0; a < p; a++)
    {
        const double *ua = Xc + a * T;
        for (size_t b = 0; b < p; b++)
        {
            const double *ub = Xc + b * T;
            double        s  = 0.0;
            for (size_t j = 0; j < K; j++)
            {
                s += ua[j] * ub[j];
            }
            G[a * p + b] = s;
        }
        const double *v = Xc + p * T;
        double        s = 0.0;
        for (size_t j = 0; j < K; j++)
        {
            s += ua[j] * v[j];
        }
        rhs[a] = s;
    }

    if (usable_out != NULL && p == 2)
    {
        double ph_ph = G[0];
        double ph_dh = G[1];
        double dh_dh = G[3];
        double d_e   = 0.0;
        for (size_t t = 0; t < T; t++)
        {
            double v = X[t * 2 + 1];
            d_e += v * v;
        }
        double dp2 = dh_dh - ((ph_ph > 1e-24) ? ((ph_dh * ph_dh) / ph_ph) : 0.0);
        if (dp2 < 0.0)
        {
            dp2 = 0.0;
        }
        *usable_out = (d_e > 1e-24) ? (dp2 / d_e) : 0.0;
    }

    free(Xc);

    if (p == 2)
    {
        double det = G[0] * G[3] - G[1] * G[2];
        if (fabs(det) < 1e-24)
        {
            beta_out[0] = 0.0;
            beta_out[1] = 0.0;
            return -1;
        }
        beta_out[0] = (G[3] * rhs[0] - G[1] * rhs[1]) / det;
        beta_out[1] = (-G[2] * rhs[0] + G[0] * rhs[1]) / det;
        return 0;
    }

    int rc = solve_spd_inplace(G, p, 1, rhs);
    if (rc != 0)
    {
        memset(beta_out, 0, p * sizeof(double));
        return -1;
    }
    memcpy(beta_out, rhs, p * sizeof(double));
    return 0;
}

/* Compute psi = Ac * (Ac'Ac + ridge * diag(Ac'Ac))^{-1} Ac' (Bc - Dc * g_start). */
static errno_t compute_psi_matrix(const double *Ac,
                                  const double *Bc,
                                  const double *Dc,
                                  size_t        N,
                                  size_t        dA,
                                  size_t        dB,
                                  size_t        dD,
                                  const double *g_start,
                                  double        ridge_a,
                                  double       *psi_out)
{
    size_t  d_diag = (dB < dD) ? dB : dD;
    double *Y      = (double *) malloc(N * dB * sizeof(double));
    double *Saa    = (double *) malloc(dA * dA * sizeof(double));
    double *W      = (double *) malloc(dA * dB * sizeof(double));
    if (!Y || !Saa || !W)
    {
        free(Y);
        free(Saa);
        free(W);
        return RETURN_FAILURE;
    }

    size_t t;
#pragma omp parallel for schedule(static) if (N * dB > 16384)
    for (t = 0; t < N; t++)
    {
        const double *br = Bc + t * dB;
        const double *dr = Dc + t * dD;
        double       *yr = Y + t * dB;
        for (size_t m = 0; m < dB; m++)
        {
            double g = (m < d_diag && g_start != NULL) ? g_start[m] : 0.75;
            yr[m]    = br[m] - ((m < d_diag) ? (g * dr[m]) : 0.0);
        }
    }

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dA, (int) dA, (int) N, 1.0, Ac,
                (int) dA, Ac, (int) dA, 0.0, Saa, (int) dA);
    add_rel_diag_ridge(Saa, dA, (ridge_a > 1e-12) ? ridge_a : 1e-2);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dA, (int) dB, (int) N, 1.0, Ac,
                (int) dA, Y, (int) dB, 0.0, W, (int) dB);

    int rc = solve_spd_inplace(Saa, dA, dB, W);
    if (rc != 0)
    {
        free(Y);
        free(Saa);
        free(W);
        return RETURN_FAILURE;
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) N, (int) dB, (int) dA, 1.0, Ac,
                (int) dA, W, (int) dB, 0.0, psi_out, (int) dB);

    free(Y);
    free(Saa);
    free(W);
    return RETURN_SUCCESS;
}

/* ---------------------------------------------------------------------------
 * 4. Passive multi-lag IV DM2 acting latency estimator (`dm_lag_fr < 0`)
 * --------------------------------------------------------------------------- */

static double estimate_dm_latency_iv(const double  *Aw_all,
                                     const double  *Bw_all,
                                     size_t         nw,
                                     size_t         dA,
                                     size_t         dB,
                                     const double  *D,
                                     size_t         nD,
                                     size_t         dD,
                                     const int64_t *kD,
                                     size_t         nB,
                                     int64_t        first_b,
                                     int64_t        nb_win,
                                     const uint8_t *ok_geom,
                                     int            lag0,
                                     int            nlag,
                                     double         iv_ridge_a)
{
    /* Probe candidate integer lags L = 1, 2, 3, 4 jointly, then refine winning pair (L*, L*+1). */
    const int n_cand  = 4;
    size_t    d_diag  = (dB < dD) ? dB : dD;
    double   *Deff_l  = (double *) malloc(nB * dD * sizeof(double));
    uint8_t  *val_l   = (uint8_t *) malloc(nB * sizeof(uint8_t));
    double   *Dw_all  = (double *) malloc((size_t) n_cand * nw * dD * sizeof(double));
    uint8_t  *ok_all  = (uint8_t *) malloc(nw * sizeof(uint8_t));
    if (!Deff_l || !val_l || !Dw_all || !ok_all)
    {
        free(Deff_l);
        free(val_l);
        free(Dw_all);
        free(ok_all);
        return 2.5;
    }
    memcpy(ok_all, ok_geom, nw * sizeof(uint8_t));

    for (int ci = 0; ci < n_cand; ci++)
    {
        double lat = (double) (ci + 1);
        apply_dm_eff(D, nD, dD, kD, nB, NULL, lat, Deff_l, val_l);
        double *Dw_c = Dw_all + (size_t) ci * nw * dD;
        for (size_t w = 0; w < nw; w++)
        {
            if (!ok_all[w])
            {
                continue;
            }
            size_t b0 = (size_t) first_b + w * (size_t) nb_win;
            int    ok = 1;
            for (int64_t j = 0; j < nb_win; j++)
            {
                if (!val_l[b0 + (size_t) j])
                {
                    ok = 0;
                    break;
                }
            }
            if (!ok)
            {
                ok_all[w] = 0;
                continue;
            }
            double *dst = Dw_c + w * dD;
            memset(dst, 0, dD * sizeof(double));
            double inv_nb = 1.0 / (double) nb_win;
            for (int64_t j = 0; j < nb_win; j++)
            {
                const double *src = Deff_l + (b0 + (size_t) j) * dD;
                for (size_t m = 0; m < dD; m++)
                {
                    dst[m] += inv_nb * src[m];
                }
            }
        }
    }
    free(Deff_l);
    free(val_l);

    size_t N = 0;
    for (size_t w = 0; w < nw; w++)
    {
        if (ok_all[w])
        {
            N++;
        }
    }
    if (N < (size_t) (lag0 + nlag + 32))
    {
        free(Dw_all);
        free(ok_all);
        return 2.5;
    }

    double *Ac   = (double *) malloc(N * dA * sizeof(double));
    double *Bc   = (double *) malloc(N * dB * sizeof(double));
    double *Dc_4 = (double *) malloc((size_t) n_cand * N * dD * sizeof(double));
    double *Dmid = (double *) malloc(N * dD * sizeof(double));
    double *psi  = (double *) malloc(N * dB * sizeof(double));
    if (!Ac || !Bc || !Dc_4 || !Dmid || !psi)
    {
        free(Dw_all);
        free(ok_all);
        free(Ac);
        free(Bc);
        free(Dc_4);
        free(Dmid);
        free(psi);
        return 2.5;
    }

    size_t idx = 0;
    for (size_t w = 0; w < nw; w++)
    {
        if (!ok_all[w])
        {
            continue;
        }
        memcpy(Ac + idx * dA, Aw_all + w * dA, dA * sizeof(double));
        memcpy(Bc + idx * dB, Bw_all + w * dB, dB * sizeof(double));
        for (int ci = 0; ci < n_cand; ci++)
        {
            memcpy(Dc_4 + ((size_t) ci * N + idx) * dD, Dw_all + ((size_t) ci * nw + w) * dD,
                   dD * sizeof(double));
        }
        idx++;
    }
    free(Dw_all);
    free(ok_all);

    /* Demean Ac, Bc, and each lag Dc_4[ci]. */
    for (size_t c = 0; c < dA; c++)
    {
        double mu = 0.0;
        for (size_t t = 0; t < N; t++)
        {
            mu += Ac[t * dA + c];
        }
        mu /= (double) N;
        for (size_t t = 0; t < N; t++)
        {
            Ac[t * dA + c] -= mu;
        }
    }
    for (size_t c = 0; c < dB; c++)
    {
        double mu = 0.0;
        for (size_t t = 0; t < N; t++)
        {
            mu += Bc[t * dB + c];
        }
        mu /= (double) N;
        for (size_t t = 0; t < N; t++)
        {
            Bc[t * dB + c] -= mu;
        }
    }
    for (int ci = 0; ci < n_cand; ci++)
    {
        double *Dc = Dc_4 + (size_t) ci * N * dD;
        for (size_t c = 0; c < dD; c++)
        {
            double mu = 0.0;
            for (size_t t = 0; t < N; t++)
            {
                mu += Dc[t * dD + c];
            }
            mu /= (double) N;
            for (size_t t = 0; t < N; t++)
            {
                Dc[t * dD + c] -= mu;
            }
        }
    }

    /* Seed psi with equal mix of lags 2 and 3 (indices 1 and 2). */
    const double *D2 = Dc_4 + 1 * N * dD;
    const double *D3 = Dc_4 + 2 * N * dD;
    for (size_t i = 0; i < N * dD; i++)
    {
        Dmid[i] = 0.5 * (D2[i] + D3[i]);
    }
    double *g0 = (double *) malloc(d_diag * sizeof(double));
    if (g0 == NULL)
    {
        free(Ac);
        free(Bc);
        free(Dc_4);
        free(Dmid);
        free(psi);
        return 2.5;
    }
    for (size_t m = 0; m < d_diag; m++)
    {
        g0[m] = 0.80;
    }
    (void) compute_psi_matrix(Ac, Bc, Dmid, N, dA, dB, dD, g0, iv_ridge_a, psi);
    free(g0);
    free(Dmid);

    size_t Nd  = N - 1;
    size_t t0  = (size_t) (lag0 + nlag);
    size_t T   = Nd - t0;
    size_t m0  = (d_diag >= 12) ? 2 : 0;
    size_t nm  = d_diag - m0;
    size_t K   = (size_t) nlag;
    /* Score each clean 2-lag IV pair (L, L+1) for L = 1, 2, 3 (no 4-lag collinearity). */
    double  best_score = -1e9;
    double  lat_est    = 2.5;
    double *g2_0       = (double *) calloc(nm, sizeof(double));
    double *g2_1       = (double *) calloc(nm, sizeof(double));
    double *y_buf      = (double *) malloc(T * sizeof(double));
    double *X_buf      = (double *) malloc(T * 3 * sizeof(double));
    double *Z_buf      = (double *) malloc(T * K * sizeof(double));
    double *dP_m       = (double *) malloc(Nd * sizeof(double));
    if (g2_0 && g2_1 && y_buf && X_buf && Z_buf && dP_m)
    {
        for (int p_i = 0; p_i < n_cand - 1; p_i++)
        {
            const double *Da = Dc_4 + (size_t) p_i * N * dD;
            const double *Db = Dc_4 + (size_t) (p_i + 1) * N * dD;
            for (size_t mi = 0; mi < nm; mi++)
            {
                size_t m = m0 + mi;
                for (size_t t = 0; t < Nd; t++)
                {
                    dP_m[t] = psi[(t + 1) * dB + m] - psi[t * dB + m];
                }
                for (size_t t = 0; t < T; t++)
                {
                    size_t td        = t0 + t;
                    y_buf[t]         = Bc[(td + 1) * dB + m] - Bc[td * dB + m];
                    X_buf[t * 3 + 0] = dP_m[td];
                    X_buf[t * 3 + 1] = Da[(td + 1) * dD + m] - Da[td * dD + m];
                    X_buf[t * 3 + 2] = Db[(td + 1) * dD + m] - Db[td * dD + m];
                    for (size_t j = 0; j < K; j++)
                    {
                        Z_buf[t * K + j] = dP_m[td - (size_t) lag0 - j];
                    }
                }
                double beta[3] = { 0.0, 0.0, 0.0 };
                if (solve_tsls_qr(y_buf, X_buf, Z_buf, T, 3, K, beta, NULL) == 0)
                {
                    g2_0[mi] = beta[1];
                    g2_1[mi] = beta[2];
                }
                else
                {
                    g2_0[mi] = 0.0;
                    g2_1[mi] = 0.0;
                }
            }
            double m_a = median_f64(g2_0, nm);
            double m_b = median_f64(g2_1, nm);
            /* Prefer high total positive gain while penalizing unphysical negative lags. */
            double neg_pen = ((m_a < 0.0) ? (-m_a) : 0.0) + ((m_b < 0.0) ? (-m_b) : 0.0);
            double score   = (m_a + m_b) - 2.0 * neg_pen;
            if (score > best_score && (m_a + m_b) > 0.05)
            {
                best_score  = score;
                double frac = m_b / (m_a + m_b);
                if (frac < 0.0)
                {
                    frac = 0.0;
                }
                if (frac > 1.0)
                {
                    frac = 1.0;
                }
                lat_est = (double) (p_i + 1) + frac;
            }
        }
    }

    free(g2_0);
    free(g2_1);
    free(y_buf);
    free(X_buf);
    free(Z_buf);
    free(dP_m);
    free(Ac);
    free(Bc);
    free(Dc_4);
    free(psi);
    return lat_est;
}

/* ---------------------------------------------------------------------------
 * 5. Public raw-stream exposure alignment (`mlt_iv_align_raw`)
 * --------------------------------------------------------------------------- */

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
                         mlt_iv_align_info      *info_out)
{
    double       *tA    = NULL;
    double       *tB    = NULL;
    double       *tD    = NULL;
    MILK_TLM_ROW *rowsA = NULL;
    MILK_TLM_ROW *rowsB = NULL;
    MILK_TLM_ROW *rowsD = NULL;
    size_t        nAt   = 0;
    size_t        nBt   = 0;
    size_t        nDt   = 0;
    int64_t       epA   = 0;
    int64_t       epB   = 0;
    int64_t       epD   = 0;

    if (mlt_load_timing_arg(a_t_spec, &tA, &rowsA, &nAt, &epA) != RETURN_SUCCESS ||
        mlt_load_timing_arg(b_t_spec, &tB, &rowsB, &nBt, &epB) != RETURN_SUCCESS ||
        mlt_load_timing_arg(d_t_spec, &tD, &rowsD, &nDt, &epD) != RETURN_SUCCESS)
    {
        free(tA);
        free(tB);
        free(tD);
        free(rowsA);
        free(rowsB);
        free(rowsD);
        return RETURN_FAILURE;
    }

    if (nAt != nA || nBt != nB || nDt != nD)
    {
        fprintf(stderr,
                "ERROR: mlt.sysid timing length mismatch: A(%zu/%zu) B(%zu/%zu) D(%zu/%zu)\n",
                nA, nAt, nB, nBt, nD, nDt);
        free(tA);
        free(tB);
        free(tD);
        free(rowsA);
        free(rowsB);
        free(rowsD);
        return RETURN_FAILURE;
    }

    mlt_dm_kernel kern;
    memset(&kern, 0, sizeof(kern));
    if (cfg->dm_kernel != NULL && cfg->dm_kernel[0] != '\0')
    {
        if (mlt_dm_kernel_load(cfg->dm_kernel, &kern) != RETURN_SUCCESS)
        {
            free(tA);
            free(tB);
            free(tD);
            free(rowsA);
            free(rowsB);
            free(rowsD);
            return RETURN_FAILURE;
        }
    }

    double dtA_w = median_dt_f64(tA, nA);
    double dtB_w = median_dt_f64(tB, nB);
    double per_a = (cfg->per_a_s > 0.0) ? cfg->per_a_s : dtA_w;
    double per_b = (cfg->per_b_s > 0.0) ? cfg->per_b_s : dtB_w;
    if (per_a <= 1e-9 || per_b <= 1e-9)
    {
        fprintf(stderr, "ERROR: mlt.sysid invalid stream periods per_a=%.6g per_b=%.6g\n", per_a,
                per_b);
        mlt_dm_kernel_free(&kern);
        free(tA);
        free(tB);
        free(tD);
        free(rowsA);
        free(rowsB);
        free(rowsD);
        return RETURN_FAILURE;
    }

    size_t gaps_A = count_counter_gaps(rowsA, nA);
    size_t gaps_B = count_counter_gaps(rowsB, nB);
    size_t gaps_D = count_counter_gaps(rowsD, nD);

    double ratio_f = per_a / per_b;
    double ratio_r = round(ratio_f);
    int    near_int = (ratio_r >= 1.0 && fabs(ratio_f - ratio_r) < 0.02);

    int use_counter = 0;
    if (cfg->clock_mode != NULL && strcmp(cfg->clock_mode, "hw") == 0)
    {
        use_counter = 0;
    }
    else if (cfg->clock_mode != NULL && strcmp(cfg->clock_mode, "counter") == 0)
    {
        if (gaps_A > 0 || gaps_B > 0 || gaps_D > 0)
        {
            fprintf(stderr,
                    "ERROR: mlt.sysid clock_mode=counter requires consecutive counters "
                    "(gaps: A=%zu B=%zu D=%zu)\n",
                    gaps_A, gaps_B, gaps_D);
            mlt_dm_kernel_free(&kern);
            free(tA);
            free(tB);
            free(tD);
            free(rowsA);
            free(rowsB);
            free(rowsD);
            return RETURN_FAILURE;
        }
        use_counter = 1;
    }
    else
    {
        use_counter = (gaps_A == 0 && gaps_B == 0 && gaps_D == 0 &&
                       (near_int || fabs(cfg->b_offset_us) > 1e-9));
    }

    if (use_counter && near_int && cfg->per_a_s <= 0.0 && cfg->per_b_s <= 0.0)
    {
        per_a = ratio_r * per_b;
    }

    /* 1. Associate each WFS B frame k with the DM command D[kD[k]] written right after it. */
    int64_t *kD     = (int64_t *) malloc(nB * sizeof(int64_t));
    int64_t  oD     = 0;
    double   fD     = 0.0;
    double   ep_bd  = (double) (epB - epD);
    if (kD == NULL)
    {
        mlt_dm_kernel_free(&kern);
        free(tA);
        free(tB);
        free(tD);
        free(rowsA);
        free(rowsB);
        free(rowsD);
        return RETURN_FAILURE;
    }

    if (gaps_B == 0 && gaps_D == 0)
    {
        int64_t *diff_d = (int64_t *) malloc(nB * sizeof(int64_t));
        if (diff_d == NULL)
        {
            free(kD);
            mlt_dm_kernel_free(&kern);
            free(tA);
            free(tB);
            free(tD);
            free(rowsA);
            free(rowsB);
            free(rowsD);
            return RETURN_FAILURE;
        }
        for (size_t k = 0; k < nB; k++)
        {
            size_t iD = lower_bound_f64(tD, nD, tB[k] + ep_bd);
            if (iD >= nD)
            {
                iD = nD - 1;
            }
            diff_d[k] = (int64_t) rowsD[iD].cnt0 - (int64_t) rowsB[k].cnt0;
        }
        oD = mode_i64(diff_d, nB, &fD);
        free(diff_d);
        int64_t shift_d = (int64_t) rowsB[0].cnt0 + oD - (int64_t) rowsD[0].cnt0;
        for (size_t k = 0; k < nB; k++)
        {
            kD[k] = (int64_t) k + shift_d;
        }
    }
    else
    {
        for (size_t k = 0; k < nB; k++)
        {
            size_t iD = lower_bound_f64(tD, nD, tB[k] + ep_bd);
            if (iD >= nD)
            {
                iD = nD - 1;
            }
            kD[k] = (int64_t) iD;
        }
        fD = 1.0;
    }

    /* 2. Build exposure end times eA, eB on a common clock. */
    double *eA = (double *) malloc(nA * sizeof(double));
    double *eB = (double *) malloc(nB * sizeof(double));
    int64_t oA = 0;
    double  fA = 1.0;
    if (!eA || !eB)
    {
        free(eA);
        free(eB);
        free(kD);
        mlt_dm_kernel_free(&kern);
        free(tA);
        free(tB);
        free(tD);
        free(rowsA);
        free(rowsB);
        free(rowsD);
        return RETURN_FAILURE;
    }

    if (use_counter)
    {
        int64_t ratio_i = (int64_t) llround(per_a / per_b);
        if (ratio_i < 1)
        {
            ratio_i = 1;
        }
        double s_off = fmod(cfg->b_offset_us * 1e-6, per_b);
        if (s_off < 0.0)
        {
            s_off += per_b;
        }
        double   ep_ab  = (double) (epA - epB);
        double   w_sft  = (s_off / per_b) * dtB_w;
        int64_t *diff_a = (int64_t *) malloc(nA * sizeof(int64_t));
        if (diff_a == NULL)
        {
            free(eA);
            free(eB);
            free(kD);
            mlt_dm_kernel_free(&kern);
            free(tA);
            free(tB);
            free(tD);
            free(rowsA);
            free(rowsB);
            free(rowsD);
            return RETURN_FAILURE;
        }
        for (size_t i = 0; i < nA; i++)
        {
            size_t iB = nearest_idx_f64(tB, nB, tA[i] + ep_ab + w_sft);
            diff_a[i] = (int64_t) rowsB[iB].cnt0 - ratio_i * (int64_t) rowsA[i].cnt0;
        }
        oA = mode_i64(diff_a, nA, &fA);
        free(diff_a);

        int64_t cA0 = (int64_t) rowsA[0].cnt0;
        for (size_t i = 0; i < nA; i++)
        {
            eA[i] = (double) ((int64_t) rowsA[i].cnt0 - cA0) * per_a;
        }
        for (size_t k = 0; k < nB; k++)
        {
            eB[k] = (double) ((int64_t) rowsB[k].cnt0 - oA - ratio_i * cA0) * per_b + s_off;
        }
    }
    else
    {
        double ep_ba = (double) (epB - epA);
        double s_add = cfg->b_offset_us * 1e-6;
        for (size_t i = 0; i < nA; i++)
        {
            eA[i] = tA[i];
        }
        for (size_t k = 0; k < nB; k++)
        {
            eB[k] = tB[k] + ep_ba + s_add;
        }
    }

    free(tA);
    free(tB);
    free(tD);
    free(rowsA);
    free(rowsB);
    free(rowsD);

    /* 3. Choose common whole-WFS-B windows and average A and B. */
    int64_t first_b = 0;
    int64_t nb_win  = 2;
    int     a_cut   = 0;
    choose_windows(eA[0], per_a, eB[0], per_b, cfg->n_b_ovr, cfg->anchor_ovr, &first_b, &nb_win,
                   &a_cut);

    if ((size_t) first_b >= nB || (nB - (size_t) first_b) < (size_t) nb_win * 32)
    {
        fprintf(stderr, "ERROR: mlt.sysid too few WFS B frames (%zu) for window size %lld\n", nB,
                (long long) nb_win);
        free(eA);
        free(eB);
        free(kD);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }

    size_t  nw      = (nB - (size_t) first_b) / (size_t) nb_win;
    double *w0      = (double *) malloc(nw * sizeof(double));
    double *w1      = (double *) malloc(nw * sizeof(double));
    double *Aw_all  = (double *) malloc(nw * dA * sizeof(double));
    double *Bw_all  = (double *) malloc(nw * dB * sizeof(double));
    uint8_t *ok_geo = (uint8_t *) malloc(nw * sizeof(uint8_t));
    if (!w0 || !w1 || !Aw_all || !Bw_all || !ok_geo)
    {
        free(w0);
        free(w1);
        free(Aw_all);
        free(Bw_all);
        free(ok_geo);
        free(eA);
        free(eB);
        free(kD);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }

    double win_len = (double) nb_win * per_b;
    double inv_nb  = 1.0 / (double) nb_win;
    double eps     = 1e-6 * per_a;
    double edge    = (cfg->interp_order == 1) ? per_a : 0.0;
    for (size_t w = 0; w < nw; w++)
    {
        size_t b_start = (size_t) first_b + w * (size_t) nb_win;
        w1[w]          = eB[b_start + (size_t) nb_win - 1];
        w0[w]          = w1[w] - win_len;
        ok_geo[w]      = (w0[w] >= eA[0] - per_a + edge - eps && w1[w] <= eA[nA - 1] - edge + eps)
                             ? 1
                             : 0;
        double *bdst   = Bw_all + w * dB;
        memset(bdst, 0, dB * sizeof(double));
        for (int64_t j = 0; j < nb_win; j++)
        {
            const double *bs = B + (b_start + (size_t) j) * dB;
            for (size_t m = 0; m < dB; m++)
            {
                bdst[m] += inv_nb * bs[m];
            }
        }
    }

    if (overlap_average(A, nA, dA, eA, per_a, w0, w1, nw, cfg->interp_order, Aw_all) !=
        RETURN_SUCCESS)
    {
        free(w0);
        free(w1);
        free(Aw_all);
        free(Bw_all);
        free(ok_geo);
        free(eA);
        free(eB);
        free(kD);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }
    free(w0);
    free(w1);
    free(eA);
    free(eB);

    /* 4. Form acting DM2 command D_eff (via H_eff kernel, explicit lag, or auto 2-lag IV). */
    int     lag0_auto = a_cut ? 3 : 2;
    int     lag0_use  = (cfg->lag0_ovr > 0) ? (int) cfg->lag0_ovr : lag0_auto;
    int     nlag_use  = (cfg->nlag > 0 && cfg->nlag <= IV_MAX_NLAG) ? (int) cfg->nlag : 8;
    double  lat_used  = cfg->dm_lag_fr;
    if (kern.mode > 0)
    {
        lat_used = kern.centroid_fr;
    }
    else if (lat_used < 0.0)
    {
        lat_used = estimate_dm_latency_iv(Aw_all, Bw_all, nw, dA, dB, D, nD, dD, kD, nB, first_b,
                                          nb_win, ok_geo, lag0_use, nlag_use, cfg->iv_ridge_a);
    }

    double  *Deff  = (double *) malloc(nB * dD * sizeof(double));
    uint8_t *d_val = (uint8_t *) malloc(nB * sizeof(uint8_t));
    if (!Deff || !d_val)
    {
        free(Deff);
        free(d_val);
        free(Aw_all);
        free(Bw_all);
        free(ok_geo);
        free(kD);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }
    apply_dm_eff(D, nD, dD, kD, nB, (kern.mode > 0) ? &kern : NULL, lat_used, Deff, d_val);
    free(kD);

    /* Average D_eff over whole-WFS-B windows and compact valid rows. */
    size_t n_valid = 0;
    for (size_t w = 0; w < nw; w++)
    {
        if (!ok_geo[w])
        {
            continue;
        }
        size_t b_start = (size_t) first_b + w * (size_t) nb_win;
        for (int64_t j = 0; j < nb_win; j++)
        {
            if (!d_val[b_start + (size_t) j])
            {
                ok_geo[w] = 0;
                break;
            }
        }
        if (ok_geo[w])
        {
            n_valid++;
        }
    }

    if (n_valid < 32)
    {
        fprintf(stderr, "ERROR: mlt.sysid exposure alignment yielded only %zu valid windows\n",
                n_valid);
        free(Deff);
        free(d_val);
        free(Aw_all);
        free(Bw_all);
        free(ok_geo);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }

    double *Aw = (double *) malloc(n_valid * dA * sizeof(double));
    double *Bw = (double *) malloc(n_valid * dB * sizeof(double));
    double *Dw = (double *) malloc(n_valid * dD * sizeof(double));
    if (!Aw || !Bw || !Dw)
    {
        free(Aw);
        free(Bw);
        free(Dw);
        free(Deff);
        free(d_val);
        free(Aw_all);
        free(Bw_all);
        free(ok_geo);
        mlt_dm_kernel_free(&kern);
        return RETURN_FAILURE;
    }

    size_t out_i = 0;
    for (size_t w = 0; w < nw; w++)
    {
        if (!ok_geo[w])
        {
            continue;
        }
        memcpy(Aw + out_i * dA, Aw_all + w * dA, dA * sizeof(double));
        memcpy(Bw + out_i * dB, Bw_all + w * dB, dB * sizeof(double));
        double *ddst = Dw + out_i * dD;
        memset(ddst, 0, dD * sizeof(double));
        size_t b_start = (size_t) first_b + w * (size_t) nb_win;
        for (int64_t j = 0; j < nb_win; j++)
        {
            const double *ds = Deff + (b_start + (size_t) j) * dD;
            for (size_t m = 0; m < dD; m++)
            {
                ddst[m] += inv_nb * ds[m];
            }
        }
        out_i++;
    }

    free(Deff);
    free(d_val);
    free(Aw_all);
    free(Bw_all);
    free(ok_geo);

    if (info_out != NULL)
    {
        memset(info_out, 0, sizeof(*info_out));
        info_out->n_win          = n_valid;
        info_out->first_b        = first_b;
        info_out->b_per_win      = nb_win;
        info_out->a_cut          = a_cut;
        info_out->lag0_auto      = lag0_auto;
        info_out->used_counter   = use_counter;
        info_out->used_dm_kernel = (kern.mode > 0) ? 1 : 0;
        info_out->window_s       = win_len;
        info_out->per_a_s        = per_a;
        info_out->per_b_s        = per_b;
        info_out->lat_dm_eff     = lat_used;
        info_out->off_d          = oD;
        info_out->off_d_frac     = fD;
        info_out->off_a          = oA;
        info_out->off_a_frac     = fA;
    }

    mlt_dm_kernel_free(&kern);
    *Aw_out = Aw;
    *Bw_out = Bw;
    *Dw_out = Dw;
    return RETURN_SUCCESS;
}

/* ---------------------------------------------------------------------------
 * 6. Differenced Lagged-A 2SLS + prefix-sum circular moving-block bootstrap
 * --------------------------------------------------------------------------- */

static double solve_2sls_from_gram(const double *Szz_ut,
                                   const double *Szx0,
                                   const double *Szx1,
                                   const double *Szy,
                                   size_t        K)
{
    double A[IV_MAX_NLAG * IV_MAX_NLAG];
    double W[IV_MAX_NLAG * 2];
    size_t pos = 0;
    for (size_t r = 0; r < K; r++)
    {
        for (size_t c = r; c < K; c++)
        {
            double v     = Szz_ut[pos++];
            A[r * K + c] = v;
            A[c * K + r] = v;
        }
    }
    for (size_t r = 0; r < K; r++)
    {
        W[r * 2 + 0] = Szx0[r];
        W[r * 2 + 1] = Szx1[r];
    }

    lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', (lapack_int) K, 2, A, (lapack_int) K, W,
                                    2);
    if (info != 0)
    {
        double tr = 0.0;
        pos       = 0;
        for (size_t r = 0; r < K; r++)
        {
            for (size_t c = r; c < K; c++)
            {
                double v     = Szz_ut[pos++];
                A[r * K + c] = v;
                A[c * K + r] = v;
                if (r == c)
                {
                    tr += fabs(v);
                }
            }
        }
        double jit = 1e-10 * ((tr > 0.0) ? (tr / (double) K) : 1.0);
        for (size_t r = 0; r < K; r++)
        {
            A[r * K + r] += jit;
            W[r * 2 + 0]  = Szx0[r];
            W[r * 2 + 1]  = Szx1[r];
        }
        info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', (lapack_int) K, 2, A, (lapack_int) K, W, 2);
        if (info != 0)
        {
            return NAN;
        }
    }

    /* G = (Z'X)' * W (2x2 symmetric), rhs = W' * (Z'y) (2x1). */
    double g00 = 0.0;
    double g01 = 0.0;
    double g11 = 0.0;
    double r0  = 0.0;
    double r1  = 0.0;
    for (size_t r = 0; r < K; r++)
    {
        double w0 = W[r * 2 + 0];
        double w1 = W[r * 2 + 1];
        g00 += Szx0[r] * w0;
        g01 += Szx0[r] * w1;
        g11 += Szx1[r] * w1;
        r0 += w0 * Szy[r];
        r1 += w1 * Szy[r];
    }
    double det = g00 * g11 - g01 * g01;
    if (fabs(det) < 1e-24)
    {
        return NAN;
    }
    return (-g01 * r0 + g00 * r1) / det;
}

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
                            double       *mdb_med_se_out)
{
    if (nlag < 2 || nlag > IV_MAX_NLAG || lag0 < 1)
    {
        return RETURN_FAILURE;
    }
    size_t Nd = (N > 1) ? (N - 1) : 0;
    size_t t0 = (size_t) (lag0 + nlag);
    if (Nd <= t0 + (size_t) nlag + 4)
    {
        fprintf(stderr, "ERROR: mlt.sysid too few windows (%zu) for lag0=%d nlag=%d\n", N, lag0,
                nlag);
        return RETURN_FAILURE;
    }
    size_t T      = Nd - t0;
    size_t d_diag = (dB < dD) ? dB : dD;
    size_t K      = (size_t) nlag;

    double *psi = (double *) malloc(N * dB * sizeof(double));
    double *dB_ = (double *) malloc(Nd * dB * sizeof(double));
    double *dP_ = (double *) malloc(Nd * dB * sizeof(double));
    double *dD_ = (double *) malloc(Nd * dD * sizeof(double));
    if (!psi || !dB_ || !dP_ || !dD_)
    {
        free(psi);
        free(dB_);
        free(dP_);
        free(dD_);
        return RETURN_FAILURE;
    }

    if (compute_psi_matrix(Ac, Bc, Dc, N, dA, dB, dD, g_start, iv_ridge_a, psi) != RETURN_SUCCESS)
    {
        free(psi);
        free(dB_);
        free(dP_);
        free(dD_);
        return RETURN_FAILURE;
    }

    size_t t;
#pragma omp parallel for schedule(static) if (Nd * dB > 16384)
    for (t = 0; t < Nd; t++)
    {
        for (size_t m = 0; m < dB; m++)
        {
            dB_[t * dB + m] = Bc[(t + 1) * dB + m] - Bc[t * dB + m];
            dP_[t * dB + m] = psi[(t + 1) * dB + m] - psi[t * dB + m];
        }
        for (size_t m = 0; m < dD; m++)
        {
            dD_[t * dD + m] = Dc[(t + 1) * dD + m] - Dc[t * dD + m];
        }
    }
    free(psi);

    /* Pre-draw circular block start indices once so all modes share correlated replicates. */
    int     do_boot = (n_boot > 1 && og_se_out != NULL);
    size_t  blk_len = (boot_block_len > 1) ? (size_t) boot_block_len : 1;
    if (blk_len > T)
    {
        blk_len = T;
    }
    size_t  n_blk  = (T + blk_len - 1) / blk_len;
    size_t *starts = NULL;
    double *g_boot = NULL;
    if (do_boot)
    {
        starts = (size_t *) malloc((size_t) n_boot * n_blk * sizeof(size_t));
        g_boot = (double *) malloc((size_t) n_boot * d_diag * sizeof(double));
        if (!starts || !g_boot)
        {
            free(starts);
            free(g_boot);
            starts  = NULL;
            g_boot  = NULL;
            do_boot = 0;
        }
        else
        {
            uint64_t rng = (boot_seed != 0) ? boot_seed : 42ULL;
            for (size_t i = 0; i < (size_t) n_boot * n_blk; i++)
            {
                starts[i] = (size_t) (xorshift64star(&rng) % (uint64_t) T);
            }
        }
    }

    size_t n_ut = K * (K + 1) / 2;
    size_t M    = n_ut + 3 * K;

    size_t m;
#pragma omp parallel for schedule(dynamic)
    for (m = 0; m < d_diag; m++)
    {
        double *y_m = (double *) malloc(T * sizeof(double));
        double *X_m = (double *) malloc(T * 2 * sizeof(double));
        double *Z_m = (double *) malloc(T * K * sizeof(double));
        if (y_m && X_m && Z_m)
        {
            for (size_t k = 0; k < T; k++)
            {
                size_t td      = t0 + k;
                y_m[k]         = dB_[td * dB + m];
                X_m[k * 2 + 0] = dP_[td * dB + m];
                X_m[k * 2 + 1] = dD_[td * dD + m];
                for (size_t j = 0; j < K; j++)
                {
                    Z_m[k * K + j] = dP_[(td - (size_t) lag0 - j) * dB + m];
                }
            }
            double beta[2] = { 0.0, 0.0 };
            double use_m   = 0.0;
            (void) solve_tsls_qr(y_m, X_m, Z_m, T, 2, K, beta, &use_m);
            if (c_iv_out != NULL)
            {
                c_iv_out[m] = beta[0];
            }
            g_iv_out[m] = beta[1];
            if (usable_out != NULL)
            {
                usable_out[m] = use_m;
            }

            if (do_boot)
            {
                double *P = (double *) calloc((T + 1) * M, sizeof(double));
                if (P != NULL)
                {
                    for (size_t k = 0; k < T; k++)
                    {
                        const double *zk   = Z_m + k * K;
                        double        x0k  = X_m[k * 2 + 0];
                        double        x1k  = X_m[k * 2 + 1];
                        double        yk   = y_m[k];
                        const double *prev = P + k * M;
                        double       *cur  = P + (k + 1) * M;
                        size_t        pos  = 0;
                        for (size_t r = 0; r < K; r++)
                        {
                            double zr = zk[r];
                            for (size_t c = r; c < K; c++)
                            {
                                cur[pos] = prev[pos] + zr * zk[c];
                                pos++;
                            }
                        }
                        for (size_t r = 0; r < K; r++)
                        {
                            cur[n_ut + r]         = prev[n_ut + r] + zk[r] * x0k;
                            cur[n_ut + K + r]     = prev[n_ut + K + r] + zk[r] * x1k;
                            cur[n_ut + 2 * K + r] = prev[n_ut + 2 * K + r] + zk[r] * yk;
                        }
                    }

                    double        acc[IV_MAX_NLAG * (IV_MAX_NLAG + 1) / 2 + 3 * IV_MAX_NLAG];
                    const double *PT = P + T * M;
                    for (int b = 0; b < n_boot; b++)
                    {
                        memset(acc, 0, M * sizeof(double));
                        size_t rem = T;
                        for (size_t bi = 0; bi < n_blk; bi++)
                        {
                            size_t len = (rem < blk_len) ? rem : blk_len;
                            size_t s   = starts[(size_t) b * n_blk + bi];
                            if (s + len <= T)
                            {
                                const double *p0 = P + s * M;
                                const double *p1 = P + (s + len) * M;
                                for (size_t q = 0; q < M; q++)
                                {
                                    acc[q] += p1[q] - p0[q];
                                }
                            }
                            else
                            {
                                size_t        wrap = s + len - T;
                                const double *p0   = P + s * M;
                                const double *pw   = P + wrap * M;
                                for (size_t q = 0; q < M; q++)
                                {
                                    acc[q] += (PT[q] - p0[q]) + pw[q];
                                }
                            }
                            rem -= len;
                        }
                        g_boot[(size_t) b * d_diag + m] = solve_2sls_from_gram(
                            acc, acc + n_ut, acc + n_ut + K, acc + n_ut + 2 * K, K);
                    }
                    free(P);
                }
            }
        }
        else
        {
            g_iv_out[m] = 0.0;
            if (c_iv_out != NULL)
            {
                c_iv_out[m] = 0.0;
            }
            if (usable_out != NULL)
            {
                usable_out[m] = 0.0;
            }
        }
        free(y_m);
        free(X_m);
        free(Z_m);
    }

    if (og_se_out != NULL)
    {
        memset(og_se_out, 0, d_diag * sizeof(double));
    }
    if (mdb_med_se_out != NULL)
    {
        *mdb_med_se_out = 0.0;
    }

    if (do_boot)
    {
        for (size_t mi = 0; mi < d_diag; mi++)
        {
            double mean = 0.0;
            size_t nf   = 0;
            for (int b = 0; b < n_boot; b++)
            {
                double v = g_boot[(size_t) b * d_diag + mi];
                if (isfinite(v))
                {
                    mean += v;
                    nf++;
                }
            }
            if (nf > 1)
            {
                mean /= (double) nf;
                double s2 = 0.0;
                for (int b = 0; b < n_boot; b++)
                {
                    double v = g_boot[(size_t) b * d_diag + mi];
                    if (isfinite(v))
                    {
                        double d = v - mean;
                        s2 += d * d;
                    }
                }
                og_se_out[mi] = sqrt(s2 / (double) (nf - 1));
            }
        }

        if (mdb_med_se_out != NULL)
        {
            size_t  m_lo = (d_diag >= 12) ? 2 : 0;
            size_t  nm   = d_diag - m_lo;
            double *meds = (double *) malloc((size_t) n_boot * sizeof(double));
            if (meds != NULL)
            {
                size_t nf   = 0;
                double mean = 0.0;
                for (int b = 0; b < n_boot; b++)
                {
                    double mv = median_f64(g_boot + (size_t) b * d_diag + m_lo, nm);
                    meds[b]   = mv;
                    if (isfinite(mv))
                    {
                        mean += mv;
                        nf++;
                    }
                }
                if (nf > 1)
                {
                    mean /= (double) nf;
                    double s2 = 0.0;
                    for (int b = 0; b < n_boot; b++)
                    {
                        if (isfinite(meds[b]))
                        {
                            double d = meds[b] - mean;
                            s2 += d * d;
                        }
                    }
                    *mdb_med_se_out = sqrt(s2 / (double) (nf - 1));
                }
                free(meds);
            }
        }
    }

    free(starts);
    free(g_boot);
    free(dB_);
    free(dP_);
    free(dD_);
    return RETURN_SUCCESS;
}

/* ---------------------------------------------------------------------------
 * 7. Multivariate Lagged-A level-IV matrices (`Mab`, `Mba`, `Mda_virt`)
 * --------------------------------------------------------------------------- */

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
                              double       *Mda_virt_out)
{
    size_t L = 4;
    while (L > 1 && L * dA > 800)
    {
        L--;
    }
    while (L > 1 && N <= L + 2 * L * dA)
    {
        L--;
    }
    if (N <= L + 16)
    {
        return RETURN_FAILURE;
    }

    size_t T      = N - L;
    size_t dZ     = L * dA;
    size_t dX     = dB + dD;
    size_t d_diag = (dB < dD) ? dB : dD;

    double *Z    = (double *) malloc(T * dZ * sizeof(double));
    double *X    = (double *) malloc(T * dX * sizeof(double));
    double *Y_ol = (double *) malloc(T * dB * sizeof(double));
    double *Szz  = (double *) malloc(dZ * dZ * sizeof(double));
    double *Sza  = (double *) malloc(dZ * dA * sizeof(double));
    double *Szx  = (double *) malloc(dZ * dX * sizeof(double));
    double *Szy  = (double *) malloc(dZ * dB * sizeof(double));
    double *Wza  = (double *) malloc(dZ * dA * sizeof(double));
    double *Wzx  = (double *) malloc(dZ * dX * sizeof(double));
    double *Ga   = (double *) malloc(dA * dA * sizeof(double));
    double *rhsA = (double *) malloc(dA * dB * sizeof(double));
    double *Gx   = (double *) malloc(dX * dX * sizeof(double));
    double *rhsX = (double *) malloc(dX * dA * sizeof(double));

    if (!Z || !X || !Y_ol || !Szz || !Sza || !Szx || !Szy || !Wza || !Wzx || !Ga || !rhsA || !Gx ||
        !rhsX)
    {
        free(Z);
        free(X);
        free(Y_ol);
        free(Szz);
        free(Sza);
        free(Szx);
        free(Szy);
        free(Wza);
        free(Wzx);
        free(Ga);
        free(rhsA);
        free(Gx);
        free(rhsX);
        return RETURN_FAILURE;
    }

    size_t t;
#pragma omp parallel for schedule(static) if (T * dZ > 16384)
    for (t = 0; t < T; t++)
    {
        size_t  ts = L + t;
        double *zr = Z + t * dZ;
        for (size_t l = 1; l <= L; l++)
        {
            memcpy(zr + (l - 1) * dA, Ac + (ts - l) * dA, dA * sizeof(double));
        }
        double *xr = X + t * dX;
        memcpy(xr, Bc + ts * dB, dB * sizeof(double));
        memcpy(xr + dB, Dc + ts * dD, dD * sizeof(double));

        double *yr = Y_ol + t * dB;
        const double *br = Bc + ts * dB;
        const double *dr = Dc + ts * dD;
        for (size_t m = 0; m < dB; m++)
        {
            yr[m] = br[m] - ((m < d_diag) ? (g_iv[m] * dr[m]) : 0.0);
        }
    }

    const double *At = Ac + L * dA;
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dZ, (int) dZ, (int) T, 1.0, Z,
                (int) dZ, Z, (int) dZ, 0.0, Szz, (int) dZ);
    add_rel_diag_ridge(Szz, dZ, 1e-3);

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dZ, (int) dA, (int) T, 1.0, Z,
                (int) dZ, At, (int) dA, 0.0, Sza, (int) dA);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dZ, (int) dX, (int) T, 1.0, Z,
                (int) dZ, X, (int) dX, 0.0, Szx, (int) dX);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dZ, (int) dB, (int) T, 1.0, Z,
                (int) dZ, Y_ol, (int) dB, 0.0, Szy, (int) dB);

    free(Z);
    free(X);
    free(Y_ol);

    /* Factor Szz once via Cholesky, then solve Wza = Szz^{-1} Sza and Wzx = Szz^{-1} Szx. */
    memcpy(Wza, Sza, dZ * dA * sizeof(double));
    memcpy(Wzx, Szx, dZ * dX * sizeof(double));

    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', (lapack_int) dZ, Szz, (lapack_int) dZ);
    if (info != 0)
    {
        add_rel_diag_ridge(Szz, dZ, 1e-2);
        info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', (lapack_int) dZ, Szz, (lapack_int) dZ);
    }
    if (info == 0)
    {
        info = LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'U', (lapack_int) dZ, (lapack_int) dA, Szz,
                              (lapack_int) dZ, Wza, (lapack_int) dA);
    }
    if (info == 0)
    {
        info = LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'U', (lapack_int) dZ, (lapack_int) dX, Szz,
                              (lapack_int) dZ, Wzx, (lapack_int) dX);
    }
    free(Szz);

    int ok = (info == 0);

    /* 1. Forward Mab: Ga = Wza' * Sza (dA x dA), rhsA = Wza' * Szy (dA x dB). */
    if (ok && Mab_out != NULL)
    {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dA, (int) dA, (int) dZ, 1.0, Wza,
                    (int) dA, Sza, (int) dA, 0.0, Ga, (int) dA);
        add_rel_diag_ridge(Ga, dA, 5e-3);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dA, (int) dB, (int) dZ, 1.0, Wza,
                    (int) dA, Szy, (int) dB, 0.0, rhsA, (int) dB);
        if (solve_spd_inplace(Ga, dA, dB, rhsA) == 0)
        {
            transpose_mat(rhsA, dA, dB, Mab_out);
        }
        else
        {
            ok = 0;
        }
    }

    /* 2. Virtual upstream [Mba, -Mda_virt]: Gx = Wzx' Szx, rhsX = Wzx' Sza. */
    if (ok && (Mba_out != NULL || Mda_virt_out != NULL))
    {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dX, (int) dX, (int) dZ, 1.0, Wzx,
                    (int) dX, Szx, (int) dX, 0.0, Gx, (int) dX);
        add_rel_diag_ridge(Gx, dX, 2e-3);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) dX, (int) dA, (int) dZ, 1.0, Wzx,
                    (int) dX, Sza, (int) dA, 0.0, rhsX, (int) dA);
        if (solve_spd_inplace(Gx, dX, dA, rhsX) == 0)
        {
            /* rhsX is (dX x dA) = [Mba^T; -Mda_virt^T]. */
            if (Mba_out != NULL)
            {
                transpose_mat(rhsX, dB, dA, Mba_out);
            }
            if (Mda_virt_out != NULL)
            {
                const double *md_t = rhsX + dB * dA;
                for (size_t r = 0; r < dA; r++)
                {
                    for (size_t c = 0; c < dD; c++)
                    {
                        Mda_virt_out[r * dD + c] = -md_t[c * dA + r];
                    }
                }
            }
        }
        else
        {
            ok = 0;
        }
    }

    free(Sza);
    free(Szx);
    free(Szy);
    free(Wza);
    free(Wzx);
    free(Ga);
    free(rhsA);
    free(Gx);
    free(rhsX);
    return ok ? RETURN_SUCCESS : RETURN_FAILURE;
}
