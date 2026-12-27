// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    pf_validity_unit.c
 * @brief   Offline predictive-filter validity range & anisotropic regime-metric calibrator
 *          (`milk-fpsexec-mlt-pfvalid`)
 *
 * Computes the empirical C x C cross-window predictive-filter transfer-loss matrix
 * Delta_L(i -> j) with unbiased internal contiguous k-fold OOS self-evaluation, extracts
 * key-independent intrinsic cluster counts K*(eps), audits descriptor alignment, and learns
 * non-negative anisotropic metric weights s_a via Lawson-Hanson NNLS (with actuator-crossing
 * shift wind scaling v * tau_lat / d_act) to calibrate (rlim, K) directly to filter loss.
 */

// MILK_CMAKE_MANDATE_CFITSIO

#include <ctype.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "milk_runnable.h"
#include "ao_math.h"
#include "tlm_fileset.h"

#define PFV_MAX_WIN 64
#define PFV_REG_DIM 4

static char    p_mval_ol[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static char    p_stream_ol[FUNCTION_PARAMETER_STRMAXLEN] = "aol1_modevalOL";
static char    p_reg_csv[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static char    p_outdir[FUNCTION_PARAMETER_STRMAXLEN]    = ".";
static char    p_outjson[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static int64_t p_m_start                                 = 16;
static int64_t p_m_count                                 = 32;
static int64_t p_order                                   = 6;
static int64_t p_nwin                                    = 12;
static int64_t p_nfold                                   = 5;
static double  p_latency_fr                              = 2.5;
static double  p_frate_hz                                = 1000.0;
static double  p_dm_dx                                   = 0.1325;
static int64_t p_act_scale                               = 1;
static double  p_reg_rel                                 = 0.05;
static int64_t p_tie_xy                                  = 1;
static double  p_eps_tol                                 = 0.05;

static int64_t o_nframes    = 0;
static int64_t o_nwin       = 0;
static double  o_vr_glob    = 0.0;
static double  o_vr_local   = 0.0;
static int64_t o_k_2pct     = 0;
static int64_t o_k_5pct     = 0;
static double  o_r2_iso     = 0.0;
static double  o_r2_aniso   = 0.0;
static double  o_rho_iso    = 0.0;
static double  o_rho_aniso  = 0.0;
static double  o_s0         = 1.0;
static double  o_s1         = 1.0;
static double  o_s2         = 1.0;
static double  o_s3         = 1.0;
static double  o_rlim_rec   = 0.2236;
static double  o_act_fac    = 0.0;

#define FPS_PARAMS_PFVALID(X)                                                                      \
    X(".mval_ol", p_mval_ol, FPTYPE_STRING, 1, FPFLAG_DEFAULT_INPUT,                               \
      "PSOL modal telemetry (image/FITS/dir)")                                                     \
    X(".stream_ol", p_stream_ol, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                           \
      "Stream prefix when .mval_ol is a telemetry directory")                                      \
    X(".reg_csv", p_reg_csv, FPTYPE_FILENAME, 0, FPFLAG_DEFAULT_INPUT,                             \
      "Optional eof_regime_trace CSV (t_phys_s, desc_0..3)")                                       \
    X(".outdir", p_outdir, FPTYPE_DIRNAME, 1, FPFLAG_DEFAULT_INPUT,                                \
      "Output directory for xfer FITS and JSON calibration")                                       \
    X(".outjson", p_outjson, FPTYPE_FILENAME, 0, FPFLAG_DEFAULT_INPUT,                             \
      "Optional JSON calibration output path (default <outdir>/pf_validity_calib.json)")           \
    X(".m_start", &p_m_start, FPTYPE_INT64, 0, FPFLAG_DEFAULT_INPUT,                               \
      "First mode index of block to analyze")                                                      \
    X(".m_count", &p_m_count, FPTYPE_INT64, 0, FPFLAG_DEFAULT_INPUT,                               \
      "Number of modes in block (1..64)")                                                          \
    X(".order", &p_order, FPTYPE_INT64, 0, FPFLAG_DEFAULT_INPUT,                                   \
      "Predictive filter tap order P (1..24)")                                                     \
    X(".nwin", &p_nwin, FPTYPE_INT64, 0, FPFLAG_DEFAULT_INPUT,                                     \
      "Number of contiguous temporal windows C (3..64)")                                           \
    X(".nfold", &p_nfold, FPTYPE_INT64, 0, FPFLAG_DEFAULT_INPUT,                                   \
      "Internal contiguous CV folds per window for unbiased self-OOS")                             \
    X(".latency_fr", &p_latency_fr, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                       \
      "Prediction horizon [frames]")                                                               \
    X(".frate_hz", &p_frate_hz, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                           \
      "Loop frame rate [Hz]")                                                                      \
    X(".dm_dx", &p_dm_dx, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                 \
      "DM actuator pitch on pupil [m] for actuator-crossing shift")                                \
    X(".act_scale", &p_act_scale, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                           \
      "Scale wind descriptors by actuator-crossing shift v*tau_lat/d_act")                         \
    X(".reg_rel", &p_reg_rel, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                             \
      "Relative trace ridge regularization")                                                       \
    X(".tie_xy", &p_tie_xy, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                                 \
      "Tie vx and vy NNLS metric scales for rotational invariance")                                \
    X(".eps_tol", &p_eps_tol, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                             \
      "Target ZOH-variance transfer-loss tolerance eps (e.g. 0.05)")                               \
    X(".nframes", &o_nframes, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Frames analyzed")           \
    X(".nwin_used", &o_nwin, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Windows analyzed")           \
    X(".vr_glob_pct", &o_vr_glob, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                        \
      "Global leave-one-window-out OOS variance reduction [%]")                                    \
    X(".vr_local_pct", &o_vr_local, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                      \
      "Local per-window k-fold OOS variance reduction [%]")                                        \
    X(".k_2pct", &o_k_2pct, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT,                                \
      "Model-space intrinsic K*(2% ZOH var)")                                                      \
    X(".k_5pct", &o_k_5pct, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT,                                \
      "Model-space intrinsic K*(5% ZOH var)")                                                      \
    X(".r2_iso", &o_r2_iso, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                              \
      "Isotropic descriptor R^2 against empirical D_model")                                        \
    X(".r2_aniso", &o_r2_aniso, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                          \
      "NNLS anisotropic metric R^2 against empirical D_model")                                     \
    X(".rho_iso", &o_rho_iso, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                            \
      "Spearman correlation of isotropic distance with D_model")                                   \
    X(".rho_aniso", &o_rho_aniso, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                        \
      "Spearman correlation of NNLS distance with D_model")                                        \
    X(".s0", &o_s0, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Calibrated metric scale axis 0")    \
    X(".s1", &o_s1, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Calibrated metric scale axis 1")    \
    X(".s2", &o_s2, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Calibrated metric scale axis 2")    \
    X(".s3", &o_s3, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Calibrated metric scale axis 3")    \
    X(".rlim_rec", &o_rlim_rec, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                          \
      "Recommended rlim = sqrt(eps_tol) in calibrated metric space")                               \
    X(".act_fac", &o_act_fac, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                            \
      "Actuator-crossing conversion factor tau_lat / dm_dx [act/(m/s)]")

MILK_PARAMS_DEFINE(mlt_pfvalid, FPS_PARAMS_PFVALID);

static inline int pfv_isfinite(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static int pfv_chol_solve(uint32_t      D,
                          uint32_t      B,
                          const double *G,
                          const double *R,
                          double        lam,
                          double       *W_out)
{
    double *L = (double *) calloc((size_t) D * D, sizeof(double));
    double *y = (double *) calloc(D, sizeof(double));
    if (!L || !y)
    {
        free(L);
        free(y);
        return -1;
    }
    double lam_eff = (lam > 1.0e-18) ? lam : 1.0e-18;
    for (uint32_t i = 0; i < D; i++)
    {
        for (uint32_t j = 0; j <= i; j++)
        {
            double s = G[(size_t) i * D + j] + ((i == j) ? lam_eff : 0.0);
            for (uint32_t k = 0; k < j; k++)
            {
                s -= L[(size_t) i * D + k] * L[(size_t) j * D + k];
            }
            if (i == j)
            {
                if (!pfv_isfinite(s) || s <= 1.0e-24)
                {
                    free(L);
                    free(y);
                    return -1;
                }
                L[(size_t) i * D + i] = sqrt(s);
            }
            else
            {
                L[(size_t) i * D + j] = s / L[(size_t) j * D + j];
            }
        }
    }
    for (uint32_t b = 0; b < B; b++)
    {
        for (uint32_t i = 0; i < D; i++)
        {
            double s = R[(size_t) i * B + b];
            for (uint32_t k = 0; k < i; k++)
            {
                s -= L[(size_t) i * D + k] * y[k];
            }
            y[i] = s / L[(size_t) i * D + i];
        }
        for (int32_t i = (int32_t) D - 1; i >= 0; i--)
        {
            double s = y[i];
            for (uint32_t k = (uint32_t) i + 1u; k < D; k++)
            {
                s -= L[(size_t) k * D + (uint32_t) i] * W_out[(size_t) k * B + b];
            }
            double wv                  = s / L[(size_t) i * D + (uint32_t) i];
            W_out[(size_t) i * B + b] = pfv_isfinite(wv) ? wv : 0.0;
        }
    }
    free(L);
    free(y);
    return 0;
}

static void pfv_accum_gram(const double *X,
                           const double *Y,
                           uint32_t      n,
                           uint32_t      D,
                           uint32_t      B,
                           double       *G_out,
                           double       *R_out)
{
    memset(G_out, 0, sizeof(double) * (size_t) D * D);
    memset(R_out, 0, sizeof(double) * (size_t) D * B);
#pragma omp parallel for schedule(static) if (D >= 32)
    for (uint32_t i = 0; i < D; i++)
    {
        for (uint32_t r = 0; r < n; r++)
        {
            const double *xr  = X + (size_t) r * D;
            const double *yr  = Y + (size_t) r * B;
            double        xri = xr[i];
            double       *gi  = G_out + (size_t) i * D;
            double       *ri  = R_out + (size_t) i * B;
            for (uint32_t j = 0; j <= i; j++)
            {
                gi[j] += xri * xr[j];
            }
            for (uint32_t b = 0; b < B; b++)
            {
                ri[b] += xri * yr[b];
            }
        }
    }
    for (uint32_t i = 0; i < D; i++)
    {
        for (uint32_t j = 0; j < i; j++)
        {
            G_out[(size_t) j * D + i] = G_out[(size_t) i * D + j];
        }
    }
}

static double pfv_eval_mse(const double *X,
                           const double *Y,
                           uint32_t      n,
                           uint32_t      D,
                           uint32_t      B,
                           const double *W)
{
    double ss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ss) if (n >= 128)
    for (uint32_t r = 0; r < n; r++)
    {
        const double *xr = X + (size_t) r * D;
        const double *yr = Y + (size_t) r * B;
        for (uint32_t b = 0; b < B; b++)
        {
            double pred = 0.0;
            for (uint32_t d = 0; d < D; d++)
            {
                pred += xr[d] * W[(size_t) d * B + b];
            }
            double e = yr[b] - pred;
            ss      += e * e;
        }
    }
    return ss / fmax((double) n * (double) B, 1.0);
}

static uint32_t pfv_complete_linkage_k(uint32_t C, const double *d_mat, double eps)
{
    double  dist[PFV_MAX_WIN * PFV_MAX_WIN];
    uint8_t act[PFV_MAX_WIN];
    for (uint32_t i = 0; i < C; i++)
    {
        act[i] = 1u;
        for (uint32_t j = 0; j < C; j++)
        {
            dist[i * PFV_MAX_WIN + j] = d_mat[(size_t) i * C + j];
        }
    }
    uint32_t na = C;
    while (na > 1u)
    {
        double  bd = 1.0e30;
        int32_t bi = -1, bj = -1;
        for (uint32_t i = 0; i < C; i++)
        {
            if (!act[i]) continue;
            for (uint32_t j = i + 1u; j < C; j++)
            {
                if (!act[j]) continue;
                double d = dist[i * PFV_MAX_WIN + j];
                if (d < bd)
                {
                    bd = d;
                    bi = (int32_t) i;
                    bj = (int32_t) j;
                }
            }
        }
        if (bi < 0 || bd > eps) break;
        act[bj] = 0u;
        na--;
        for (uint32_t c = 0; c < C; c++)
        {
            if (!act[c] || (int32_t) c == bi) continue;
            double d1 = dist[(uint32_t) bi * PFV_MAX_WIN + c];
            double d2 = dist[(uint32_t) bj * PFV_MAX_WIN + c];
            double dm = (d1 > d2) ? d1 : d2;
            dist[(uint32_t) bi * PFV_MAX_WIN + c] = dm;
            dist[c * PFV_MAX_WIN + (uint32_t) bi] = dm;
        }
    }
    return na;
}

typedef struct
{
    double val;
    size_t idx;
} pfv_rank_item;

static int cmp_rank_item(const void *a, const void *b)
{
    double va = ((const pfv_rank_item *) a)->val;
    double vb = ((const pfv_rank_item *) b)->val;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static void compute_ranks(const double *x, size_t n, double *ranks_out)
{
    pfv_rank_item *it = (pfv_rank_item *) malloc(sizeof(pfv_rank_item) * n);
    if (!it) return;
    for (size_t i = 0; i < n; i++)
    {
        it[i].val = x[i];
        it[i].idx = i;
    }
    qsort(it, n, sizeof(pfv_rank_item), cmp_rank_item);
    size_t i = 0;
    while (i < n)
    {
        size_t j = i + 1;
        while (j < n && it[j].val == it[i].val) j++;
        double avg_r = 0.5 * (double) (i + j - 1);
        for (size_t k = i; k < j; k++)
        {
            ranks_out[it[k].idx] = avg_r;
        }
        i = j;
    }
    free(it);
}

static double pfv_spearman(const double *x, const double *y, size_t n)
{
    if (n < 3) return 0.0;
    double *rx = (double *) calloc(n, sizeof(double));
    double *ry = (double *) calloc(n, sizeof(double));
    if (!rx || !ry)
    {
        free(rx);
        free(ry);
        return 0.0;
    }
    compute_ranks(x, n, rx);
    compute_ranks(y, n, ry);
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; i++)
    {
        mx += rx[i];
        my += ry[i];
    }
    mx /= (double) n;
    my /= (double) n;
    double num = 0.0, vx = 0.0, vy = 0.0;
    for (size_t i = 0; i < n; i++)
    {
        double dx = rx[i] - mx;
        double dy = ry[i] - my;
        num += dx * dy;
        vx  += dx * dx;
        vy  += dy * dy;
    }
    free(rx);
    free(ry);
    return (vx > 1.0e-18 && vy > 1.0e-18) ? (num / sqrt(vx * vy)) : 0.0;
}

static int pfv_nnls_4d(uint32_t      C,
                       const double *desc,
                       const double *d_mat,
                       int           tie_xy,
                       double        s_out[PFV_REG_DIM],
                       double       *r2_out)
{
    uint32_t g_map[PFV_REG_DIM] = { 0, tie_xy ? 0u : 1u, tie_xy ? 1u : 2u, tie_xy ? 2u : 3u };
    uint32_t G                  = tie_xy ? 3u : 4u;
    double   H[PFV_REG_DIM * PFV_REG_DIM];
    double   q[PFV_REG_DIM];
    memset(H, 0, sizeof(H));
    memset(q, 0, sizeof(q));

    double   ysum = 0.0;
    uint32_t npr  = 0;
    for (uint32_t i = 0; i < C; i++)
    {
        for (uint32_t j = i + 1u; j < C; j++)
        {
            double y = d_mat[(size_t) i * C + j];
            double row[PFV_REG_DIM] = { 0, 0, 0, 0 };
            for (uint32_t a = 0; a < PFV_REG_DIM; a++)
            {
                double da = desc[(size_t) i * PFV_REG_DIM + a] - desc[(size_t) j * PFV_REG_DIM + a];
                row[g_map[a]] += da * da;
            }
            for (uint32_t r = 0; r < G; r++)
            {
                q[r] += row[r] * y;
                for (uint32_t c = 0; c < G; c++)
                {
                    H[r * G + c] += row[r] * row[c];
                }
            }
            ysum += y;
            npr++;
        }
    }
    if (npr == 0) return -1;
    double tr = 0.0;
    for (uint32_t g = 0; g < G; g++) tr += H[g * G + g];
    for (uint32_t g = 0; g < G; g++) H[g * G + g] += 1.0e-15 * fmax(tr / (double) G, 1.0e-18);

    double  csol[PFV_REG_DIM] = { 0, 0, 0, 0 };
    uint8_t pas[PFV_REG_DIM]  = { 0, 0, 0, 0 };
    for (uint32_t out = 0; out < 32u; out++)
    {
        double  bg = 1.0e-12;
        int32_t bi = -1;
        for (uint32_t g = 0; g < G; g++)
        {
            if (pas[g]) continue;
            double hc = 0.0;
            for (uint32_t j = 0; j < G; j++) hc += H[g * G + j] * csol[j];
            if (q[g] - hc > bg)
            {
                bg = q[g] - hc;
                bi = (int32_t) g;
            }
        }
        if (bi < 0) break;
        pas[bi] = 1u;
        for (uint32_t in = 0; in < 32u; in++)
        {
            uint32_t idx[PFV_REG_DIM], np = 0;
            for (uint32_t g = 0; g < G; g++)
                if (pas[g]) idx[np++] = g;
            if (np == 0) break;
            double subA[PFV_REG_DIM * PFV_REG_DIM], subb[PFV_REG_DIM], subx[PFV_REG_DIM];
            for (uint32_t r = 0; r < np; r++)
            {
                subb[r] = q[idx[r]];
                for (uint32_t c = 0; c < np; c++) subA[r * np + c] = H[idx[r] * G + idx[c]];
            }
            if (pfv_chol_solve(np, 1u, subA, subb, 1.0e-18, subx) != 0)
            {
                pas[bi] = 0u;
                break;
            }
            int pos = 1;
            for (uint32_t r = 0; r < np; r++)
                if (subx[r] <= 0.0) pos = 0;
            if (pos)
            {
                memset(csol, 0, sizeof(csol));
                for (uint32_t r = 0; r < np; r++) csol[idx[r]] = subx[r];
                break;
            }
            double alpha = 1.0;
            for (uint32_t r = 0; r < np; r++)
            {
                if (subx[r] <= 0.0)
                {
                    double ci = csol[idx[r]];
                    double a  = ci / (ci - subx[r]);
                    if (a < alpha) alpha = a;
                }
            }
            for (uint32_t r = 0; r < np; r++)
            {
                uint32_t g = idx[r];
                csol[g]   += alpha * (subx[r] - csol[g]);
                if (csol[g] <= 1.0e-15)
                {
                    csol[g] = 0.0;
                    pas[g]  = 0u;
                }
            }
        }
    }

    for (uint32_t a = 0; a < PFV_REG_DIM; a++)
    {
        double ca = csol[g_map[a]];
        s_out[a]  = (pfv_isfinite(ca) && ca > 0.0) ? sqrt(ca) : 0.0;
    }

    double ym = ysum / (double) npr;
    double sr = 0.0, st = 0.0;
    for (uint32_t i = 0; i < C; i++)
    {
        for (uint32_t j = i + 1u; j < C; j++)
        {
            double y    = d_mat[(size_t) i * C + j];
            double pred = 0.0;
            for (uint32_t a = 0; a < PFV_REG_DIM; a++)
            {
                double da = desc[(size_t) i * PFV_REG_DIM + a] - desc[(size_t) j * PFV_REG_DIM + a];
                pred     += s_out[a] * s_out[a] * da * da;
            }
            sr += (y - pred) * (y - pred);
            st += (y - ym) * (y - ym);
        }
    }
    if (r2_out != NULL) *r2_out = (st > 1.0e-30) ? (1.0 - sr / st) : 0.0;
    return 0;
}

typedef struct
{
    double t_s;
    double d[PFV_REG_DIM];
} pfv_reg_row;

static int load_regime_csv(const char *path, pfv_reg_row **rows_out, size_t *n_out)
{
    *rows_out = NULL;
    *n_out    = 0;
    if (path == NULL || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "r");
    if (fp == NULL) return -1;

    char line[4096];
    if (!fgets(line, sizeof(line), fp))
    {
        fclose(fp);
        return -1;
    }

    /* Parse header column indices */
    int c_t = -1, c_phase = -1, c_d[4] = { -1, -1, -1, -1 };
    int col = 0;
    for (char *tok = strtok(line, ",\r\n"); tok != NULL; tok = strtok(NULL, ",\r\n"), col++)
    {
        if (strcmp(tok, "t_phys_s") == 0) c_t = col;
        else if (strcmp(tok, "phase") == 0) c_phase = col;
        else if (strcmp(tok, "desc_0") == 0) c_d[0] = col;
        else if (strcmp(tok, "desc_1") == 0) c_d[1] = col;
        else if (strcmp(tok, "desc_2") == 0) c_d[2] = col;
        else if (strcmp(tok, "desc_3") == 0) c_d[3] = col;
    }
    if (c_t < 0 || c_d[0] < 0 || c_d[1] < 0 || c_d[2] < 0 || c_d[3] < 0)
    {
        fclose(fp);
        return -1;
    }

    size_t       cap  = 256;
    size_t       n    = 0;
    pfv_reg_row *rows = (pfv_reg_row *) malloc(sizeof(pfv_reg_row) * cap);
    if (!rows)
    {
        fclose(fp);
        return -1;
    }

    while (fgets(line, sizeof(line), fp))
    {
        char  *fields[64];
        int    nf = 0;
        for (char *tok = strtok(line, ",\r\n"); tok != NULL && nf < 64;
             tok = strtok(NULL, ",\r\n"))
        {
            fields[nf++] = tok;
        }
        if (nf <= c_d[3] || nf <= c_t) continue;
        if (c_phase >= 0 && c_phase < nf && strcmp(fields[c_phase], "science") != 0)
        {
            continue;
        }
        if (n >= cap)
        {
            cap *= 2;
            pfv_reg_row *nr = (pfv_reg_row *) realloc(rows, sizeof(pfv_reg_row) * cap);
            if (!nr) break;
            rows = nr;
        }
        rows[n].t_s = atof(fields[c_t]);
        for (int a = 0; a < 4; a++) rows[n].d[a] = atof(fields[c_d[a]]);
        n++;
    }
    fclose(fp);
    if (n == 0)
    {
        free(rows);
        return -1;
    }
    *rows_out = rows;
    *n_out    = n;
    return 0;
}

static errno_t pfvalid_run(void)
{
    if (p_mval_ol[0] == '\0')
    {
        fprintf(stderr, "mlt.pfvalid: .mval_ol is required\n");
        return RETURN_FAILURE;
    }

    float   *ol_raw = NULL;
    uint32_t nx = 0, ny = 0, nz = 0;
    const char *st_opt = (p_stream_ol[0] != '\0') ? p_stream_ol : NULL;
    if (mlt_load_array_f32(p_mval_ol, st_opt, &ol_raw, &nx, &ny, &nz) != RETURN_SUCCESS)
    {
        fprintf(stderr, "mlt.pfvalid: failed to load '%s' (stream='%s')\n", p_mval_ol, p_stream_ol);
        return RETURN_FAILURE;
    }

    uint32_t M_all = 0, N = 0;
    if (nz > 1u && ny == 1u)
    {
        M_all = nx;
        N     = nz;
    }
    else if (nz == 1u && ny >= 1u)
    {
        M_all = nx;
        N     = ny;
    }
    else
    {
        free(ol_raw);
        fprintf(stderr, "mlt.pfvalid: unexpected OL shape %ux%ux%u\n", nx, ny, nz);
        return RETURN_FAILURE;
    }

    uint32_t m0 = (p_m_start >= 0 && (uint32_t) p_m_start < M_all) ? (uint32_t) p_m_start : 0u;
    uint32_t B  = (p_m_count >= 1 && p_m_count <= 64) ? (uint32_t) p_m_count : 32u;
    if (m0 + B > M_all) B = M_all - m0;
    uint32_t P     = (p_order >= 1 && p_order <= 24) ? (uint32_t) p_order : 6u;
    uint32_t C     = (p_nwin >= 3 && p_nwin <= PFV_MAX_WIN) ? (uint32_t) p_nwin : 12u;
    uint32_t nfold = (p_nfold >= 2 && p_nfold <= 10) ? (uint32_t) p_nfold : 5u;
    double   lat   = (p_latency_fr >= 1.0) ? p_latency_fr : 1.0;
    uint32_t lat_i = (uint32_t) floor(lat);
    double   lat_a = lat - (double) lat_i;
    uint32_t D     = P * B;

    if (N <= P + lat_i + C * 32u)
    {
        free(ol_raw);
        fprintf(stderr, "mlt.pfvalid: insufficient frames N=%u for C=%u windows\n", N, C);
        return RETURN_FAILURE;
    }

    /* Normalize selected block modes by overall RMS so all modes weigh equally */
    double *ol_blk = (double *) calloc((size_t) N * B, sizeof(double));
    double *sc_m   = (double *) calloc(B, sizeof(double));
    if (!ol_blk || !sc_m)
    {
        free(ol_raw);
        free(ol_blk);
        free(sc_m);
        return RETURN_FAILURE;
    }
    for (uint32_t m = 0; m < B; m++)
    {
        double mu = 0.0, s2 = 0.0;
        for (uint32_t t = 0; t < N; t++) mu += (double) ol_raw[(size_t) t * M_all + (m0 + m)];
        mu /= (double) N;
        for (uint32_t t = 0; t < N; t++)
        {
            double d = (double) ol_raw[(size_t) t * M_all + (m0 + m)] - mu;
            s2      += d * d;
        }
        sc_m[m] = sqrt(fmax(s2 / (double) N, 1.0e-18));
        for (uint32_t t = 0; t < N; t++)
        {
            ol_blk[(size_t) t * B + m] = (double) ol_raw[(size_t) t * M_all + (m0 + m)] / sc_m[m];
        }
    }

    /* Build lagged zero-DC increment design X [T x D] and ZOH target Y [T x B] */
    uint32_t T = N - P - lat_i - 1u;
    double  *X = (double *) calloc((size_t) T * D, sizeof(double));
    double  *Y = (double *) calloc((size_t) T * B, sizeof(double));
    if (!X || !Y)
    {
        free(ol_raw);
        free(ol_blk);
        free(sc_m);
        free(X);
        free(Y);
        return RETURN_FAILURE;
    }

    for (uint32_t r = 0; r < T; r++)
    {
        uint32_t t = P + r;
        double  *xr = X + (size_t) r * D;
        double  *yr = Y + (size_t) r * B;
        for (uint32_t k = 0; k < P; k++)
        {
            const double *cur = ol_blk + (size_t) (t - k) * B;
            const double *prv = ol_blk + (size_t) (t - k - 1u) * B;
            for (uint32_t m = 0; m < B; m++)
            {
                xr[(size_t) k * B + m] = cur[m] - prv[m];
            }
        }
        const double *h0 = ol_blk + (size_t) t * B;
        const double *f0 = ol_blk + (size_t) (t + lat_i) * B;
        const double *f1 = ol_blk + (size_t) (t + lat_i + 1u) * B;
        for (uint32_t m = 0; m < B; m++)
        {
            yr[m] = (1.0 - lat_a) * f0[m] + lat_a * f1[m] - h0[m];
        }
    }

    /* Window descriptors: load reg_csv if given (with actuator-crossing shift scaling), else modal */
    double       tau_s   = lat / fmax(p_frate_hz, 1.0);
    double       act_fac = tau_s / fmax(p_dm_dx, 1.0e-4);
    o_act_fac            = act_fac;
    pfv_reg_row *rrows   = NULL;
    size_t       nrrows  = 0;
    int          has_csv = (load_regime_csv(p_reg_csv, &rrows, &nrrows) == 0);

    uint32_t edges[PFV_MAX_WIN + 1];
    double   w_desc[PFV_MAX_WIN * PFV_REG_DIM];
    memset(w_desc, 0, sizeof(w_desc));
    for (uint32_t i = 0; i <= C; i++)
    {
        edges[i] = (uint32_t) (((uint64_t) i * T) / C);
    }

    for (uint32_t i = 0; i < C; i++)
    {
        uint32_t s = edges[i];
        uint32_t e = edges[i + 1u];
        double   t0_s = (double) (P + s) / fmax(p_frate_hz, 1.0);
        double   t1_s = (double) (P + e - 1u) / fmax(p_frate_hz, 1.0);
        double  *wd   = w_desc + (size_t) i * PFV_REG_DIM;

        if (has_csv)
        {
            double sum[4] = { 0, 0, 0, 0 };
            size_t cnt    = 0;
            for (size_t r = 0; r < nrrows; r++)
            {
                if (rrows[r].t_s >= t0_s && rrows[r].t_s <= t1_s)
                {
                    for (int a = 0; a < 4; a++) sum[a] += rrows[r].d[a];
                    cnt++;
                }
            }
            if (cnt == 0)
            {
                double tm  = 0.5 * (t0_s + t1_s);
                size_t bi  = 0;
                double bdt = 1.0e30;
                for (size_t r = 0; r < nrrows; r++)
                {
                    double dt = fabs(rrows[r].t_s - tm);
                    if (dt < bdt)
                    {
                        bdt = dt;
                        bi  = r;
                    }
                }
                for (int a = 0; a < 4; a++) sum[a] = rrows[bi].d[a];
                cnt = 1;
            }
            for (int a = 0; a < 4; a++) wd[a] = sum[a] / (double) cnt;
            if (p_act_scale != 0)
            {
                /* Convert wind m/s -> dimensionless actuator-crossing shift v*tau_lat/dm_dx,
                 * and scale desc_3 to 0.10*ln(rms_mid) matching mkEOFPF .regime_act_scale=ON. */
                wd[0] *= act_fac;
                wd[1] *= act_fac;
                wd[2] *= act_fac;
                wd[3]  = (wd[3] / 1.5) * 0.10;
            }
        }
        else
        {
            /* Internal modal descriptor [10*ac1, ln(rms_lo), ln(rms_mid), ln(rms_hi)] */
            uint32_t m1 = M_all / 3u;
            uint32_t m2 = (2u * M_all) / 3u;
            if (m1 < 1u) m1 = 1u;
            if (m2 <= m1) m2 = M_all;
            double e_lo = 0.0, e_mid = 0.0, e_hi = 0.0, c0 = 0.0, c1 = 0.0;
            uint32_t nw = e - s;
            uint32_t mb0 = (M_all < 32u) ? M_all : 32u;
            for (uint32_t r = s; r < e; r++)
            {
                const float *row = ol_raw + (size_t) (P + r) * M_all;
                const float *prv = ol_raw + (size_t) (P + r - 1u) * M_all;
                for (uint32_t m = 0; m < M_all; m++)
                {
                    double v2 = (double) row[m] * (double) row[m];
                    if (m < m1) e_lo += v2;
                    else if (m < m2) e_mid += v2;
                    else e_hi += v2;
                }
                for (uint32_t m = 0; m < mb0; m++)
                {
                    c0 += (double) row[m] * (double) row[m];
                    c1 += (double) row[m] * (double) prv[m];
                }
            }
            wd[0] = (c0 > 1.0e-24) ? (10.0 * c1 / c0) : 0.0;
            wd[1] = log(sqrt(e_lo / fmax((double) nw * m1, 1.0)) + 1.0e-6);
            wd[2] = log(sqrt(e_mid / fmax((double) nw * (m2 - m1), 1.0)) + 1.0e-6);
            wd[3] = log(sqrt(e_hi / fmax((double) nw * (M_all - m2), 1.0)) + 1.0e-6);
        }
    }
    free(rrows);

    /* Fit per-window filters + unbiased k-fold OOS self-MSE + global LOVO OOS */
    size_t  dd    = (size_t) D * D;
    size_t  db    = (size_t) D * B;
    double *G_all = (double *) calloc((size_t) C * dd, sizeof(double));
    double *R_all = (double *) calloc((size_t) C * db, sizeof(double));
    double *W_all = (double *) calloc((size_t) C * db, sizeof(double));
    double *G_tot = (double *) calloc(dd, sizeof(double));
    double *R_tot = (double *) calloc(db, sizeof(double));
    double *G_tmp = (double *) calloc(dd, sizeof(double));
    double *R_tmp = (double *) calloc(db, sizeof(double));
    double *W_tmp = (double *) calloc(db, sizeof(double));
    if (!G_all || !R_all || !W_all || !G_tot || !R_tot || !G_tmp || !R_tmp || !W_tmp)
    {
        free(ol_raw); free(ol_blk); free(sc_m); free(X); free(Y);
        free(G_all); free(R_all); free(W_all); free(G_tot); free(R_tot);
        free(G_tmp); free(R_tmp); free(W_tmp);
        return RETURN_FAILURE;
    }

    double mse_zoh[PFV_MAX_WIN];
    double mse_self[PFV_MAX_WIN];
    double mse_glob[PFV_MAX_WIN];
    double reg_r = fmax(p_reg_rel, 1.0e-4);

    for (uint32_t i = 0; i < C; i++)
    {
        uint32_t s = edges[i];
        uint32_t e = edges[i + 1u];
        uint32_t nw = e - s;
        const double *Xi = X + (size_t) s * D;
        const double *Yi = Y + (size_t) s * B;

        double z2 = 0.0;
        for (size_t q = 0; q < (size_t) nw * B; q++) z2 += Yi[q] * Yi[q];
        mse_zoh[i] = z2 / fmax((double) nw * B, 1.0);

        double *Gi = G_all + (size_t) i * dd;
        double *Ri = R_all + (size_t) i * db;
        double *Wi = W_all + (size_t) i * db;
        pfv_accum_gram(Xi, Yi, nw, D, B, Gi, Ri);

        double tr = 0.0;
        for (uint32_t d = 0; d < D; d++) tr += Gi[(size_t) d * D + d];
        (void) pfv_chol_solve(D, B, Gi, Ri, reg_r * fmax(tr / (double) D, 1.0e-12), Wi);

        for (size_t q = 0; q < dd; q++) G_tot[q] += Gi[q];
        for (size_t q = 0; q < db; q++) R_tot[q] += Ri[q];

        /* Unbiased internal contiguous k-fold OOS (subtract fold Gram from full Gram!) */
        double cv_ss = 0.0;
        uint32_t cv_n = 0;
        for (uint32_t f = 0; f < nfold; f++)
        {
            uint32_t fs = (uint32_t) (((uint64_t) f * nw) / nfold);
            uint32_t fe = (uint32_t) (((uint64_t) (f + 1u) * nw) / nfold);
            uint32_t gs = (fs > 20u) ? (fs - 20u) : 0u;
            uint32_t ge = (fe + 20u < nw) ? (fe + 20u) : nw;
            pfv_accum_gram(Xi + (size_t) gs * D, Yi + (size_t) gs * B, ge - gs, D, B, G_tmp, R_tmp);
            for (size_t q = 0; q < dd; q++) G_tmp[q] = Gi[q] - G_tmp[q];
            for (size_t q = 0; q < db; q++) R_tmp[q] = Ri[q] - R_tmp[q];
            double trf = 0.0;
            for (uint32_t d = 0; d < D; d++) trf += G_tmp[(size_t) d * D + d];
            if (pfv_chol_solve(D, B, G_tmp, R_tmp, reg_r * fmax(trf / (double) D, 1.0e-12), W_tmp) == 0)
            {
                double fm = pfv_eval_mse(Xi + (size_t) fs * D, Yi + (size_t) fs * B, fe - fs, D, B,
                                         W_tmp);
                cv_ss += fm * (double) (fe - fs);
                cv_n  += (fe - fs);
            }
        }
        mse_self[i] = (cv_n > 0u) ? (cv_ss / (double) cv_n) : mse_zoh[i];
    }

    /* Global leave-one-window-out OOS */
    double sum_zoh = 0.0, sum_self = 0.0, sum_glob = 0.0;
    for (uint32_t j = 0; j < C; j++)
    {
        uint32_t s = edges[j], e = edges[j + 1u];
        const double *Gj = G_all + (size_t) j * dd;
        const double *Rj = R_all + (size_t) j * db;
        for (size_t q = 0; q < dd; q++) G_tmp[q] = G_tot[q] - Gj[q];
        for (size_t q = 0; q < db; q++) R_tmp[q] = R_tot[q] - Rj[q];
        double tr = 0.0;
        for (uint32_t d = 0; d < D; d++) tr += G_tmp[(size_t) d * D + d];
        (void) pfv_chol_solve(D, B, G_tmp, R_tmp, reg_r * fmax(tr / (double) D, 1.0e-12), W_tmp);
        mse_glob[j] = pfv_eval_mse(X + (size_t) s * D, Y + (size_t) s * B, e - s, D, B, W_tmp);
        sum_zoh  += mse_zoh[j];
        sum_self += mse_self[j];
        sum_glob += mse_glob[j];
    }

    /* C x C Empirical Transfer-Loss Matrix */
    double xfer_asym[PFV_MAX_WIN * PFV_MAX_WIN];
    double d_model[PFV_MAX_WIN * PFV_MAX_WIN];
    memset(xfer_asym, 0, sizeof(xfer_asym));
    memset(d_model, 0, sizeof(d_model));
    for (uint32_t i = 0; i < C; i++)
    {
        const double *Wi = W_all + (size_t) i * db;
        for (uint32_t j = 0; j < C; j++)
        {
            if (i == j) continue;
            uint32_t s = edges[j], e = edges[j + 1u];
            double   lij = pfv_eval_mse(X + (size_t) s * D, Y + (size_t) s * B, e - s, D, B, Wi);
            double   dl  = (lij - mse_self[j]) / fmax(mse_zoh[j], 1.0e-30);
            xfer_asym[(size_t) i * C + j] = (dl > 0.0) ? dl : 0.0;
        }
    }
    for (uint32_t i = 0; i < C; i++)
    {
        for (uint32_t j = i + 1u; j < C; j++)
        {
            double s = 0.5 * (xfer_asym[(size_t) i * C + j] + xfer_asym[(size_t) j * C + i]);
            d_model[(size_t) i * C + j] = s;
            d_model[(size_t) j * C + i] = s;
        }
    }

    uint32_t k1  = pfv_complete_linkage_k(C, d_model, 0.01);
    uint32_t k2  = pfv_complete_linkage_k(C, d_model, 0.02);
    uint32_t k5  = pfv_complete_linkage_k(C, d_model, 0.05);
    uint32_t k10 = pfv_complete_linkage_k(C, d_model, 0.10);

    /* NNLS Anisotropic Metric Calibration + Isotropic Baseline Comparison */
    double s_cal[PFV_REG_DIM] = { 1, 1, 1, 1 };
    double r2_an = 0.0;
    (void) pfv_nnls_4d(C, w_desc, d_model, p_tie_xy != 0, s_cal, &r2_an);

    size_t  n_pairs = (size_t) C * (C - 1u) / 2u;
    double *p_y     = (double *) malloc(sizeof(double) * n_pairs);
    double *p_diso  = (double *) malloc(sizeof(double) * n_pairs);
    double *p_dan   = (double *) malloc(sizeof(double) * n_pairs);
    double  r2_iso  = 0.0;
    double  rho_iso = 0.0, rho_an = 0.0;
    if (p_y && p_diso && p_dan && n_pairs > 0)
    {
        size_t idx = 0;
        double d2_dot_y = 0.0, d2_dot_d2 = 0.0, ym = 0.0;
        for (uint32_t i = 0; i < C; i++)
        {
            for (uint32_t j = i + 1u; j < C; j++)
            {
                double y = d_model[(size_t) i * C + j];
                double d2_iso = 0.0, d2_an = 0.0;
                for (int a = 0; a < PFV_REG_DIM; a++)
                {
                    double da = w_desc[(size_t) i * PFV_REG_DIM + a] -
                                w_desc[(size_t) j * PFV_REG_DIM + a];
                    d2_iso += da * da;
                    d2_an  += s_cal[a] * s_cal[a] * da * da;
                }
                p_y[idx]    = y;
                p_diso[idx] = sqrt(d2_iso);
                p_dan[idx]  = sqrt(d2_an);
                d2_dot_y   += d2_iso * y;
                d2_dot_d2  += d2_iso * d2_iso;
                ym         += y;
                idx++;
            }
        }
        ym /= (double) n_pairs;
        double sc_iso = (d2_dot_d2 > 1.0e-30) ? (d2_dot_y / d2_dot_d2) : 0.0;
        double sr = 0.0, st = 0.0;
        for (size_t k = 0; k < n_pairs; k++)
        {
            double pred = sc_iso * p_diso[k] * p_diso[k];
            sr += (p_y[k] - pred) * (p_y[k] - pred);
            st += (p_y[k] - ym) * (p_y[k] - ym);
        }
        r2_iso  = (st > 1.0e-30) ? (1.0 - sr / st) : 0.0;
        rho_iso = pfv_spearman(p_diso, p_y, n_pairs);
        rho_an  = pfv_spearman(p_dan, p_y, n_pairs);
    }
    free(p_y);
    free(p_diso);
    free(p_dan);

    double eps_t    = (p_eps_tol > 1.0e-4) ? p_eps_tol : 0.05;
    double rlim_rec = sqrt(eps_t);

    o_nframes   = (int64_t) T;
    o_nwin      = (int64_t) C;
    o_vr_glob   = 100.0 * (1.0 - sum_glob / fmax(sum_zoh, 1.0e-30));
    o_vr_local  = 100.0 * (1.0 - sum_self / fmax(sum_zoh, 1.0e-30));
    o_k_2pct    = (int64_t) k2;
    o_k_5pct    = (int64_t) k5;
    o_r2_iso    = r2_iso;
    o_r2_aniso  = r2_an;
    o_rho_iso   = rho_iso;
    o_rho_aniso = rho_an;
    o_s0        = s_cal[0];
    o_s1        = s_cal[1];
    o_s2        = s_cal[2];
    o_s3        = s_cal[3];
    o_rlim_rec  = rlim_rec;

    /* Save FITS transfer-loss matrices */
    float *f_asym = (float *) calloc((size_t) C * C, sizeof(float));
    float *f_dmod = (float *) calloc((size_t) C * C, sizeof(float));
    if (f_asym && f_dmod)
    {
        for (size_t q = 0; q < (size_t) C * C; q++)
        {
            f_asym[q] = (float) xfer_asym[q];
            f_dmod[q] = (float) d_model[q];
        }
        long        naxes[2] = { (long) C, (long) C };
        mlt_fits_kw kws[7]   = {
            { "KSTAR2", 'L', 0.0, (long) k2, "", "Intrinsic K*(2% ZOH var)" },
            { "KSTAR5", 'L', 0.0, (long) k5, "", "Intrinsic K*(5% ZOH var)" },
            { "R2ISO", 'D', r2_iso, 0, "", "Isotropic descriptor R^2" },
            { "R2ANISO", 'D', r2_an, 0, "", "NNLS anisotropic metric R^2" },
            { "RLIMREC", 'D', rlim_rec, 0, "", "Recommended rlim=sqrt(eps_tol)" },
            { "ACTFAC", 'D', act_fac, 0, "", "Actuator-crossing factor tau/dm_dx" },
            { "ACTSCALE", 'L', 0.0, (long) (p_act_scale != 0), "", "1=actuator-crossing units" },
        };
        char path_a[4096], path_d[4096];
        snprintf(path_a, sizeof(path_a), "%s/pf_validity_xfer_asym.fits", p_outdir);
        snprintf(path_d, sizeof(path_d), "%s/pf_validity_dmodel.fits", p_outdir);
        (void) mlt_write_fits_f32(path_a, f_asym, 2, naxes, kws, 7);
        (void) mlt_write_fits_f32(path_d, f_dmod, 2, naxes, kws, 7);
    }
    free(f_asym);
    free(f_dmod);

    /* Save machine-readable JSON calibration profile */
    char jpath[4096];
    if (p_outjson[0] != '\0')
    {
        snprintf(jpath, sizeof(jpath), "%s", p_outjson);
    }
    else
    {
        snprintf(jpath, sizeof(jpath), "%s/pf_validity_calib.json", p_outdir);
    }
    FILE *jf = fopen(jpath, "w");
    if (jf != NULL)
    {
        fprintf(jf, "{\n");
        fprintf(jf, "  \"nframes\": %u,\n", T);
        fprintf(jf, "  \"nwin\": %u,\n", C);
        fprintf(jf, "  \"mode_range\": [%u, %u],\n", m0, m0 + B);
        fprintf(jf, "  \"order\": %u,\n", P);
        fprintf(jf, "  \"latency_fr\": %.4f,\n", lat);
        fprintf(jf, "  \"frate_hz\": %.2f,\n", p_frate_hz);
        fprintf(jf, "  \"dm_dx_m\": %.6f,\n", p_dm_dx);
        fprintf(jf, "  \"act_scale\": %d,\n", (p_act_scale != 0) ? 1 : 0);
        fprintf(jf, "  \"act_shift_factor\": %.6f,\n", act_fac);
        fprintf(jf, "  \"desc_source\": \"%s\",\n", has_csv ? "regime_csv" : "modal_internal");
        fprintf(jf, "  \"vr_global_lovo_pct\": %.4f,\n", o_vr_glob);
        fprintf(jf, "  \"vr_local_kfold_pct\": %.4f,\n", o_vr_local);
        fprintf(jf, "  \"intrinsic_k\": {\"1pct\": %u, \"2pct\": %u, \"5pct\": %u, \"10pct\": %u},\n",
                k1, k2, k5, k10);
        fprintf(jf, "  \"r2_iso\": %.6f,\n", r2_iso);
        fprintf(jf, "  \"r2_aniso\": %.6f,\n", r2_an);
        fprintf(jf, "  \"spearman_iso\": %.6f,\n", rho_iso);
        fprintf(jf, "  \"spearman_aniso\": %.6f,\n", rho_an);
        fprintf(jf, "  \"eps_tol\": %.6f,\n", eps_t);
        fprintf(jf, "  \"rlim_recommended\": %.6f,\n", rlim_rec);
        fprintf(jf, "  \"desc_scales\": [%.6f, %.6f, %.6f, %.6f],\n",
                s_cal[0], s_cal[1], s_cal[2], s_cal[3]);
        fprintf(jf, "  \"axis_rvalid_eps\": [%.6f, %.6f, %.6f, %.6f]\n",
                (s_cal[0] > 1.0e-9) ? (rlim_rec / s_cal[0]) : -1.0,
                (s_cal[1] > 1.0e-9) ? (rlim_rec / s_cal[1]) : -1.0,
                (s_cal[2] > 1.0e-9) ? (rlim_rec / s_cal[2]) : -1.0,
                (s_cal[3] > 1.0e-9) ? (rlim_rec / s_cal[3]) : -1.0);
        fprintf(jf, "}\n");
        fclose(jf);
    }

    if (!dcquiet)
    {
        printf("mlt.pfvalid: T=%u C=%u B=%u P=%u | VR(glob=%.2f%%, loc=%.2f%%) | "
               "K*(2%%=%u, 5%%=%u) | R2(iso=%.3f -> aniso=%.3f) rho(%.3f -> %.3f) | "
               "s=[%.3f, %.3f, %.3f, %.3f] rlim(%.0f%%)=%.4f\n",
               T, C, B, P, o_vr_glob, o_vr_local, k2, k5, r2_iso, r2_an, rho_iso, rho_an,
               s_cal[0], s_cal[1], s_cal[2], s_cal[3], 100.0 * eps_t, rlim_rec);
    }

    free(ol_raw);
    free(ol_blk);
    free(sc_m);
    free(X);
    free(Y);
    free(G_all);
    free(R_all);
    free(W_all);
    free(G_tot);
    free(R_tot);
    free(G_tmp);
    free(R_tmp);
    free(W_tmp);
    return RETURN_SUCCESS;
}

static MILK_HOT errno_t pfvalid_compute(const MILK_RUNNABLE *self)
{
    errno_t ret = RETURN_SUCCESS;
    DEBUG_TRACE_FSTART();
    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    ret = pfvalid_run();
    MILK_PROCINFO_END(self)
    if (dcfpsptr != NULL)
    {
        fpsresync_modvar_to_fps(dcfpsptr, dcfpsbindings, dcfpsnbindings);
    }
    DEBUG_TRACE_FEXIT();
    return ret;
}

const MILK_RUNNABLE runnable_mlt_pfvalid = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name         = "mltpfvalid",
              .cmdkey           = "pfvalid",
              .description      = "calibrate predictive-filter validity range, rlim, & regime metric",
              .description_long = "Build C x C empirical OOS predictive-filter transfer-loss "
                                  "matrix across temporal windows, compute intrinsic K*(eps), "
                                  "and learn NNLS anisotropic metric scales with actuator-crossing "
                                  "shift wind normalization." },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(mlt_pfvalid),
    .compute = pfvalid_compute,
};

EXPORT_FPSEXEC(milk, "mlt-pfvalid", runnable_mlt_pfvalid);
