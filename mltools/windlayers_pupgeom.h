// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    windlayers_pupgeom.h
 * @brief   Self-contained temporal-variance 4-pupil geometry detector for Pyramid WFS cubes
 *
 * Pure C (libm + optional OpenMP, zero external dependencies).
 * Locates all 4 Pyramid WFS pupil centers (xc[4], yc[4]) and outer radii (rout[4])
 * from a cube of turbulent WFS frames by minimizing the temporal variance of the
 * aligned 4-pupil sum (equivalently minimizing noise-unbiased cross-pupil covariances).
 *
 * Ordering of returned pupils: 0=BL, 1=TL, 2=BR, 3=TR.
 */

#ifndef MLTOOLS_WINDLAYERS_PUPGEOM_H
#define MLTOOLS_WINDLAYERS_PUPGEOM_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#    include <omp.h>
#endif

static inline float wlpg_sample_bilinear(const float *im,
                                         uint32_t     nx,
                                         uint32_t     ny,
                                         float        x,
                                         float        y)
{
    if (x < 0.0f || y < 0.0f || x > (float) (nx - 1u) || y > (float) (ny - 1u))
    {
        return 0.0f;
    }
    int          x0 = (int) floorf(x);
    int          y0 = (int) floorf(y);
    int          x1 = (x0 + 1 < (int) nx) ? (x0 + 1) : x0;
    int          y1 = (y0 + 1 < (int) ny) ? (y0 + 1) : y0;
    float        fx = x - (float) x0;
    float        fy = y - (float) y0;
    const float *r0 = im + (size_t) y0 * nx;
    const float *r1 = im + (size_t) y1 * nx;
    float        v0 = r0[x0] + fx * (r0[x1] - r0[x0]);
    float        v1 = r1[x0] + fx * (r1[x1] - r1[x0]);
    return v0 + fy * (v1 - v0);
}

static inline int wlpg_solve_3x3(double A[3][3], double b[3], double x[3])
{
    double M[3][4];
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            M[i][j] = A[i][j];
        }
        M[i][3] = b[i];
    }
    for (int col = 0; col < 3; col++)
    {
        int    piv = col;
        double am  = fabs(M[col][col]);
        for (int r = col + 1; r < 3; r++)
        {
            if (fabs(M[r][col]) > am)
            {
                am  = fabs(M[r][col]);
                piv = r;
            }
        }
        if (am < 1e-12)
        {
            return -1;
        }
        if (piv != col)
        {
            for (int j = col; j < 4; j++)
            {
                double t  = M[col][j];
                M[col][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        double d = M[col][col];
        for (int r = col + 1; r < 3; r++)
        {
            double f = M[r][col] / d;
            for (int j = col; j < 4; j++)
            {
                M[r][j] -= f * M[col][j];
            }
        }
    }
    for (int i = 2; i >= 0; i--)
    {
        double s = M[i][3];
        for (int j = i + 1; j < 3; j++)
        {
            s -= M[i][j] * x[j];
        }
        x[i] = s / M[i][i];
    }
    return 0;
}

static int wlpg_cmp_double(const void *a, const void *b)
{
    double da = *(const double *) a;
    double db = *(const double *) b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline double wlpg_percentile(const double *vals, size_t n, double frac)
{
    if (vals == NULL || n == 0u)
    {
        return 0.0;
    }
    double *tmp = (double *) malloc(n * sizeof(double));
    if (tmp == NULL)
    {
        return vals[0];
    }
    memcpy(tmp, vals, n * sizeof(double));
    qsort(tmp, n, sizeof(double), wlpg_cmp_double);
    if (frac <= 0.0)
    {
        double r = tmp[0];
        free(tmp);
        return r;
    }
    if (frac >= 1.0)
    {
        double r = tmp[n - 1u];
        free(tmp);
        return r;
    }
    double pos = frac * (double) (n - 1u);
    size_t i0  = (size_t) floor(pos);
    size_t i1  = (i0 + 1u < n) ? (i0 + 1u) : i0;
    double f   = pos - (double) i0;
    double r   = tmp[i0] + f * (tmp[i1] - tmp[i0]);
    free(tmp);
    return r;
}

static inline uint32_t wlpg_next_pow2(uint32_t v)
{
    uint32_t p = 8u;
    while (p < v && p < (1u << 30))
    {
        p <<= 1u;
    }
    return p;
}

static inline void wlpg_fft1d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++)
    {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u)
        {
            j ^= bit;
        }
        j ^= bit;
        if (i < j)
        {
            double tr = re[i];
            re[i]     = re[j];
            re[j]     = tr;
            double ti = im[i];
            im[i]     = im[j];
            im[j]     = ti;
        }
    }
    const double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u)
    {
        double   ang  = sign * (2.0 * 3.14159265358979323846) / (double) len;
        double   wlr  = cos(ang);
        double   wli  = sin(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len)
        {
            double wr = 1.0;
            double wi = 0.0;
            for (uint32_t j = 0u; j < half; j++)
            {
                uint32_t u  = i + j;
                uint32_t v  = u + half;
                double   vr = re[v] * wr - im[v] * wi;
                double   vi = re[v] * wi + im[v] * wr;
                re[v]       = re[u] - vr;
                im[v]       = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlr - wi * wli;
                wi         = wr * wli + wi * wlr;
                wr         = nwr;
            }
        }
    }
    if (inv)
    {
        double invn = 1.0 / (double) n;
        for (uint32_t i = 0u; i < n; i++)
        {
            re[i] *= invn;
            im[i] *= invn;
        }
    }
}

static inline void wlpg_fft2d(double  *re,
                              double  *im,
                              uint32_t nx,
                              uint32_t ny,
                              int      inv,
                              double  *tmp_re,
                              double  *tmp_im)
{
    for (uint32_t y = 0u; y < ny; y++)
    {
        wlpg_fft1d(re + (size_t) y * nx, im + (size_t) y * nx, nx, inv);
    }
    for (uint32_t x = 0u; x < nx; x++)
    {
        for (uint32_t y = 0u; y < ny; y++)
        {
            tmp_re[y] = re[(size_t) y * nx + x];
            tmp_im[y] = im[(size_t) y * nx + x];
        }
        wlpg_fft1d(tmp_re, tmp_im, ny, inv);
        for (uint32_t y = 0u; y < ny; y++)
        {
            re[(size_t) y * nx + x] = tmp_re[y];
            im[(size_t) y * nx + x] = tmp_im[y];
        }
    }
}

static inline void wlpg_bicubic_eval(const double *tab,
                                     int           nx,
                                     int           ny,
                                     double        x,
                                     double        y,
                                     double       *val_out,
                                     double       *gx_out,
                                     double       *gy_out)
{
    int ix = (int) floor(x);
    int iy = (int) floor(y);
    if (ix < 1) ix = 1;
    else if (ix > nx - 3) ix = nx - 3;
    if (iy < 1) iy = 1;
    else if (iy > ny - 3) iy = ny - 3;
    double fx = x - (double) ix;
    double fy = y - (double) iy;
    if (fx < 0.0) fx = 0.0;
    else if (fx > 1.0) fx = 1.0;
    if (fy < 0.0) fy = 0.0;
    else if (fy > 1.0) fy = 1.0;

    double fx2    = fx * fx;
    double fx3    = fx2 * fx;
    double wx[4]  = { -0.5 * fx + fx2 - 0.5 * fx3, 1.0 - 2.5 * fx2 + 1.5 * fx3,
                      0.5 * fx + 2.0 * fx2 - 1.5 * fx3, -0.5 * fx2 + 0.5 * fx3 };
    double dwx[4] = { -0.5 + 2.0 * fx - 1.5 * fx2, -5.0 * fx + 4.5 * fx2,
                      0.5 + 4.0 * fx - 4.5 * fx2, -1.0 * fx + 1.5 * fx2 };
    double fy2    = fy * fy;
    double fy3    = fy2 * fy;
    double wy[4]  = { -0.5 * fy + fy2 - 0.5 * fy3, 1.0 - 2.5 * fy2 + 1.5 * fy3,
                      0.5 * fy + 2.0 * fy2 - 1.5 * fy3, -0.5 * fy2 + 0.5 * fy3 };
    double dwy[4] = { -0.5 + 2.0 * fy - 1.5 * fy2, -5.0 * fy + 4.5 * fy2,
                      0.5 + 4.0 * fy - 4.5 * fy2, -1.0 * fy + 1.5 * fy2 };

    double val = 0.0, gx = 0.0, gy = 0.0;
    for (int j = 0; j < 4; j++)
    {
        const double *row = tab + (size_t) (iy + j - 1) * (size_t) nx;
        double        rv  = wx[0] * row[ix - 1] + wx[1] * row[ix] + wx[2] * row[ix + 1] +
                            wx[3] * row[ix + 2];
        double        rgx = dwx[0] * row[ix - 1] + dwx[1] * row[ix] + dwx[2] * row[ix + 1] +
                            dwx[3] * row[ix + 2];
        val += wy[j] * rv;
        gx += wy[j] * rgx;
        gy += dwy[j] * rv;
    }
    *val_out = val;
    *gx_out  = gx;
    *gy_out  = gy;
}

static inline void wlpg_p_to_delta(const double p[6], double dx[4], double dy[4])
{
    double ax = p[0], ay = p[1], bx = p[2], by = p[3], cx = p[4], cy = p[5];
    dx[0] = -ax - bx + cx;
    dy[0] = -ay - by + cy;
    dx[1] = -ax + bx - cx;
    dy[1] = -ay + by - cy;
    dx[2] = +ax - bx - cx;
    dy[2] = +ay - by - cy;
    dx[3] = +ax + bx + cx;
    dy[3] = +ay + by + cy;
}

static inline int wlpg_align_diag_pair_sums(const float  *img_net,
                                            uint32_t      nx,
                                            uint32_t      ny,
                                            double        cx0,
                                            double        cy0,
                                            const double  del_x[4],
                                            const double  del_y[4],
                                            double        sep_min,
                                            double       *dx_out,
                                            double       *dy_out)
{
    *dx_out = 0.0;
    *dy_out = 0.0;
    int r_c = (int) ceil(0.49 * sep_min) + 2;
    if (r_c < 4)
    {
        return -1;
    }
    int      W   = 2 * r_c + 1;
    size_t   nw2 = (size_t) W * (size_t) W;
    uint32_t P   = wlpg_next_pow2((uint32_t) (2 * W));
    size_t   np2 = (size_t) P * (size_t) P;

    float  *s03 = (float *) calloc(nw2, sizeof(float));
    float  *s12 = (float *) calloc(nw2, sizeof(float));
    float  *e03 = (float *) calloc(nw2, sizeof(float));
    float  *e12 = (float *) calloc(nw2, sizeof(float));
    double *ar  = (double *) calloc(np2, sizeof(double));
    double *ai  = (double *) calloc(np2, sizeof(double));
    double *br  = (double *) calloc(np2, sizeof(double));
    double *bi  = (double *) calloc(np2, sizeof(double));
    double *tr  = (double *) malloc((size_t) P * sizeof(double));
    double *ti  = (double *) malloc((size_t) P * sizeof(double));
    if (!s03 || !s12 || !e03 || !e12 || !ar || !ai || !br || !bi || !tr || !ti)
    {
        free(s03); free(s12); free(e03); free(e12);
        free(ar); free(ai); free(br); free(bi); free(tr); free(ti);
        return -1;
    }

    for (int j = 0; j < W; j++)
    {
        double v = (double) (j - r_c);
        for (int i = 0; i < W; i++)
        {
            double u   = (double) (i - r_c);
            size_t idx = (size_t) j * (size_t) W + (size_t) i;
            for (int q = 0; q < 4; q++)
            {
                double xq = cx0 + del_x[q] + u;
                double yq = cy0 + del_y[q] + v;
                if (xq < 0.0 || xq > (double) (nx - 1u) || yq < 0.0 || yq > (double) (ny - 1u))
                {
                    continue;
                }
                int vor_ok = 1;
                for (int r = 0; r < 4; r++)
                {
                    if (r == q) continue;
                    double drx = del_x[r] - del_x[q];
                    double dry = del_y[r] - del_y[q];
                    if (u * drx + v * dry > 0.5 * (drx * drx + dry * dry) - 0.5)
                    {
                        vor_ok = 0;
                        break;
                    }
                }
                if (!vor_ok) continue;
                float val = wlpg_sample_bilinear(img_net, nx, ny, (float) xq, (float) yq);
                if (q == 0 || q == 3) s03[idx] += val;
                else s12[idx] += val;
            }
        }
    }

    double gsum0 = 0.0, gsum1 = 0.0;
    size_t gcnt0 = 0u, gcnt1 = 0u;
    for (int j = 1; j < W - 1; j++)
    {
        for (int i = 1; i < W - 1; i++)
        {
            size_t idx = (size_t) j * (size_t) W + (size_t) i;
            float  gx0 = (s03[idx - (size_t) W + 1u] + 2.0f * s03[idx + 1u] +
                          s03[idx + (size_t) W + 1u]) -
                         (s03[idx - (size_t) W - 1u] + 2.0f * s03[idx - 1u] +
                          s03[idx + (size_t) W - 1u]);
            float  gy0 = (s03[idx + (size_t) W - 1u] + 2.0f * s03[idx + (size_t) W] +
                          s03[idx + (size_t) W + 1u]) -
                         (s03[idx - (size_t) W - 1u] + 2.0f * s03[idx - (size_t) W] +
                          s03[idx - (size_t) W + 1u]);
            float  g0  = hypotf(gx0, gy0);
            e03[idx]   = g0;
            if (g0 > 0.0f) { gsum0 += (double) g0; gcnt0++; }

            float gx1 = (s12[idx - (size_t) W + 1u] + 2.0f * s12[idx + 1u] +
                         s12[idx + (size_t) W + 1u]) -
                        (s12[idx - (size_t) W - 1u] + 2.0f * s12[idx - 1u] +
                         s12[idx + (size_t) W - 1u]);
            float gy1 = (s12[idx + (size_t) W - 1u] + 2.0f * s12[idx + (size_t) W] +
                         s12[idx + (size_t) W + 1u]) -
                        (s12[idx - (size_t) W - 1u] + 2.0f * s12[idx - (size_t) W] +
                         s12[idx - (size_t) W + 1u]);
            float g1  = hypotf(gx1, gy1);
            e12[idx]  = g1;
            if (g1 > 0.0f) { gsum1 += (double) g1; gcnt1++; }
        }
    }
    float sc0 = (gcnt0 > 0u) ? (float) (gsum0 / (double) gcnt0) : 1.0f;
    float sc1 = (gcnt1 > 0u) ? (float) (gsum1 / (double) gcnt1) : 1.0f;
    if (sc0 < 1e-12f) sc0 = 1.0f;
    if (sc1 < 1e-12f) sc1 = 1.0f;

    double rlim2 = (0.48 * sep_min) * (0.48 * sep_min);
    double m0 = 0.0, m1 = 0.0;
    size_t mc = 0u;
    for (int j = 0; j < W; j++)
    {
        double v = (double) (j - r_c);
        for (int i = 0; i < W; i++)
        {
            double u   = (double) (i - r_c);
            size_t idx = (size_t) j * (size_t) W + (size_t) i;
            e03[idx]   = e03[idx] / (e03[idx] + sc0);
            e12[idx]   = e12[idx] / (e12[idx] + sc1);
            if (u * u + v * v <= rlim2)
            {
                m0 += (double) e03[idx];
                m1 += (double) e12[idx];
                mc++;
            }
        }
    }
    if (mc < 16u)
    {
        free(s03); free(s12); free(e03); free(e12);
        free(ar); free(ai); free(br); free(bi); free(tr); free(ti);
        return -1;
    }
    m0 /= (double) mc;
    m1 /= (double) mc;

    double e0_n2 = 0.0, e1_n2 = 0.0;
    for (int j = 0; j < W; j++)
    {
        double v = (double) (j - r_c);
        for (int i = 0; i < W; i++)
        {
            double u = (double) (i - r_c);
            if (u * u + v * v <= rlim2)
            {
                size_t src = (size_t) j * (size_t) W + (size_t) i;
                size_t dst = (size_t) j * (size_t) P + (size_t) i;
                double a   = (double) e03[src] - m0;
                double b   = (double) e12[src] - m1;
                ar[dst]    = a;
                br[dst]    = b;
                e0_n2 += a * a;
                e1_n2 += b * b;
            }
        }
    }
    double norm_den = sqrt(e0_n2 * e1_n2);
    if (norm_den < 1e-12)
    {
        free(s03); free(s12); free(e03); free(e12);
        free(ar); free(ai); free(br); free(bi); free(tr); free(ti);
        return -1;
    }

    wlpg_fft2d(ar, ai, P, P, 0, tr, ti);
    wlpg_fft2d(br, bi, P, P, 0, tr, ti);
    for (size_t i = 0; i < np2; i++)
    {
        double re = ar[i] * br[i] + ai[i] * bi[i];
        double im = ar[i] * bi[i] - ai[i] * br[i];
        ar[i]     = re;
        ai[i]     = im;
    }
    wlpg_fft2d(ar, ai, P, P, 1, tr, ti);

    int mlim = 8;
    if (mlim > (int) (P / 2u) - 2) mlim = (int) (P / 2u) - 2;
    int    best_dx = 0, best_dy = 0;
    double best_v = -1e30;
    for (int dy = -mlim; dy <= mlim; dy++)
    {
        uint32_t ky = (dy >= 0) ? (uint32_t) dy : (P + (uint32_t) dy);
        for (int dx = -mlim; dx <= mlim; dx++)
        {
            uint32_t kx = (dx >= 0) ? (uint32_t) dx : (P + (uint32_t) dx);
            double   v  = ar[(size_t) ky * P + kx];
            if (v > best_v)
            {
                best_v  = v;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    double sub_x = 0.0, sub_y = 0.0;
    if (best_dx > -mlim && best_dx < mlim)
    {
        uint32_t ky  = (best_dy >= 0) ? (uint32_t) best_dy : (P + (uint32_t) best_dy);
        uint32_t kxm = (best_dx - 1 >= 0) ? (uint32_t) (best_dx - 1) : (P + (uint32_t) (best_dx - 1));
        uint32_t kx0 = (best_dx >= 0) ? (uint32_t) best_dx : (P + (uint32_t) best_dx);
        uint32_t kxp = (best_dx + 1 >= 0) ? (uint32_t) (best_dx + 1) : (P + (uint32_t) (best_dx + 1));
        double   cm  = ar[(size_t) ky * P + kxm];
        double   c0  = ar[(size_t) ky * P + kx0];
        double   cp  = ar[(size_t) ky * P + kxp];
        double   den = cm - 2.0 * c0 + cp;
        if (den < -1e-12)
        {
            sub_x = 0.5 * (cm - cp) / den;
            if (sub_x > 0.5) sub_x = 0.5;
            else if (sub_x < -0.5) sub_x = -0.5;
        }
    }
    if (best_dy > -mlim && best_dy < mlim)
    {
        uint32_t kx  = (best_dx >= 0) ? (uint32_t) best_dx : (P + (uint32_t) best_dx);
        uint32_t kym = (best_dy - 1 >= 0) ? (uint32_t) (best_dy - 1) : (P + (uint32_t) (best_dy - 1));
        uint32_t ky0 = (best_dy >= 0) ? (uint32_t) best_dy : (P + (uint32_t) best_dy);
        uint32_t kyp = (best_dy + 1 >= 0) ? (uint32_t) (best_dy + 1) : (P + (uint32_t) (best_dy + 1));
        double   cm  = ar[(size_t) kym * P + kx];
        double   c0  = ar[(size_t) ky0 * P + kx];
        double   cp  = ar[(size_t) kyp * P + kx];
        double   den = cm - 2.0 * c0 + cp;
        if (den < -1e-12)
        {
            sub_y = 0.5 * (cm - cp) / den;
            if (sub_y > 0.5) sub_y = 0.5;
            else if (sub_y < -0.5) sub_y = -0.5;
        }
    }

    double zncc = best_v / norm_den;
    int    ok   = (zncc > 0.20) ? 0 : -1;
    if (ok == 0)
    {
        double dx_e = -0.5 * ((double) best_dx + sub_x);
        double dy_e = -0.5 * ((double) best_dy + sub_y);
        if (dx_e > 5.0) dx_e = 5.0;
        else if (dx_e < -5.0) dx_e = -5.0;
        if (dy_e > 5.0) dy_e = 5.0;
        else if (dy_e < -5.0) dy_e = -5.0;
        *dx_out = dx_e;
        *dy_out = dy_e;
    }

    free(s03); free(s12); free(e03); free(e12);
    free(ar); free(ai); free(br); free(bi); free(tr); free(ti);
    return ok;
}

static inline int wlpg_fit_aligned_sum_circle(const float  *img_net,
                                              uint32_t      nx,
                                              uint32_t      ny,
                                              double        cx0,
                                              double        cy0,
                                              const double  del_x[4],
                                              const double  del_y[4],
                                              double        sep_min,
                                              double       *cx_out,
                                              double       *cy_out,
                                              double       *rout_out)
{
    int r_canv = (int) ceil(0.50 * sep_min) + 6;
    if (r_canv < 6)
    {
        return -1;
    }
    int     W       = 2 * r_canv + 1;
    size_t  nw2     = (size_t) W * (size_t) W;
    float  *sm      = (float *) calloc(nw2, sizeof(float));
    double *pos_buf = (double *) malloc(nw2 * sizeof(double));
    if (sm == NULL || pos_buf == NULL)
    {
        free(sm);
        free(pos_buf);
        return -1;
    }

    double r_disk = 0.49 * sep_min;
    size_t npos   = 0u;
    for (int j = 0; j < W; j++)
    {
        double v = (double) (j - r_canv);
        for (int i = 0; i < W; i++)
        {
            double u   = (double) (i - r_canv);
            double acc = 0.0;
            int    cnt = 0;
            for (int q = 0; q < 4; q++)
            {
                double xq = cx0 + del_x[q] + u;
                double yq = cy0 + del_y[q] + v;
                if (xq < 0.0 || xq > (double) (nx - 1u) || yq < 0.0 || yq > (double) (ny - 1u))
                {
                    continue;
                }
                int vor_ok = 1;
                for (int r = 0; r < 4; r++)
                {
                    if (r == q) continue;
                    double drx = del_x[r] - del_x[q];
                    double dry = del_y[r] - del_y[q];
                    if (u * drx + v * dry > 0.5 * (drx * drx + dry * dry) - 0.5)
                    {
                        vor_ok = 0;
                        break;
                    }
                }
                if (!vor_ok) continue;
                acc += (double) wlpg_sample_bilinear(img_net, nx, ny, (float) xq, (float) yq);
                cnt++;
            }
            float sval = (cnt > 0) ? (float) (acc * (4.0 / (double) cnt)) : 0.0f;
            sm[(size_t) j * (size_t) W + (size_t) i] = sval;
            if (u * u + v * v <= r_disk * r_disk && sval > 0.0f)
            {
                pos_buf[npos++] = (double) sval;
            }
        }
    }

    double med_s = 1.0;
    if (npos > 0u)
    {
        double p30 = wlpg_percentile(pos_buf, npos, 0.30);
        size_t n2  = 0u;
        for (size_t k = 0; k < npos; k++)
        {
            if (pos_buf[k] > p30)
            {
                pos_buf[n2++] = pos_buf[k];
            }
        }
        med_s = (n2 > 0u) ? wlpg_percentile(pos_buf, n2, 0.50)
                          : wlpg_percentile(pos_buf, npos, 0.50);
        if (med_s < 1e-9) med_s = 1.0;
    }

    double su = 0.0, sv = 0.0;
    size_t nbw = 0u;
    for (int j = 0; j < W; j++)
    {
        double v = (double) (j - r_canv);
        for (int i = 0; i < W; i++)
        {
            double u = (double) (i - r_canv);
            if (u * u + v * v <= r_disk * r_disk &&
                (double) sm[(size_t) j * (size_t) W + (size_t) i] > 0.35 * med_s)
            {
                su += u;
                sv += v;
                nbw++;
            }
        }
    }
    double uc = (nbw > 0u) ? (su / (double) nbw) : 0.0;
    double vc = (nbw > 0u) ? (sv / (double) nbw) : 0.0;
    double rc = (nbw >= 9u) ? (sqrt((double) nbw / 3.1415926535897932) * 1.05) : (0.35 * sep_min);
    if (rc < 3.0) rc = 3.0;

    double r_max_lim = 0.495 * sep_min;
    for (int iter = 0; iter < 4; iter++)
    {
        double rlo = (iter == 0) ? 3.0 : (0.80 * rc);
        double rhi = (iter == 0) ? r_max_lim : (1.18 * rc);
        if (rlo < 3.0) rlo = 3.0;
        if (rhi > r_max_lim) rhi = r_max_lim;
        double px[72], py[72], pw[72];
        int    npts = 0;
        double rm_c = (double) r_canv - 2.0 - hypot(uc, vc);
        double rm   = (rhi < rm_c) ? rhi : rm_c;
        if (rm > rlo + 1.5)
        {
            double step  = 0.5;
            int    nstep = (int) floor((rm - rlo) / step);
            if (nstep > 255) nstep = 255;
            if (nstep >= 4)
            {
                for (int k = 0; k < 72; k++)
                {
                    double th = (2.0 * 3.1415926535897932 * (double) k) / 72.0;
                    double ct = cos(th);
                    double st = sin(th);
                    double drops[256];
                    double md = 0.0;
                    for (int s = 0; s <= nstep; s++)
                    {
                        double r  = rlo + (double) s * step;
                        float  vi = wlpg_sample_bilinear(sm, (uint32_t) W, (uint32_t) W,
                                                         (float) (uc + (r - 0.50) * ct + r_canv),
                                                         (float) (vc + (r - 0.50) * st + r_canv));
                        float  vo = wlpg_sample_bilinear(sm, (uint32_t) W, (uint32_t) W,
                                                         (float) (uc + (r + 0.50) * ct + r_canv),
                                                         (float) (vc + (r + 0.50) * st + r_canv));
                        double d  = (double) (vi - vo);
                        drops[s]  = d;
                        if (d > md) md = d;
                    }
                    if (md <= 0.05 * med_s) continue;
                    int best_s = -1;
                    for (int s = nstep - 1; s >= 1; s--)
                    {
                        if (drops[s] >= 0.45 * md && drops[s] >= drops[s - 1] &&
                            drops[s] >= drops[s + 1])
                        {
                            best_s = s;
                            break;
                        }
                    }
                    if (best_s < 0) continue;
                    double best_r = rlo + (double) best_s * step;
                    double dm = drops[best_s - 1], d0 = drops[best_s], dp = drops[best_s + 1];
                    double den = dm - 2.0 * d0 + dp;
                    if (den < -1e-12)
                    {
                        double off = 0.5 * (dm - dp) / den;
                        if (off > 0.5) off = 0.5;
                        else if (off < -0.5) off = -0.5;
                        best_r += off * step;
                    }
                    px[npts] = uc + best_r * ct;
                    py[npts] = vc + best_r * st;
                    pw[npts] = (drops[best_s] < med_s) ? drops[best_s] : med_s;
                    npts++;
                }
            }
        }
        if (npts >= 8)
        {
            double fx = uc, fy = vc, fr = rc;
            for (int rf = 0; rf < 2; rf++)
            {
                double A[3][3] = { { 0 } };
                double b[3]    = { 0 };
                int    nkeep   = 0;
                for (int i = 0; i < npts; i++)
                {
                    if (rf == 1 && fabs(hypot(px[i] - fx, py[i] - fy) - fr) > 1.2)
                    {
                        continue;
                    }
                    double w      = pw[i];
                    double rhs    = px[i] * px[i] + py[i] * py[i];
                    double row[3] = { 2.0 * px[i], 2.0 * py[i], 1.0 };
                    for (int a = 0; a < 3; a++)
                    {
                        b[a] += w * row[a] * rhs;
                        for (int c = 0; c < 3; c++)
                        {
                            A[a][c] += w * row[a] * row[c];
                        }
                    }
                    nkeep++;
                }
                double sol[3];
                if (nkeep >= 6 && wlpg_solve_3x3(A, b, sol) == 0)
                {
                    double r2 = sol[2] + sol[0] * sol[0] + sol[1] * sol[1];
                    if (r2 > 4.0)
                    {
                        fx = sol[0];
                        fy = sol[1];
                        fr = sqrt(r2);
                    }
                }
            }
            uc = fx;
            vc = fy;
            rc = fr;
        }
    }

    *cx_out   = cx0 + uc;
    *cy_out   = cy0 + vc;
    *rout_out = rc;

    free(sm);
    free(pos_buf);
    return 0;
}

typedef struct
{
    double *K_tabs[6];
    int     M;
    int     tab_w;
    int     c0x[4];
    int     c0y[4];
    double  dx_e;
    double  dy_e;
    double  lam_c;
} wlpg_xcov_obj_t;

static inline double wlpg_xcov_eval(const wlpg_xcov_obj_t *ctx, const double p[6], double grad[6])
{
    static const int    pairs[6][2] = { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 2 }, { 1, 3 }, { 2, 3 } };
    static const double sx_m[4][3]  = {
        { -1.0, -1.0, +1.0 },
        { -1.0, +1.0, -1.0 },
        { +1.0, -1.0, -1.0 },
        { +1.0, +1.0, +1.0 }
    };
    double del_x[4], del_y[4];
    wlpg_p_to_delta(p, del_x, del_y);

    double val    = 0.0;
    double gqx[4] = { 0.0, 0.0, 0.0, 0.0 };
    double gqy[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < 6; k++)
    {
        int    pi = pairs[k][0];
        int    qi = pairs[k][1];
        double du = (del_x[qi] - del_x[pi]) - (double) (ctx->c0x[qi] - ctx->c0x[pi]);
        double dv = (del_y[qi] - del_y[pi]) - (double) (ctx->c0y[qi] - ctx->c0y[pi]);
        double v, gx, gy;
        wlpg_bicubic_eval(ctx->K_tabs[k], ctx->tab_w, ctx->tab_w, 2.0 * du + (double) ctx->M,
                          2.0 * dv + (double) ctx->M, &v, &gx, &gy);
        gx *= 2.0;
        gy *= 2.0;
        val += v;
        gqx[qi] += gx;
        gqy[qi] += gy;
        gqx[pi] -= gx;
        gqy[pi] -= gy;
    }

    if (grad != NULL)
    {
        for (int m = 0; m < 3; m++)
        {
            double g0 = 0.0, g1 = 0.0;
            for (int q = 0; q < 4; q++)
            {
                g0 += sx_m[q][m] * gqx[q];
                g1 += sx_m[q][m] * gqy[q];
            }
            grad[2 * m]     = g0;
            grad[2 * m + 1] = g1;
        }
    }

    if (ctx->lam_c > 0.0)
    {
        double ex = p[4] - ctx->dx_e;
        double ey = p[5] - ctx->dy_e;
        val += 0.5 * ctx->lam_c * (ex * ex + ey * ey);
        if (grad != NULL)
        {
            grad[4] += ctx->lam_c * ex;
            grad[5] += ctx->lam_c * ey;
        }
    }
    return val;
}

/*
 * Quadrupole objective f_Q(p) = Var((I_0 + I_3) - (I_1 + I_2)) - sum_q Var(I_q)
 * = 2 * (K_03 + K_12 - K_01 - K_02 - K_13 - K_23).
 *
 * Scintillation s = -z * laplacian(W) cancels identically in Q = (I_0 + I_3) - (I_1 + I_2)
 * at all altitudes z, whereas an isotropic radial-separation error ds produces
 * Q = 8 * ds * G * W_xy. Refining the single isotropic radial-scaling mode ds via f_Q
 * removes the +z_eff / G scintillation bias present in Var(I_0 + I_1 + I_2 + I_3)
 * while preserving all other 5 DOFs.
 */
static inline double wlpg_xcov_eval_q(const wlpg_xcov_obj_t *ctx,
                                      const double           p[6],
                                      double                 grad[6])
{
    static const int    pairs[6][2] = { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 2 }, { 1, 3 }, { 2, 3 } };
    static const double qw[6]       = { -1.0, -1.0, +1.0, +1.0, -1.0, -1.0 };
    static const double sx_m[4][3]  = {
        { -1.0, -1.0, +1.0 },
        { -1.0, +1.0, -1.0 },
        { +1.0, -1.0, -1.0 },
        { +1.0, +1.0, +1.0 }
    };
    double del_x[4], del_y[4];
    wlpg_p_to_delta(p, del_x, del_y);

    double val    = 0.0;
    double gqx[4] = { 0.0, 0.0, 0.0, 0.0 };
    double gqy[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < 6; k++)
    {
        int    pi = pairs[k][0];
        int    qi = pairs[k][1];
        double du = (del_x[qi] - del_x[pi]) - (double) (ctx->c0x[qi] - ctx->c0x[pi]);
        double dv = (del_y[qi] - del_y[pi]) - (double) (ctx->c0y[qi] - ctx->c0y[pi]);
        double v, gx, gy;
        wlpg_bicubic_eval(ctx->K_tabs[k], ctx->tab_w, ctx->tab_w, 2.0 * du + (double) ctx->M,
                          2.0 * dv + (double) ctx->M, &v, &gx, &gy);
        gx *= 2.0;
        gy *= 2.0;
        double w = qw[k];
        val += w * v;
        gqx[qi] += w * gx;
        gqy[qi] += w * gy;
        gqx[pi] -= w * gx;
        gqy[pi] -= w * gy;
    }
    if (grad != NULL)
    {
        for (int m = 0; m < 3; m++)
        {
            double g0 = 0.0, g1 = 0.0;
            for (int q = 0; q < 4; q++)
            {
                g0 += sx_m[q][m] * gqx[q];
                g1 += sx_m[q][m] * gqy[q];
            }
            grad[2 * m]     = g0;
            grad[2 * m + 1] = g1;
        }
    }
    return val;
}

static inline void wlpg_debias_radial_quadrupole(const wlpg_xcov_obj_t *ctx, double p[6])
{
    double sa    = hypot(p[0], p[1]);
    double sb    = hypot(p[2], p[3]);
    double smean = 0.5 * (sa + sb);
    if (smean < 4.0)
    {
        return;
    }
    double       u[4] = { p[0] / smean, p[1] / smean, p[2] / smean, p[3] / smean };
    const double h    = 0.25;
    double       pp[6], pm[6];
    memcpy(pp, p, sizeof(pp));
    memcpy(pm, p, sizeof(pm));
    for (int i = 0; i < 4; i++)
    {
        pp[i] += h * u[i];
        pm[i] -= h * u[i];
    }
    double f0_q   = wlpg_xcov_eval_q(ctx, p, NULL);
    double fp_q   = wlpg_xcov_eval_q(ctx, pp, NULL);
    double fm_q   = wlpg_xcov_eval_q(ctx, pm, NULL);
    double curv_q = (fp_q + fm_q - 2.0 * f0_q) / (h * h);

    double f0_s   = wlpg_xcov_eval(ctx, p, NULL);
    double fp_s   = wlpg_xcov_eval(ctx, pp, NULL);
    double fm_s   = wlpg_xcov_eval(ctx, pm, NULL);
    double curv_s = (fp_s + fm_s - 2.0 * f0_s) / (h * h);

    if (f0_q >= 0.0 || curv_q <= 1e-12 || (curv_s > 1e-12 && curv_q < 0.20 * curv_s))
    {
        return;
    }

    double ds    = 0.0;
    double cur_f = f0_q;
    double pt[6];
    memcpy(pt, p, sizeof(pt));
    for (int it = 0; it < 16; it++)
    {
        double g[6];
        for (int i = 0; i < 4; i++) pt[i] = p[i] + ds * u[i];
        cur_f     = wlpg_xcov_eval_q(ctx, pt, g);
        double df = g[0] * u[0] + g[1] * u[1] + g[2] * u[2] + g[3] * u[3];
        if (fabs(df) < 1e-12)
        {
            break;
        }
        const double dh = 0.05;
        double       gp[6], gm[6];
        for (int i = 0; i < 4; i++) pp[i] = p[i] + (ds + dh) * u[i];
        for (int i = 0; i < 4; i++) pm[i] = p[i] + (ds - dh) * u[i];
        (void) wlpg_xcov_eval_q(ctx, pp, gp);
        (void) wlpg_xcov_eval_q(ctx, pm, gm);
        double dfp = gp[0] * u[0] + gp[1] * u[1] + gp[2] * u[2] + gp[3] * u[3];
        double dfm = gm[0] * u[0] + gm[1] * u[1] + gm[2] * u[2] + gm[3] * u[3];
        double d2f = (dfp - dfm) / (2.0 * dh);
        if (d2f < 0.25 * curv_q)
        {
            d2f = curv_q;
        }
        double step = -df / d2f;
        if (step > 0.25) step = 0.25;
        else if (step < -0.25) step = -0.25;
        if (fabs(step) < 1e-6)
        {
            break;
        }
        double alpha    = 1.0;
        int    accepted = 0;
        for (int ls = 0; ls < 10; ls++)
        {
            double ds_new = ds + alpha * step;
            if (ds_new > 0.5) ds_new = 0.5;
            else if (ds_new < -0.5) ds_new = -0.5;
            for (int i = 0; i < 4; i++) pt[i] = p[i] + ds_new * u[i];
            double fn = wlpg_xcov_eval_q(ctx, pt, NULL);
            if (fn < cur_f)
            {
                ds       = ds_new;
                cur_f    = fn;
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted)
        {
            break;
        }
    }
    for (int i = 0; i < 4; i++)
    {
        p[i] += ds * u[i];
    }
}

static inline void wlpg_min2d_bicubic(const double *tab, int M, double *u_out, double *v_out)
{
    const int tab_w = 2 * M + 1;
    const int lim   = (M > 2) ? (M - 2) : 1;

    int    best_du = 0;
    int    best_dv = 0;
    double best_v  = tab[(size_t) M * (size_t) tab_w + (size_t) M];
    for (int dv = -lim; dv <= lim; dv++)
    {
        const double *row = tab + (size_t) (dv + M) * (size_t) tab_w;
        for (int du = -lim; du <= lim; du++)
        {
            double v = row[du + M];
            if (v < best_v)
            {
                best_v  = v;
                best_du = du;
                best_dv = dv;
            }
        }
    }

    double u = (double) best_du;
    double v = (double) best_dv;
    double f = 0.0, gx = 0.0, gy = 0.0;
    wlpg_bicubic_eval(tab, tab_w, tab_w, u + (double) M, v + (double) M, &f, &gx, &gy);

    double B00 = 1.0, B01 = 0.0, B11 = 1.0;
    {
        const double h = 0.5;
        double       fp, fm, d1, d2, hdiag = 0.0;
        wlpg_bicubic_eval(tab, tab_w, tab_w, u + h + (double) M, v + (double) M, &fp, &d1, &d2);
        wlpg_bicubic_eval(tab, tab_w, tab_w, u - h + (double) M, v + (double) M, &fm, &d1, &d2);
        double cx = (fp + fm - 2.0 * f) / (h * h);
        wlpg_bicubic_eval(tab, tab_w, tab_w, u + (double) M, v + h + (double) M, &fp, &d1, &d2);
        wlpg_bicubic_eval(tab, tab_w, tab_w, u + (double) M, v - h + (double) M, &fm, &d1, &d2);
        double cy = (fp + fm - 2.0 * f) / (h * h);
        if (cx > 0.0) hdiag += cx;
        if (cy > 0.0) hdiag += cy;
        if (hdiag > 1e-12)
        {
            B00 = 2.0 / hdiag;
            B11 = 2.0 / hdiag;
        }
    }

    for (int it = 0; it < 28; it++)
    {
        if (gx * gx + gy * gy < 1e-20) break;
        double dx = -(B00 * gx + B01 * gy);
        double dy = -(B01 * gx + B11 * gy);
        double dg = dx * gx + dy * gy;
        if (dg >= 0.0)
        {
            double sc = 0.5 * (B00 + B11);
            if (sc <= 0.0) sc = 1.0;
            B00 = sc; B01 = 0.0; B11 = sc;
            dx = -sc * gx;
            dy = -sc * gy;
            dg = dx * gx + dy * gy;
        }
        double dmax = (fabs(dx) > fabs(dy)) ? fabs(dx) : fabs(dy);
        if (dmax > 0.75)
        {
            double sc = 0.75 / dmax;
            dx *= sc; dy *= sc; dg *= sc;
        }
        if (dmax < 1e-6) break;

        double alpha = 1.0, un = u, vn = v, fn = f;
        int    accepted = 0;
        for (int ls = 0; ls < 12; ls++)
        {
            double ut = u + alpha * dx;
            double vt = v + alpha * dy;
            if (ut > (double) lim) ut = (double) lim;
            else if (ut < -(double) lim) ut = -(double) lim;
            if (vt > (double) lim) vt = (double) lim;
            else if (vt < -(double) lim) vt = -(double) lim;
            double d1, d2;
            wlpg_bicubic_eval(tab, tab_w, tab_w, ut + (double) M, vt + (double) M, &fn, &d1, &d2);
            if (fn <= f + 1e-4 * alpha * dg)
            {
                un = ut; vn = vt; accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        double gxn = 0.0, gyn = 0.0;
        wlpg_bicubic_eval(tab, tab_w, tab_w, un + (double) M, vn + (double) M, &fn, &gxn, &gyn);
        double sx = un - u, sy_s = vn - v;
        double yx = gxn - gx, yy_s = gyn - gy;
        double sdoty = sx * yx + sy_s * yy_s;
        u = un; v = vn; f = fn; gx = gxn; gy = gyn;
        if (sdoty > 1e-18)
        {
            double rho = 1.0 / sdoty;
            double By0 = B00 * yx + B01 * yy_s;
            double By1 = B01 * yx + B11 * yy_s;
            double yBy = yx * By0 + yy_s * By1;
            double fac = (1.0 + rho * yBy) * rho;
            B00 += fac * sx * sx - 2.0 * rho * By0 * sx;
            B01 += fac * sx * sy_s - rho * (By0 * sy_s + sx * By1);
            B11 += fac * sy_s * sy_s - 2.0 * rho * By1 * sy_s;
        }
    }

    *u_out = 0.5 * u;
    *v_out = 0.5 * v;
}

/**
 * wl_detect_pupils_cube() - Detect 4 Pyramid WFS pupil centers and outer radii
 *                           by minimizing the temporal variance of the 4-pupil sum.
 *
 * Return: 0 on success (filling out_cx[4], out_cy[4], out_rout[4]), -1 if unable
 *         to detect a significant 4-pupil anti-correlation signal.
 */
static int wl_detect_pupils_cube(const float *cube,
                                 uint32_t     nx,
                                 uint32_t     ny,
                                 uint32_t     nframes,
                                 double       out_cx[4],
                                 double       out_cy[4],
                                 double       out_rout[4])
{
    if (cube == NULL || out_cx == NULL || out_cy == NULL || out_rout == NULL || nx < 16u ||
        ny < 16u || nframes < 4u)
    {
        return -1;
    }

    const size_t nimg = (size_t) nx * (size_t) ny;
    uint32_t     cb   = ((nx < ny) ? nx : ny) / 12u;
    if (cb < 2u) cb = 2u;
    if (cb > 8u) cb = 8u;

    double   *bg_fr    = (double *) malloc((size_t) nframes * sizeof(double));
    double   *fflux    = (double *) malloc((size_t) nframes * sizeof(double));
    uint32_t *good_idx = (uint32_t *) malloc((size_t) nframes * sizeof(uint32_t));
    if (!bg_fr || !fflux || !good_idx)
    {
        free(bg_fr); free(fflux); free(good_idx);
        return -1;
    }

    for (uint32_t t = 0u; t < nframes; t++)
    {
        const float *fr = cube + (size_t) t * nimg;
        double       bs = 0.0;
        size_t       bc = 0u;
        for (uint32_t y = 0u; y < cb; y++)
        {
            for (uint32_t x = 0u; x < cb; x++)
            {
                bs += (double) fr[(size_t) y * nx + x];
                bs += (double) fr[(size_t) y * nx + (nx - 1u - x)];
                bs += (double) fr[(size_t) (ny - 1u - y) * nx + x];
                bs += (double) fr[(size_t) (ny - 1u - y) * nx + (nx - 1u - x)];
                bc += 4u;
            }
        }
        bg_fr[t] = (bc > 0u) ? (bs / (double) bc) : 0.0;
    }
    double bg_corner = wlpg_percentile(bg_fr, nframes, 0.50);

    for (uint32_t t = 0u; t < nframes; t++)
    {
        const float *fr = cube + (size_t) t * nimg;
        double       fs = 0.0;
        for (size_t i = 0; i < nimg; i++) fs += (double) fr[i] - bg_corner;
        fflux[t] = fs;
    }
    double   fmed  = wlpg_percentile(fflux, nframes, 0.50);
    uint32_t ngood = 0u;
    for (uint32_t t = 0u; t < nframes; t++)
    {
        if (fmed <= 0.0 || fflux[t] > 0.25 * fmed)
        {
            good_idx[ngood++] = t;
        }
    }
    free(bg_fr);
    free(fflux);
    if (ngood < 4u)
    {
        free(good_idx);
        return -1;
    }

    uint32_t  T        = (ngood > 128u) ? 128u : ngood;
    float    *mean_net = (float *) calloc(nimg, sizeof(float));
    float    *dX       = (float *) malloc((size_t) T * nimg * sizeof(float));
    double   *e_fr     = (double *) malloc((size_t) T * sizeof(double));
    uint32_t *keep_t   = (uint32_t *) malloc((size_t) T * sizeof(uint32_t));
    if (!mean_net || !dX || !e_fr || !keep_t)
    {
        free(good_idx); free(mean_net); free(dX); free(e_fr); free(keep_t);
        return -1;
    }

    for (uint32_t k = 0u; k < T; k++)
    {
        uint32_t     src_t = good_idx[(uint32_t) (((uint64_t) k * ngood) / T)];
        const float *fr    = cube + (size_t) src_t * nimg;
        float       *dst   = dX + (size_t) k * nimg;
        memcpy(dst, fr, nimg * sizeof(float));
        for (size_t i = 0; i < nimg; i++) mean_net[i] += fr[i];
    }
    free(good_idx);

    float  invT    = 1.0f / (float) T;
    double mean_s  = 0.0;
    double mean_s2 = 0.0;
    for (size_t i = 0; i < nimg; i++)
    {
        double v    = (double) (mean_net[i] * invT) - bg_corner;
        mean_net[i] = (v > 0.0) ? (float) v : 0.0f;
        mean_s += v;
        mean_s2 += v * v;
    }
    double mean_var = mean_s2 / (double) nimg - (mean_s / (double) nimg) * (mean_s / (double) nimg);
    if (mean_var < 0.0) mean_var = 0.0;

    uint32_t nblk = (T >= 24u) ? (T / 16u) : 1u;
    if (nblk < 1u) nblk = 1u;
    float *blk_mean = (float *) calloc(nimg, sizeof(float));
    if (blk_mean == NULL)
    {
        free(mean_net); free(dX); free(e_fr); free(keep_t);
        return -1;
    }
    for (uint32_t b = 0u; b < nblk; b++)
    {
        uint32_t t0 = (uint32_t) (((uint64_t) b * T) / nblk);
        uint32_t t1 = (uint32_t) (((uint64_t) (b + 1u) * T) / nblk);
        uint32_t nb = t1 - t0;
        memset(blk_mean, 0, nimg * sizeof(float));
        for (uint32_t k = t0; k < t1; k++)
        {
            const float *fr = dX + (size_t) k * nimg;
            for (size_t i = 0; i < nimg; i++) blk_mean[i] += fr[i];
        }
        float invb = 1.0f / (float) nb;
        for (size_t i = 0; i < nimg; i++) blk_mean[i] *= invb;
        for (uint32_t k = t0; k < t1; k++)
        {
            float *fr = dX + (size_t) k * nimg;
            double e  = 0.0;
            for (size_t i = 0; i < nimg; i++)
            {
                float dv = fr[i] - blk_mean[i];
                fr[i]    = dv;
                e += (double) dv * (double) dv;
            }
            e_fr[k] = e / (double) nimg;
        }
    }
    free(blk_mean);

    double emed = wlpg_percentile(e_fr, T, 0.50);
    if (emed <= 1e-10 * (mean_var + 1e-12))
    {
        free(mean_net); free(dX); free(e_fr); free(keep_t);
        return -1;
    }

    uint32_t T_use = 0u;
    for (uint32_t k = 0u; k < T; k++)
    {
        if (e_fr[k] <= 3.5 * emed) keep_t[T_use++] = k;
    }
    if (T_use < 4u)
    {
        T_use = T;
        for (uint32_t k = 0u; k < T; k++) keep_t[k] = k;
    }
    free(e_fr);

    /* Step 1: Global full-image temporal-fluctuation autocovariance (full res up to 256x256,
     * packing 2 real frames per complex FFT for exact Re(IFFT) at 2x speed) */
    int      bin2    = (nx > 256u || ny > 256u) ? 1 : 0;
    uint32_t nxb     = bin2 ? (nx / 2u) : nx;
    uint32_t nyb     = bin2 ? (ny / 2u) : ny;
    double   scale_b = bin2 ? 2.0 : 1.0;
    uint32_t px      = wlpg_next_pow2(2u * nxb);
    uint32_t py      = wlpg_next_pow2(2u * nyb);
    size_t   np_a    = (size_t) px * (size_t) py;
    size_t   nt_a    = (size_t) ((px > py) ? px : py);
    uint32_t npairs  = (T_use + 1u) / 2u;

    double *P_acc = (double *) calloc(np_a, sizeof(double));
    double *re_a  = (double *) malloc(np_a * sizeof(double));
    double *im_a  = (double *) malloc(np_a * sizeof(double));
    double *tr_a  = (double *) malloc(nt_a * sizeof(double));
    double *ti_a  = (double *) malloc(nt_a * sizeof(double));
    if (!P_acc || !re_a || !im_a || !tr_a || !ti_a)
    {
        free(P_acc); free(re_a); free(im_a); free(tr_a); free(ti_a);
        free(mean_net); free(dX); free(keep_t);
        return -1;
    }

#ifdef _OPENMP
#    pragma omp parallel
    {
        double *l_re  = (double *) malloc(np_a * sizeof(double));
        double *l_im  = (double *) malloc(np_a * sizeof(double));
        double *l_tr  = (double *) malloc(nt_a * sizeof(double));
        double *l_ti  = (double *) malloc(nt_a * sizeof(double));
        double *l_acc = (double *) calloc(np_a, sizeof(double));
        if (l_re && l_im && l_tr && l_ti && l_acc)
        {
#    pragma omp for schedule(static)
            for (uint32_t pp = 0u; pp < npairs; pp++)
            {
                uint32_t     k0  = 2u * pp;
                uint32_t     k1  = k0 + 1u;
                const float *fr0 = dX + (size_t) keep_t[k0] * nimg;
                const float *fr1 = (k1 < T_use) ? (dX + (size_t) keep_t[k1] * nimg) : NULL;
                memset(l_re, 0, np_a * sizeof(double));
                memset(l_im, 0, np_a * sizeof(double));
                if (bin2)
                {
                    for (uint32_t y = 0u; y < nyb; y++)
                    {
                        const float *r0 = fr0 + (size_t) (2u * y) * nx;
                        const float *r1 = fr0 + (size_t) (2u * y + 1u) * nx;
                        double      *dr = l_re + (size_t) y * px;
                        for (uint32_t x = 0u; x < nxb; x++)
                        {
                            dr[x] = 0.25 * ((double) r0[2u * x] + (double) r0[2u * x + 1u] +
                                            (double) r1[2u * x] + (double) r1[2u * x + 1u]);
                        }
                        if (fr1 != NULL)
                        {
                            const float *q0 = fr1 + (size_t) (2u * y) * nx;
                            const float *q1 = fr1 + (size_t) (2u * y + 1u) * nx;
                            double      *di = l_im + (size_t) y * px;
                            for (uint32_t x = 0u; x < nxb; x++)
                            {
                                di[x] = 0.25 * ((double) q0[2u * x] + (double) q0[2u * x + 1u] +
                                                (double) q1[2u * x] + (double) q1[2u * x + 1u]);
                            }
                        }
                    }
                }
                else
                {
                    for (uint32_t y = 0u; y < nyb; y++)
                    {
                        const float *r0 = fr0 + (size_t) y * nx;
                        double      *dr = l_re + (size_t) y * px;
                        for (uint32_t x = 0u; x < nxb; x++) dr[x] = (double) r0[x];
                        if (fr1 != NULL)
                        {
                            const float *q0 = fr1 + (size_t) y * nx;
                            double      *di = l_im + (size_t) y * px;
                            for (uint32_t x = 0u; x < nxb; x++) di[x] = (double) q0[x];
                        }
                    }
                }
                wlpg_fft2d(l_re, l_im, px, py, 0, l_tr, l_ti);
                for (size_t i = 0; i < np_a; i++)
                {
                    l_acc[i] += l_re[i] * l_re[i] + l_im[i] * l_im[i];
                }
            }
#    pragma omp critical
            {
                for (size_t i = 0; i < np_a; i++) P_acc[i] += l_acc[i];
            }
        }
        free(l_re); free(l_im); free(l_tr); free(l_ti); free(l_acc);
    }
#else
    for (uint32_t pp = 0u; pp < npairs; pp++)
    {
        uint32_t     k0  = 2u * pp;
        uint32_t     k1  = k0 + 1u;
        const float *fr0 = dX + (size_t) keep_t[k0] * nimg;
        const float *fr1 = (k1 < T_use) ? (dX + (size_t) keep_t[k1] * nimg) : NULL;
        memset(re_a, 0, np_a * sizeof(double));
        memset(im_a, 0, np_a * sizeof(double));
        if (bin2)
        {
            for (uint32_t y = 0u; y < nyb; y++)
            {
                const float *r0 = fr0 + (size_t) (2u * y) * nx;
                const float *r1 = fr0 + (size_t) (2u * y + 1u) * nx;
                double      *dr = re_a + (size_t) y * px;
                for (uint32_t x = 0u; x < nxb; x++)
                {
                    dr[x] = 0.25 * ((double) r0[2u * x] + (double) r0[2u * x + 1u] +
                                    (double) r1[2u * x] + (double) r1[2u * x + 1u]);
                }
                if (fr1 != NULL)
                {
                    const float *q0 = fr1 + (size_t) (2u * y) * nx;
                    const float *q1 = fr1 + (size_t) (2u * y + 1u) * nx;
                    double      *di = im_a + (size_t) y * px;
                    for (uint32_t x = 0u; x < nxb; x++)
                    {
                        di[x] = 0.25 * ((double) q0[2u * x] + (double) q0[2u * x + 1u] +
                                        (double) q1[2u * x] + (double) q1[2u * x + 1u]);
                    }
                }
            }
        }
        else
        {
            for (uint32_t y = 0u; y < nyb; y++)
            {
                const float *r0 = fr0 + (size_t) y * nx;
                double      *dr = re_a + (size_t) y * px;
                for (uint32_t x = 0u; x < nxb; x++) dr[x] = (double) r0[x];
                if (fr1 != NULL)
                {
                    const float *q0 = fr1 + (size_t) y * nx;
                    double      *di = im_a + (size_t) y * px;
                    for (uint32_t x = 0u; x < nxb; x++) di[x] = (double) q0[x];
                }
            }
        }
        wlpg_fft2d(re_a, im_a, px, py, 0, tr_a, ti_a);
        for (size_t i = 0; i < np_a; i++)
        {
            P_acc[i] += re_a[i] * re_a[i] + im_a[i] * im_a[i];
        }
    }
#endif
    double inv_tu = 1.0 / (double) T_use;
    for (size_t i = 0; i < np_a; i++)
    {
        re_a[i] = P_acc[i] * inv_tu;
        im_a[i] = 0.0;
    }
    wlpg_fft2d(re_a, im_a, px, py, 1, tr_a, ti_a);
    free(P_acc); free(im_a); free(tr_a); free(ti_a);

    int dx_lo = (int) ceil(0.20 * (double) nxb);
    int dx_hi = (int) floor(0.85 * (double) nxb);
    int dy_lo = (int) ceil(0.20 * (double) nyb);
    int dy_hi = (int) floor(0.85 * (double) nyb);
    if (dx_hi > (int) (px / 2u) - 2) dx_hi = (int) (px / 2u) - 2;
    if (dy_hi > (int) (py / 2u) - 2) dy_hi = (int) (py / 2u) - 2;

    int    c03_x[16], c03_y[16], c12_x[16], c12_y[16];
    double c03_v[16], c12_v[16];
    int    n03 = 0, n12 = 0;
    double a_s2 = 0.0;
    size_t a_cnt = 0u;

    for (int quad = 0; quad < 2; quad++)
    {
        int y_start = (quad == 0) ? dy_lo : -dy_hi;
        int y_end   = (quad == 0) ? dy_hi : -dy_lo;
        for (int dy = y_start; dy <= y_end; dy++)
        {
            uint32_t ky0 = (dy >= 0) ? (uint32_t) dy : (py + (uint32_t) dy);
            uint32_t kym = (dy - 1 >= 0) ? (uint32_t) (dy - 1) : (py + (uint32_t) (dy - 1));
            uint32_t kyp = (dy + 1 >= 0) ? (uint32_t) (dy + 1) : (py + (uint32_t) (dy + 1));
            for (int dx = dx_lo; dx <= dx_hi; dx++)
            {
                uint32_t kx0 = (uint32_t) dx;
                uint32_t kxm = (uint32_t) (dx - 1);
                uint32_t kxp = (uint32_t) (dx + 1);
                double   v   = re_a[(size_t) ky0 * px + kx0];
                a_s2 += v * v;
                a_cnt++;
                if (v >= 0.0) continue;
                if (v < re_a[(size_t) kym * px + kx0] && v < re_a[(size_t) kyp * px + kx0] &&
                    v < re_a[(size_t) ky0 * px + kxm] && v < re_a[(size_t) ky0 * px + kxp] &&
                    v <= re_a[(size_t) kym * px + kxm] && v <= re_a[(size_t) kym * px + kxp] &&
                    v <= re_a[(size_t) kyp * px + kxm] && v <= re_a[(size_t) kyp * px + kxp])
                {
                    int    *cx_arr = (quad == 0) ? c03_x : c12_x;
                    int    *cy_arr = (quad == 0) ? c03_y : c12_y;
                    double *cv_arr = (quad == 0) ? c03_v : c12_v;
                    int    *nc     = (quad == 0) ? &n03 : &n12;
                    int     pos    = *nc;
                    if (pos < 16) (*nc)++;
                    else if (v >= cv_arr[15]) continue;
                    else pos = 15;
                    while (pos > 0 && v < cv_arr[pos - 1])
                    {
                        cx_arr[pos] = cx_arr[pos - 1];
                        cy_arr[pos] = cy_arr[pos - 1];
                        cv_arr[pos] = cv_arr[pos - 1];
                        pos--;
                    }
                    cx_arr[pos] = dx;
                    cy_arr[pos] = dy;
                    cv_arr[pos] = v;
                }
            }
        }
    }

    int    b_i = -1, b_j = -1;
    double best_sc = 1e30;
    for (int pass = 0; pass < 3 && b_i < 0; pass++)
    {
        double r_tol    = (pass == 0) ? 0.04 : ((pass == 1) ? 0.16 : 0.30);
        double axis_tol = (pass == 0) ? 0.06 : 0.35;
        double str_min  = (pass == 0) ? 0.45 : 0.0;
        for (int i = 0; i < n03; i++)
        {
            if (str_min > 0.0 && (-c03_v[i]) < str_min * (-c03_v[0])) continue;
            double r1 = hypot((double) c03_x[i], (double) c03_y[i]);
            for (int j = 0; j < n12; j++)
            {
                if (str_min > 0.0 && (-c12_v[j]) < str_min * (-c12_v[0])) continue;
                double r2   = hypot((double) c12_x[j], (double) c12_y[j]);
                double rmax = (r1 > r2) ? r1 : r2;
                if (fabs(r1 - r2) > r_tol * rmax) continue;
                if (fabs((double) (c03_x[i] - c12_x[j])) >
                    axis_tol * (double) (c03_x[i] + c12_x[j]))
                    continue;
                if (fabs((double) (c03_y[i] + c12_y[j])) >
                    axis_tol * (double) (c03_y[i] - c12_y[j]))
                    continue;
                double sc = c03_v[i] + c12_v[j];
                if (sc < best_sc)
                {
                    best_sc = sc;
                    b_i     = i;
                    b_j     = j;
                }
            }
        }
    }

    double a_rms = (a_cnt > 0u) ? sqrt(a_s2 / (double) a_cnt) : 0.0;
    if (b_i < 0 || b_j < 0 || (-c03_v[b_i]) < 2.2 * a_rms || (-c12_v[b_j]) < 2.2 * a_rms)
    {
        free(re_a); free(mean_net); free(dX); free(keep_t);
        return -1;
    }

    double d_diag[2][2];
    int    pk_x[2] = { c03_x[b_i], c12_x[b_j] };
    int    pk_y[2] = { c03_y[b_i], c12_y[b_j] };
    for (int k = 0; k < 2; k++)
    {
        int      ix   = pk_x[k];
        int      iy   = pk_y[k];
        uint32_t ky0  = (iy >= 0) ? (uint32_t) iy : (py + (uint32_t) iy);
        uint32_t kym  = (iy - 1 >= 0) ? (uint32_t) (iy - 1) : (py + (uint32_t) (iy - 1));
        uint32_t kyp  = (iy + 1 >= 0) ? (uint32_t) (iy + 1) : (py + (uint32_t) (iy + 1));
        uint32_t kx0  = (uint32_t) ix;
        uint32_t kxm  = (uint32_t) (ix - 1);
        uint32_t kxp  = (uint32_t) (ix + 1);
        double   c0   = re_a[(size_t) ky0 * px + kx0];
        double   sx   = 0.0, sy = 0.0;
        double   denx = re_a[(size_t) ky0 * px + kxm] - 2.0 * c0 + re_a[(size_t) ky0 * px + kxp];
        double   deny = re_a[(size_t) kym * px + kx0] - 2.0 * c0 + re_a[(size_t) kyp * px + kx0];
        if (denx > 1e-12)
        {
            sx = 0.5 * (re_a[(size_t) ky0 * px + kxm] - re_a[(size_t) ky0 * px + kxp]) / denx;
            if (sx > 0.5) sx = 0.5;
            else if (sx < -0.5) sx = -0.5;
        }
        if (deny > 1e-12)
        {
            sy = 0.5 * (re_a[(size_t) kym * px + kx0] - re_a[(size_t) kyp * px + kx0]) / deny;
            if (sy > 0.5) sy = 0.5;
            else if (sy < -0.5) sy = -0.5;
        }
        d_diag[k][0] = ((double) ix + sx) * scale_b;
        d_diag[k][1] = ((double) iy + sy) * scale_b;
    }
    free(re_a);

    double p0[6] = {
        0.25 * (d_diag[0][0] + d_diag[1][0]),
        0.25 * (d_diag[0][1] + d_diag[1][1]),
        0.25 * (d_diag[0][0] - d_diag[1][0]),
        0.25 * (d_diag[0][1] - d_diag[1][1]),
        0.0,
        0.0
    };
    double del0_x[4], del0_y[4];
    wlpg_p_to_delta(p0, del0_x, del0_y);

    /* Step 2: Coarse global center from aligned cancellation map */
    double min_dx = del0_x[0], max_dx = del0_x[0], min_dy = del0_y[0], max_dy = del0_y[0];
    for (int q = 1; q < 4; q++)
    {
        if (del0_x[q] < min_dx) min_dx = del0_x[q];
        if (del0_x[q] > max_dx) max_dx = del0_x[q];
        if (del0_y[q] < min_dy) min_dy = del0_y[q];
        if (del0_y[q] > max_dy) max_dy = del0_y[q];
    }
    int xmin = (int) ceil(-min_dx);
    int xmax = (int) floor((double) (nx - 1u) - max_dx);
    int ymin = (int) ceil(-min_dy);
    int ymax = (int) floor((double) (ny - 1u) - max_dy);
    if (xmin < 1) xmin = 1;
    if (ymin < 1) ymin = 1;
    if (xmax > (int) nx - 2) xmax = (int) nx - 2;
    if (ymax > (int) ny - 2) ymax = (int) ny - 2;

    double cx0 = 0.5 * (double) (nx - 1u);
    double cy0 = 0.5 * (double) (ny - 1u);
    if (xmax > xmin + 4 && ymax > ymin + 4)
    {
        int     bw_w = xmax - xmin + 1;
        int     bw_h = ymax - ymin + 1;
        size_t  nb   = (size_t) bw_w * (size_t) bw_h;
        double *cmap = (double *) calloc(nb, sizeof(double));
        if (cmap != NULL)
        {
            int idx_dx[4], idx_dy[4];
            for (int q = 0; q < 4; q++)
            {
                idx_dx[q] = (int) lround(del0_x[q]);
                idx_dy[q] = (int) lround(del0_y[q]);
            }
            for (int y = ymin; y <= ymax; y++)
            {
                for (int x = xmin; x <= xmax; x++)
                {
                    int qx[4], qy[4], ok_all = 1;
                    for (int q = 0; q < 4; q++)
                    {
                        qx[q] = x + idx_dx[q];
                        qy[q] = y + idx_dy[q];
                        if (qx[q] < 0 || qx[q] >= (int) nx || qy[q] < 0 || qy[q] >= (int) ny)
                        {
                            ok_all = 0;
                            break;
                        }
                    }
                    if (!ok_all) continue;
                    size_t off0 = (size_t) qy[0] * nx + (size_t) qx[0];
                    size_t off1 = (size_t) qy[1] * nx + (size_t) qx[1];
                    size_t off2 = (size_t) qy[2] * nx + (size_t) qx[2];
                    size_t off3 = (size_t) qy[3] * nx + (size_t) qx[3];
                    double vind = 0.0, vsum = 0.0;
                    for (uint32_t kk = 0u; kk < T_use; kk++)
                    {
                        const float *fr = dX + (size_t) keep_t[kk] * nimg;
                        double       v0 = (double) fr[off0], v1 = (double) fr[off1];
                        double       v2 = (double) fr[off2], v3 = (double) fr[off3];
                        double       s  = v0 + v1 + v2 + v3;
                        vind += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                        vsum += s * s;
                    }
                    double cval = (vind - vsum) * inv_tu;
                    cmap[(size_t) (y - ymin) * (size_t) bw_w + (size_t) (x - xmin)] =
                        (cval > 0.0) ? cval : 0.0;
                }
            }
            double sep_a0   = hypot(2.0 * p0[0], 2.0 * p0[1]);
            double sep_b0   = hypot(2.0 * p0[2], 2.0 * p0[3]);
            double sep_min0 = (sep_a0 < sep_b0) ? sep_a0 : sep_b0;
            double *ii_buf  = (double *) calloc((size_t) (bw_h + 1) * (size_t) (bw_w + 1), sizeof(double));
            int     pkx     = xmin + bw_w / 2;
            int     pky     = ymin + bw_h / 2;
            if (ii_buf != NULL)
            {
                int iw = bw_w + 1;
                for (int j = 0; j < bw_h; j++)
                {
                    double rsum = 0.0;
                    for (int i = 0; i < bw_w; i++)
                    {
                        rsum += cmap[(size_t) j * (size_t) bw_w + (size_t) i];
                        ii_buf[(size_t) (j + 1) * (size_t) iw + (size_t) (i + 1)] =
                            ii_buf[(size_t) j * (size_t) iw + (size_t) (i + 1)] + rsum;
                    }
                }
                int br = (int) lround(0.48 * sep_min0);
                if (br < 4) br = 4;
                double best_box = -1.0;
                for (int j = 0; j < bw_h; j++)
                {
                    int j0 = (j - br > 0) ? (j - br) : 0;
                    int j1 = (j + br + 1 < bw_h) ? (j + br + 1) : bw_h;
                    for (int i = 0; i < bw_w; i++)
                    {
                        int    i0 = (i - br > 0) ? (i - br) : 0;
                        int    i1 = (i + br + 1 < bw_w) ? (i + br + 1) : bw_w;
                        double bs = ii_buf[(size_t) j1 * (size_t) iw + (size_t) i1] -
                                    ii_buf[(size_t) j0 * (size_t) iw + (size_t) i1] -
                                    ii_buf[(size_t) j1 * (size_t) iw + (size_t) i0] +
                                    ii_buf[(size_t) j0 * (size_t) iw + (size_t) i0];
                        if (bs > best_box)
                        {
                            best_box = bs;
                            pkx      = xmin + i;
                            pky      = ymin + j;
                        }
                    }
                }
                free(ii_buf);
            }
            double  loc_r2 = (0.48 * sep_min0) * (0.48 * sep_min0);
            double *loc_v  = (double *) malloc(nb * sizeof(double));
            size_t  nloc   = 0u;
            if (loc_v != NULL)
            {
                for (int y = ymin; y <= ymax; y++)
                {
                    double dy = (double) (y - pky);
                    for (int x = xmin; x <= xmax; x++)
                    {
                        double dx = (double) (x - pkx);
                        if (dx * dx + dy * dy <= loc_r2)
                        {
                            loc_v[nloc++] =
                                cmap[(size_t) (y - ymin) * (size_t) bw_w + (size_t) (x - xmin)];
                        }
                    }
                }
            }
            double c95 = (nloc > 0u) ? wlpg_percentile(loc_v, nloc, 0.95) : 0.0;
            free(loc_v);
            if (c95 > 0.0)
            {
                double sx_c = 0.0, sy_c = 0.0;
                size_t cnt_c = 0u;
                double thr_c = 0.15 * c95;
                for (int y = ymin; y <= ymax; y++)
                {
                    double dy = (double) (y - pky);
                    for (int x = xmin; x <= xmax; x++)
                    {
                        double dx = (double) (x - pkx);
                        if (dx * dx + dy * dy <= loc_r2 &&
                            cmap[(size_t) (y - ymin) * (size_t) bw_w + (size_t) (x - xmin)] > thr_c)
                        {
                            sx_c += (double) x;
                            sy_c += (double) y;
                            cnt_c++;
                        }
                    }
                }
                if (cnt_c >= 16u)
                {
                    cx0 = sx_c / (double) cnt_c;
                    cy0 = sy_c / (double) cnt_c;
                }
            }
            free(cmap);
        }
    }

    /* Step 3: Exact Voronoi-masked integer-grid 6-pair cross-covariance + 6-DOF BFGS */
    int c0x[4], c0y[4];
    for (int q = 0; q < 4; q++)
    {
        c0x[q] = (int) lround(cx0 + del0_x[q]);
        c0y[q] = (int) lround(cy0 + del0_y[q]);
    }
    double sep_a   = hypot(2.0 * p0[0], 2.0 * p0[1]);
    double sep_b   = hypot(2.0 * p0[2], 2.0 * p0[3]);
    double sep_min = (sep_a < sep_b) ? sep_a : sep_b;
    if (sep_min < 8.0)
    {
        free(mean_net); free(dX); free(keep_t);
        return -1;
    }

    int      hw    = (int) ceil(0.55 * sep_min) + 2;
    int      W     = 2 * hw + 1;
    int      M     = 12;
    uint32_t P_fft = wlpg_next_pow2((uint32_t) (W + M + 2));
    if (M > (int) (P_fft / 4u)) M = (int) (P_fft / 4u);
    size_t npf   = (size_t) P_fft * (size_t) P_fft;
    int    M2    = 2 * M;
    int    tab_w = 2 * M2 + 1;
    size_t ntab  = (size_t) tab_w * (size_t) tab_w;

    uint8_t *vor_id = (uint8_t *) malloc(nimg);
    double  *spq_re = (double *) calloc(6u * npf, sizeof(double));
    double  *spq_im = (double *) calloc(6u * npf, sizeof(double));
    double  *tr_f   = (double *) malloc((size_t) P_fft * sizeof(double));
    double  *ti_f   = (double *) malloc((size_t) P_fft * sizeof(double));

    wlpg_xcov_obj_t xobj;
    memset(&xobj, 0, sizeof(xobj));
    xobj.M     = M2;
    xobj.tab_w = tab_w;
    for (int q = 0; q < 4; q++)
    {
        xobj.c0x[q] = c0x[q];
        xobj.c0y[q] = c0y[q];
    }
    int tab_ok = 1;
    for (int k = 0; k < 6; k++)
    {
        xobj.K_tabs[k] = (double *) malloc(ntab * sizeof(double));
        if (xobj.K_tabs[k] == NULL) tab_ok = 0;
    }
    if (!vor_id || !spq_re || !spq_im || !tr_f || !ti_f || !tab_ok)
    {
        free(vor_id); free(spq_re); free(spq_im); free(tr_f); free(ti_f);
        for (int k = 0; k < 6; k++) free(xobj.K_tabs[k]);
        free(mean_net); free(dX); free(keep_t);
        return -1;
    }

    for (uint32_t y = 0u; y < ny; y++)
    {
        for (uint32_t x = 0u; x < nx; x++)
        {
            double  best_d2 = 1e30;
            uint8_t best_q  = 0u;
            for (int q = 0; q < 4; q++)
            {
                double dx = (double) x - (double) c0x[q];
                double dy = (double) y - (double) c0y[q];
                double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_q = (uint8_t) q; }
            }
            vor_id[(size_t) y * nx + x] = best_q;
        }
    }

    static const int pairs[6][2] = { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 2 }, { 1, 3 }, { 2, 3 } };
    const double     rmask2      = (0.56 * sep_min) * (0.56 * sep_min);

#ifdef _OPENMP
#    pragma omp parallel
    {
        double *l_fqr = (double *) malloc(4u * npf * sizeof(double));
        double *l_fqi = (double *) malloc(4u * npf * sizeof(double));
        double *l_sr  = (double *) calloc(6u * npf, sizeof(double));
        double *l_si  = (double *) calloc(6u * npf, sizeof(double));
        double *l_tr  = (double *) malloc((size_t) P_fft * sizeof(double));
        double *l_ti  = (double *) malloc((size_t) P_fft * sizeof(double));
        if (l_fqr && l_fqi && l_sr && l_si && l_tr && l_ti)
        {
#    pragma omp for schedule(static)
            for (uint32_t kk = 0u; kk < T_use; kk++)
            {
                const float *fr = dX + (size_t) keep_t[kk] * nimg;
                for (int q = 0; q < 4; q++)
                {
                    double *qr = l_fqr + (size_t) q * npf;
                    double *qi = l_fqi + (size_t) q * npf;
                    memset(qr, 0, npf * sizeof(double));
                    memset(qi, 0, npf * sizeof(double));
                    int ox = c0x[q] - hw, oy = c0y[q] - hw;
                    int x0 = (ox > 0) ? ox : 0;
                    int x1 = (ox + W < (int) nx) ? (ox + W) : (int) nx;
                    int y0 = (oy > 0) ? oy : 0;
                    int y1 = (oy + W < (int) ny) ? (oy + W) : (int) ny;
                    for (int y = y0; y < y1; y++)
                    {
                        double         ry  = (double) (y - c0y[q]);
                        const float   *src = fr + (size_t) y * nx;
                        const uint8_t *vid = vor_id + (size_t) y * nx;
                        double        *dst = qr + (size_t) (y - oy) * P_fft;
                        for (int x = x0; x < x1; x++)
                        {
                            double rx = (double) (x - c0x[q]);
                            if (vid[x] == (uint8_t) q && rx * rx + ry * ry <= rmask2)
                            {
                                dst[x - ox] = (double) src[x];
                            }
                        }
                    }
                    wlpg_fft2d(qr, qi, P_fft, P_fft, 0, l_tr, l_ti);
                }
                for (int k = 0; k < 6; k++)
                {
                    const double *pr = l_fqr + (size_t) pairs[k][0] * npf;
                    const double *pi = l_fqi + (size_t) pairs[k][0] * npf;
                    const double *qr = l_fqr + (size_t) pairs[k][1] * npf;
                    const double *qi = l_fqi + (size_t) pairs[k][1] * npf;
                    double       *sr = l_sr + (size_t) k * npf;
                    double       *si = l_si + (size_t) k * npf;
                    for (size_t i = 0; i < npf; i++)
                    {
                        sr[i] += pr[i] * qr[i] + pi[i] * qi[i];
                        si[i] += pr[i] * qi[i] - pi[i] * qr[i];
                    }
                }
            }
#    pragma omp critical
            {
                for (size_t i = 0; i < 6u * npf; i++)
                {
                    spq_re[i] += l_sr[i];
                    spq_im[i] += l_si[i];
                }
            }
        }
        free(l_fqr); free(l_fqi); free(l_sr); free(l_si); free(l_tr); free(l_ti);
    }
#else
    double *fq_re = (double *) malloc(4u * npf * sizeof(double));
    double *fq_im = (double *) malloc(4u * npf * sizeof(double));
    if (fq_re && fq_im)
    {
        for (uint32_t kk = 0u; kk < T_use; kk++)
        {
            const float *fr = dX + (size_t) keep_t[kk] * nimg;
            for (int q = 0; q < 4; q++)
            {
                double *qr = fq_re + (size_t) q * npf;
                double *qi = fq_im + (size_t) q * npf;
                memset(qr, 0, npf * sizeof(double));
                memset(qi, 0, npf * sizeof(double));
                int ox = c0x[q] - hw, oy = c0y[q] - hw;
                int x0 = (ox > 0) ? ox : 0;
                int x1 = (ox + W < (int) nx) ? (ox + W) : (int) nx;
                int y0 = (oy > 0) ? oy : 0;
                int y1 = (oy + W < (int) ny) ? (oy + W) : (int) ny;
                for (int y = y0; y < y1; y++)
                {
                    double         ry  = (double) (y - c0y[q]);
                    const float   *src = fr + (size_t) y * nx;
                    const uint8_t *vid = vor_id + (size_t) y * nx;
                    double        *dst = qr + (size_t) (y - oy) * P_fft;
                    for (int x = x0; x < x1; x++)
                    {
                        double rx = (double) (x - c0x[q]);
                        if (vid[x] == (uint8_t) q && rx * rx + ry * ry <= rmask2)
                        {
                            dst[x - ox] = (double) src[x];
                        }
                    }
                }
                wlpg_fft2d(qr, qi, P_fft, P_fft, 0, tr_f, ti_f);
            }
            for (int k = 0; k < 6; k++)
            {
                const double *pr = fq_re + (size_t) pairs[k][0] * npf;
                const double *pi = fq_im + (size_t) pairs[k][0] * npf;
                const double *qr = fq_re + (size_t) pairs[k][1] * npf;
                const double *qi = fq_im + (size_t) pairs[k][1] * npf;
                double       *sr = spq_re + (size_t) k * npf;
                double       *si = spq_im + (size_t) k * npf;
                for (size_t i = 0; i < npf; i++)
                {
                    sr[i] += pr[i] * qr[i] + pi[i] * qi[i];
                    si[i] += pr[i] * qi[i] - pi[i] * qr[i];
                }
            }
        }
    }
    free(fq_re);
    free(fq_im);
#endif

    free(vor_id);
    free(dX);
    free(keep_t);

    /* 2x Fourier zero-padded IFFT of each cross-spectrum -> half-pixel (4*M+1)^2 tables */
    uint32_t P2   = 2u * P_fft;
    uint32_t half = P_fft / 2u;
    size_t   np2  = (size_t) P2 * (size_t) P2;
    double  *z_re = (double *) malloc(np2 * sizeof(double));
    double  *z_im = (double *) malloc(np2 * sizeof(double));
    double  *tr2  = (double *) malloc((size_t) P2 * sizeof(double));
    double  *ti2  = (double *) malloc((size_t) P2 * sizeof(double));
    if (!z_re || !z_im || !tr2 || !ti2)
    {
        free(z_re); free(z_im); free(tr2); free(ti2);
        free(spq_re); free(spq_im); free(tr_f); free(ti_f);
        for (int k = 0; k < 6; k++) free(xobj.K_tabs[k]);
        free(mean_net);
        return -1;
    }
    const double sc_pad = 4.0 * inv_tu;
    for (int k = 0; k < 6; k++)
    {
        const double *sr = spq_re + (size_t) k * npf;
        const double *si = spq_im + (size_t) k * npf;
        memset(z_re, 0, np2 * sizeof(double));
        memset(z_im, 0, np2 * sizeof(double));
        for (uint32_t ky = 0u; ky < P_fft; ky++)
        {
            uint32_t ty0 = (ky < half) ? ky : ((ky == half) ? half : (P2 - P_fft + ky));
            int      sy2 = (ky == half);
            double   wy  = sy2 ? 0.5 : 1.0;
            for (uint32_t kx = 0u; kx < P_fft; kx++)
            {
                uint32_t tx0 = (kx < half) ? kx : ((kx == half) ? half : (P2 - P_fft + kx));
                int      sx2 = (kx == half);
                double   w   = wy * (sx2 ? 0.5 : 1.0) * sc_pad;
                double   vr  = sr[(size_t) ky * P_fft + kx] * w;
                double   vi  = si[(size_t) ky * P_fft + kx] * w;
                z_re[(size_t) ty0 * P2 + tx0] += vr;
                z_im[(size_t) ty0 * P2 + tx0] += vi;
                if (sx2)
                {
                    uint32_t tx1 = P2 - half;
                    z_re[(size_t) ty0 * P2 + tx1] += vr;
                    z_im[(size_t) ty0 * P2 + tx1] += vi;
                }
                if (sy2)
                {
                    uint32_t ty1 = P2 - half;
                    z_re[(size_t) ty1 * P2 + tx0] += vr;
                    z_im[(size_t) ty1 * P2 + tx0] += vi;
                    if (sx2)
                    {
                        uint32_t tx1 = P2 - half;
                        z_re[(size_t) ty1 * P2 + tx1] += vr;
                        z_im[(size_t) ty1 * P2 + tx1] += vi;
                    }
                }
            }
        }
        wlpg_fft2d(z_re, z_im, P2, P2, 1, tr2, ti2);
        double *tab = xobj.K_tabs[k];
        for (int dv = -M2; dv <= M2; dv++)
        {
            uint32_t ky = (dv >= 0) ? (uint32_t) dv : (P2 + (uint32_t) dv);
            for (int du = -M2; du <= M2; du++)
            {
                uint32_t kx = (du >= 0) ? (uint32_t) du : (P2 + (uint32_t) du);
                tab[(size_t) (dv + M2) * (size_t) tab_w + (size_t) (du + M2)] =
                    z_re[(size_t) ky * P2 + kx];
            }
        }
    }
    free(z_re); free(z_im); free(tr2); free(ti2);
    free(spq_re); free(spq_im); free(tr_f); free(ti_f);

    /* Step 3a: Globally-seeded decoupled opposite-diagonal refinement (K_03 and K_12) */
    double u03 = 0.0, v03 = 0.0, u12 = 0.0, v12 = 0.0;
    wlpg_min2d_bicubic(xobj.K_tabs[2], M2, &u03, &v03);
    wlpg_min2d_bicubic(xobj.K_tabs[3], M2, &u12, &v12);

    double d03_x = (double) (c0x[3] - c0x[0]) + u03;
    double d03_y = (double) (c0y[3] - c0y[0]) + v03;
    double d12_x = (double) (c0x[2] - c0x[1]) + u12;
    double d12_y = (double) (c0y[2] - c0y[1]) + v12;

    double p[6] = {
        0.25 * (d03_x + d12_x),
        0.25 * (d03_y + d12_y),
        0.25 * (d03_x - d12_x),
        0.25 * (d03_y - d12_y),
        0.0,
        0.0
    };

    /* Step 3b: Mode C (p[4], p[5]) from centrosymmetric diagonal-pair sums S03 <-> S12 */
    double del_d_x[4], del_d_y[4];
    wlpg_p_to_delta(p, del_d_x, del_d_y);
    double sep_ad   = hypot(2.0 * p[0], 2.0 * p[1]);
    double sep_bd   = hypot(2.0 * p[2], 2.0 * p[3]);
    double sep_mind = (sep_ad < sep_bd) ? sep_ad : sep_bd;
    double dx_e = 0.0, dy_e = 0.0;
    int    rc_mc = wlpg_align_diag_pair_sums(mean_net, nx, ny, cx0, cy0, del_d_x, del_d_y,
                                             (sep_mind >= 8.0) ? sep_mind : sep_min, &dx_e, &dy_e);
    xobj.dx_e  = dx_e;
    xobj.dy_e  = dy_e;
    xobj.lam_c = 0.0;
    if (rc_mc == 0)
    {
        p[4] = dx_e;
        p[5] = dy_e;
    }
    else
    {
        double g0[6];
        double f0 = wlpg_xcov_eval(&xobj, p, g0);
        for (int k = 4; k < 6; k++)
        {
            double pt[6];
            memcpy(pt, p, sizeof(pt));
            pt[k]     = 0.5;
            double fp = wlpg_xcov_eval(&xobj, pt, NULL);
            pt[k]     = -0.5;
            double fm = wlpg_xcov_eval(&xobj, pt, NULL);
            double ck = (fp + fm - 2.0 * f0) / 0.25;
            if (ck > 1e-12)
            {
                double step = -g0[k] / ck;
                if (step > 1.5) step = 1.5;
                else if (step < -1.5) step = -1.5;
                pt[k] = step;
                if (wlpg_xcov_eval(&xobj, pt, NULL) < f0) p[k] = step;
            }
        }
    }

    wlpg_debias_radial_quadrupole(&xobj, p);

    for (int k = 0; k < 6; k++) free(xobj.K_tabs[k]);

    double max_dev = 0.5 * (double) (M - 2);
    if (max_dev < 1.0) max_dev = 1.0;
    for (int k = 0; k < 6; k++)
    {
        double base = (k < 4) ? p0[k] : ((k == 4) ? dx_e : dy_e);
        if (p[k] > base + max_dev) p[k] = base + max_dev;
        else if (p[k] < base - max_dev) p[k] = base - max_dev;
    }

    double del_x[4], del_y[4];
    wlpg_p_to_delta(p, del_x, del_y);
    sep_a   = hypot(2.0 * p[0], 2.0 * p[1]);
    sep_b   = hypot(2.0 * p[2], 2.0 * p[3]);
    sep_min = (sep_a < sep_b) ? sep_a : sep_b;

    /* Step 4: Global center and outer radius on aligned 4-pupil sum */
    double cx = cx0, cy = cy0, rout = 0.40 * sep_min;
    if (wlpg_fit_aligned_sum_circle(mean_net, nx, ny, cx0, cy0, del_x, del_y, sep_min, &cx, &cy,
                                    &rout) != 0)
    {
        free(mean_net);
        return -1;
    }
    free(mean_net);

    for (int q = 0; q < 4; q++)
    {
        out_cx[q]   = cx + del_x[q];
        out_cy[q]   = cy + del_y[q];
        out_rout[q] = rout;
    }
    return 0;
}

#endif /* MLTOOLS_WINDLAYERS_PUPGEOM_H */
