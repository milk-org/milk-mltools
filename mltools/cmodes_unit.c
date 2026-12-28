// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cmodes_unit.c
 * @brief   Asynchronous decoupled inner CMODES solver (`milk-fpsexec-mlt-cmodes`)
 *
 * Subscribes to double-buffered outer PSOL (`aolN_modevalOL_buff`) and closed-loop
 * residual (`aolN_modevalPFres_buff` when PF active, else `aolN_modevalWFS_buff`),
 * maintains a sliding telemetry ring buffer, solves for the noise-whitened `H1hp`
 * inner rotation `[A_in; A_out]` and spectral-line-gated `AR(P)` narrowband notch,
 * and publishes atomically to `aolN_cmodes_Q` and `aolN_cmodes_params` via
 * `libmilkcommon/milk_shm_seqlock.h`.
 */

// MILK_CMAKE_MANDATE_LAPACKE
// MILK_CMAKE_REQUEST_BLAS

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "milk_runnable.h"
#include "libmilkcommon/milk_shm_seqlock.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "processinfo.h"

#include "cmodes_core.h"
#include "mltools.h"

/* ================================================================
 * 1.  FPS PARAMETERS
 * ============================================================= */

static uint64_t p_loopindex                                = 1;
static char     p_inol[FUNCTION_PARAMETER_STRMAXLEN]       = "aol1_modevalOL_buff";
static char     p_inwfs[FUNCTION_PARAMETER_STRMAXLEN]      = "aol1_modevalWFS_buff";
static char     p_inpfres[FUNCTION_PARAMETER_STRMAXLEN]    = "aol1_modevalPFres_buff";
static char     p_inpfstat[FUNCTION_PARAMETER_STRMAXLEN]   = "aol1_outPFstat";
static char     p_inrecvar[FUNCTION_PARAMETER_STRMAXLEN]   = "aol1_wfsRecVar";
static char     p_inmoptga[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static uint32_t p_nbmode                                   = 128;
static uint32_t p_nbnotch                                  = 16;
static uint32_t p_notch_order                              = 48;
static uint32_t p_win_frames                               = 4096;
static uint32_t p_min_frames                               = 1024;
static uint32_t p_update_stride                            = 2;
static float    p_fs_hz                                    = 1000.0f;
static float    p_latency_fr                               = 2.5f;
static float    p_cl_hp_hz                                 = 25.0f;
static float    p_vib_snr_db                               = 6.0f;
static float    p_oos_gain_min                             = 0.03f;
static float    p_ar_reg                                   = 0.02f;
static float    p_swap_thresh                              = 0.08f;
static float    p_min_swap_sec                             = 4.0f;
static int64_t  p_use_whiten                               = 1;
static int64_t  p_psol_pca                                 = 1;
static int64_t  p_reset_hist                               = 0;

static uint64_t o_n_updates      = 0;
static uint64_t o_q_swaps        = 0;
static uint32_t o_k_cl           = 0;
static uint32_t o_n_notch_active = 0;
static uint32_t o_pf_active      = 0;
static float    o_max_vib_db     = 0.0f;
static float    o_notch_vr_pct   = 0.0f;
static float    o_drift          = 0.0f;
static float    o_orth_err       = 0.0f;
static float    o_solve_ms       = 0.0f;

#define FPS_PARAMS_CMODES(X)                                                                       \
    X(".AOloopindex", &p_loopindex, FPTYPE_UINT64, 1,                                              \
      FPFLAG_DEFAULT_INPUT | FPFLAG_PRIMARY_CLI_INPUT, "AO loop index")                            \
    X(".inol", p_inol, FPTYPE_STREAMNAME, 1,                                                       \
      FPFLAG_DEFAULT_TRIGGER_STREAM | FPFLAG_PRIMARY_CLI_INPUT, "input PSOL double buffer")        \
    X(".inwfs", p_inwfs, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,            \
      "optional WFS residual double buffer")                                                       \
    X(".inpfres", p_inpfres, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,        \
      "optional post-EOF delayed residual double buffer")                                          \
    X(".inpfstat", p_inpfstat, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,      \
      "optional PF active status stream")                                                          \
    X(".inrecvar", p_inrecvar, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,      \
      "optional pyWFSfft Fisher noise variance stream")                                            \
    X(".inmoptga", p_inmoptga, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,      \
      "optional rotated (g_rot, a_rot) stream from modalopt .inQ")                                 \
    X(".nbmode", &p_nbmode, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,             \
      "leading rotated subspace size M_rot (max 256)")                                             \
    X(".nbnotch", &p_nbnotch, FPTYPE_UINT32, 0,                                                    \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "max rotated channels eligible for AR(P) notch (max 32)")                                    \
    X(".notch_order", &p_notch_order, FPTYPE_UINT32, 0,                                            \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN, "AR(P) notch tap depth (1..128)") \
    X(".win_frames", &p_win_frames, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT,     \
      "sliding telemetry window length [frames]")                                                  \
    X(".min_frames", &p_min_frames, FPTYPE_UINT32, 0,                                              \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "minimum frames before first solve")                                                         \
    X(".update_stride", &p_update_stride, FPTYPE_UINT32, 0,                                        \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "buffer flips between full solves (>=1)")                                                    \
    X(".fs_hz", &p_fs_hz, FPTYPE_FLOAT32, 0,                                                       \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN, "loop frame rate [Hz]")           \
    X(".latency_fr", &p_latency_fr, FPTYPE_FLOAT32, 0,                                             \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN, "total loop latency [frames]")    \
    X(".cl_hp_hz", &p_cl_hp_hz, FPTYPE_FLOAT32, 0,                                                 \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "H1hp high-pass cutoff [Hz] for CL-PCA (0 = H1 full-band)")                                  \
    X(".vib_snr_db", &p_vib_snr_db, FPTYPE_FLOAT32, 0,                                             \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "narrowband line-to-continuum threshold [dB] for AR notch")                                  \
    X(".oos_gain_min", &p_oos_gain_min, FPTYPE_FLOAT32, 0,                                         \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "minimum Fold-2 OOS fractional MSE reduction to enable notch")                               \
    X(".ar_reg", &p_ar_reg, FPTYPE_FLOAT32, 0,                                                     \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "relative trace ridge for AR(P) notch solve")                                                \
    X(".swap_thresh", &p_swap_thresh, FPTYPE_FLOAT32, 0,                                           \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "subspace drift threshold to accept Q swap")                                                 \
    X(".min_swap_sec", &p_min_swap_sec, FPTYPE_FLOAT32, 0,                                         \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "minimum cooldown between Q basis swaps [s]")                                                \
    X(".use_whiten", &p_use_whiten, FPTYPE_ONOFF, 0,                                               \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "bounded relative noise whitening s_m in [0.5, 2.0]")                                        \
    X(".psol_pca", &p_psol_pca, FPTYPE_ONOFF, 0,                                                   \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN,                                   \
      "shrunk PSOL-PCA in orthogonal complement of CL-PCA (OFF = identity complement)")            \
    X(".reset_hist", &p_reset_hist, FPTYPE_ONOFF, 0,                                               \
      FPFLAG_DEFAULT_INPUT | FPFLAG_CLI_INPUT | FPFLAG_WRITERUN, "one-shot reset sliding history") \
    X(".out.n_updates", &o_n_updates, FPTYPE_UINT64, 0, FPFLAG_DEFAULT_OUTPUT,                     \
      "solves completed")                                                                          \
    X(".out.q_swaps", &o_q_swaps, FPTYPE_UINT64, 0, FPFLAG_DEFAULT_OUTPUT,                         \
      "atomic Q rotations published")                                                              \
    X(".out.k_cl", &o_k_cl, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_OUTPUT,                               \
      "MP-significant CL-PCA modes isolated")                                                      \
    X(".out.n_notch_active", &o_n_notch_active, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_OUTPUT,           \
      "rotated channels with active AR(P) notch")                                                  \
    X(".out.pf_active", &o_pf_active, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_OUTPUT,                     \
      "1 if fitting residual booster over active PF, 0 if integrator-only")                        \
    X(".out.max_vib_db", &o_max_vib_db, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,                  \
      "strongest narrowband spectral line excess [dB]")                                            \
    X(".out.notch_vr_pct", &o_notch_vr_pct, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,              \
      "mean Fold-2 OOS variance reduction on active notch channels [%]")                           \
    X(".out.drift", &o_drift, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,                            \
      "subspace drift metric vs active Q")                                                         \
    X(".out.orth_err", &o_orth_err, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,                      \
      "||A_in * A_out - I||_F / sqrt(M)")                                                          \
    X(".out.solve_ms", &o_solve_ms, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,                      \
      "last solver wall-clock time [ms]")

MILK_PARAMS_DEFINE(mlt_cmodes, FPS_PARAMS_CMODES);

/* ================================================================
 * 2.  SHM HELPERS
 * ============================================================= */

static int cmodes_try_attach(const char *sname, IMGID *out, IMAGE *imgarr, long nimg)
{
    if (sname == NULL || sname[0] == '\0' || strcmp(sname, "none") == 0)
    {
        return 0;
    }
    const char *shmdir = getenv("MILK_SHM_DIR");
    if (shmdir == NULL || shmdir[0] == '\0')
    {
        shmdir = "/milk/shm";
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.im.shm", shmdir, sname);
    if (access(path, R_OK) != 0)
    {
        return 0;
    }
    if (read_sharedmem_image(sname, imgarr, nimg) == -1)
    {
        return 0;
    }
    *out = imgid_make_from_name(sname);
    resolveIMGID(out, ERRMODE_NULL, imgarr, nimg);
    return (out->ID != -1 && out->im != NULL) ? 1 : 0;
}

static uint32_t cmodes_slice_frames(const IMAGE *im)
{
    if (im == NULL || im->md == NULL || im->md[0].naxis < 2)
    {
        return 0u;
    }
    return im->md[0].size[1];
}

static const float *cmodes_slice_ptr(const IMAGE *im, uint32_t NBmode, uint32_t *ns_out)
{
    uint32_t ns = cmodes_slice_frames(im);
    *ns_out     = ns;
    if (im->md[0].naxis == 3 && im->md[0].size[2] == 2)
    {
        uint64_t slot = im->md[0].cnt1 % 2ULL;
        return &im->array.F[(size_t) slot * ns * NBmode];
    }
    return im->array.F;
}

static double cmodes_wall_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1.0e-9 * (double) ts.tv_nsec;
}

/* ================================================================
 * 3.  COMPUTE ENTRY POINT
 * ============================================================= */

static MILK_HOT errno_t mlt_cmodes_compute(const MILK_RUNNABLE *self)
{
    IMGID imgol = imgid_make_from_fpskey(p_inol, dcfpsname, ".inol");
    resolveIMGID(&imgol, ERRMODE_WARN, dcimg, dcnimg);
    if (imgol.ID == -1 || imgol.im == NULL || imgol.md[0].naxis < 2)
    {
        fprintf(stderr, "[mlt-cmodes] ERROR: cannot attach PSOL buffer '%s'\n", p_inol);
        return RETURN_FAILURE;
    }

    const uint32_t NBmode    = imgol.md[0].size[0];
    const uint32_t slice_len = cmodes_slice_frames(imgol.im);
    if (NBmode < 2u || slice_len < 16u)
    {
        fprintf(stderr, "[mlt-cmodes] ERROR: invalid OL buffer dims (%u x %u)\n", NBmode, slice_len);
        return RETURN_FAILURE;
    }

    uint32_t M = (p_nbmode > 0u) ? p_nbmode : 128u;
    if (M > CMODES_MAX_M) M = CMODES_MAX_M;
    if (M > NBmode) M = NBmode;

    uint32_t win_len = (p_win_frames >= 256u) ? p_win_frames : 4096u;
    if (win_len < slice_len) win_len = slice_len;
    if (win_len > 32768u) win_len = 32768u;

    /* Connect/create atomic ping-pong output streams matching modalfilter.c exact contract */
    char qname[STRINGMAXLEN_STREAMNAME];
    char pname[STRINGMAXLEN_STREAMNAME];
    WRITE_IMAGENAME(qname, "aol%lu_cmodes_Q", p_loopindex);
    WRITE_IMAGENAME(pname, "aol%lu_cmodes_params", p_loopindex);
    IMGID imgQ = stream_connect_create_3Df32(qname, M, 2u * M, 2u);
    IMGID imgP = stream_connect_create_3Df32(pname, CMODES_PSTRIDE, M, 2u);

    /* Optional companion input streams */
    int   has_wfs    = 0;
    int   has_pfres  = 0;
    int   has_pfstat = 0;
    int   has_recvar = 0;
    int   has_moptga = 0;
    IMGID imgwfs     = { .ID = -1 };
    IMGID imgpfres   = { .ID = -1 };
    IMGID imgpfstat  = { .ID = -1 };
    IMGID imgrecvar  = { .ID = -1 };
    IMGID imgmoptga  = { .ID = -1 };

    /* Ring buffers & contiguous linear views [win_len x M] */
    float *ring_ol  = (float *) calloc((size_t) win_len * M, sizeof(float));
    float *ring_cl  = (float *) calloc((size_t) win_len * M, sizeof(float));
    float *lin_ol   = (float *) calloc((size_t) win_len * M, sizeof(float));
    float *lin_cl   = (float *) calloc((size_t) win_len * M, sizeof(float));
    float *Q_cur    = (float *) calloc((size_t) M * M, sizeof(float));
    float *A_in     = (float *) calloc((size_t) M * M, sizeof(float));
    float *A_out    = (float *) calloc((size_t) M * M, sizeof(float));
    float *par_buf  = (float *) calloc((size_t) M * CMODES_PSTRIDE, sizeof(float));
    float *rv_local = (float *) calloc(M, sizeof(float));
    float *ga_local = (float *) calloc(2u * M, sizeof(float));
    if (!ring_ol || !ring_cl || !lin_ol || !lin_cl || !Q_cur || !A_in || !A_out || !par_buf ||
        !rv_local || !ga_local)
    {
        free(ring_ol);
        free(ring_cl);
        free(lin_ol);
        free(lin_cl);
        free(Q_cur);
        free(A_in);
        free(A_out);
        free(par_buf);
        free(rv_local);
        free(ga_local);
        return RETURN_FAILURE;
    }

    /* Seed identity Q and publish initial safe zero-notch params immediately */
    for (uint32_t i = 0; i < M; i++)
    {
        Q_cur[(size_t) i * M + i] = 1.0f;
        A_in[(size_t) i * M + i]  = 1.0f;
        A_out[(size_t) i * M + i] = 1.0f;
    }
    {
        uint32_t wq = milk_shm_pingpong_begin_write(imgQ.im);
        size_t   mm = (size_t) M * M;
        float   *dq = &imgQ.im->array.F[milk_shm_pingpong_slice_offset(2u * mm, wq)];
        memcpy(dq, A_in, sizeof(float) * mm);
        memcpy(dq + mm, A_out, sizeof(float) * mm);
        milk_shm_pingpong_commit_write(imgQ.im, wq);

        uint32_t wp = milk_shm_pingpong_begin_write(imgP.im);
        size_t   ps = (size_t) M * CMODES_PSTRIDE;
        float   *dp = &imgP.im->array.F[milk_shm_pingpong_slice_offset(ps, wp)];
        memcpy(dp, par_buf, sizeof(float) * ps);
        milk_shm_pingpong_commit_write(imgP.im, wp);
    }

    uint32_t ring_head      = 0u;
    uint32_t ring_fill      = 0u;
    uint64_t flips_seen     = 0ULL;
    uint64_t frames_total   = 0ULL;
    uint64_t last_swap_fr   = 0ULL;
    int      has_prev_q     = 0;
    int      prev_pf_active = -1;

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        /* Lazy-attach optional streams */
        if (!has_wfs && cmodes_try_attach(p_inwfs, &imgwfs, dcimg, dcnimg) &&
            imgwfs.md[0].size[0] == NBmode && cmodes_slice_frames(imgwfs.im) == slice_len)
        {
            has_wfs = 1;
        }
        if (!has_pfres && cmodes_try_attach(p_inpfres, &imgpfres, dcimg, dcnimg) &&
            imgpfres.md[0].size[0] == NBmode && cmodes_slice_frames(imgpfres.im) == slice_len)
        {
            has_pfres = 1;
        }
        if (!has_pfstat && cmodes_try_attach(p_inpfstat, &imgpfstat, dcimg, dcnimg) &&
            imgpfstat.md[0].size[0] >= M)
        {
            has_pfstat = 1;
        }
        if (!has_recvar && cmodes_try_attach(p_inrecvar, &imgrecvar, dcimg, dcnimg) &&
            imgrecvar.md[0].size[0] >= M)
        {
            has_recvar = 1;
        }
        if (!has_moptga && cmodes_try_attach(p_inmoptga, &imgmoptga, dcimg, dcnimg) &&
            imgmoptga.md[0].size[0] == M && imgmoptga.md[0].size[1] >= 2u)
        {
            has_moptga = 1;
        }

        if (p_reset_hist != 0)
        {
            ring_head  = 0u;
            ring_fill  = 0u;
            has_prev_q = 0;
            p_reset_hist = 0;
        }

        /* Determine if PF is active across leading modes */
        int pf_act = 0;
        if (has_pfres && imgpfres.md[0].cnt0 > 0)
        {
            if (has_pfstat && imgpfstat.md[0].cnt0 > 0)
            {
                uint32_t n_on = 0u;
                for (uint32_t m = 0; m < M; m++)
                {
                    if (imgpfstat.im->array.F[m] > 0.5f) n_on++;
                }
                pf_act = (n_on >= M / 4u) ? 1 : 0;
            }
            else
            {
                pf_act = 1;
            }
        }
        if (prev_pf_active != -1 && pf_act != prev_pf_active)
        {
            /* Reset ring cleanly on PF OFF <-> ON transition so CL/PFres streams don't mix */
            ring_head = 0u;
            ring_fill = 0u;
        }
        prev_pf_active = pf_act;
        o_pf_active    = (uint32_t) pf_act;

        /* Copy leading M modes of newly completed slice into ring_ol & ring_cl */
        uint32_t     ns_ol  = 0u;
        const float *src_ol = cmodes_slice_ptr(imgol.im, NBmode, &ns_ol);
        const float *src_cl = NULL;
        if (pf_act && has_pfres)
        {
            uint64_t slot = (imgol.md[0].naxis == 3 && imgol.md[0].size[2] == 2)
                                ? (imgol.md[0].cnt1 % 2ULL)
                                : 0ULL;
            src_cl = &imgpfres.im->array.F[(size_t) slot * slice_len * NBmode];
        }
        else if (has_wfs && imgwfs.md[0].cnt0 > 0)
        {
            uint64_t slot = (imgol.md[0].naxis == 3 && imgol.md[0].size[2] == 2)
                                ? (imgol.md[0].cnt1 % 2ULL)
                                : 0ULL;
            src_cl = &imgwfs.im->array.F[(size_t) slot * slice_len * NBmode];
        }
        else
        {
            src_cl = src_ol;
        }

        if (ns_ol > slice_len) ns_ol = slice_len;
        for (uint32_t t = 0; t < ns_ol; t++)
        {
            memcpy(&ring_ol[(size_t) ring_head * M], &src_ol[(size_t) t * NBmode],
                   sizeof(float) * M);
            memcpy(&ring_cl[(size_t) ring_head * M], &src_cl[(size_t) t * NBmode],
                   sizeof(float) * M);
            ring_head = (ring_head + 1u) % win_len;
            if (ring_fill < win_len)
            {
                ring_fill++;
            }
        }
        flips_seen++;
        frames_total += (uint64_t) ns_ol;

        uint32_t min_fr = (p_min_frames >= 256u) ? p_min_frames : 256u;
        if (min_fr > win_len) min_fr = win_len;
        uint32_t stride = (p_update_stride >= 1u) ? p_update_stride : 1u;

        if (ring_fill < min_fr || ((flips_seen % (uint64_t) stride) != 0ULL && o_n_updates > 0ULL))
        {
            continue;
        }

        /* Linearize chronological sliding window [0 .. ring_fill - 1] */
        uint32_t start = (ring_head + win_len - ring_fill) % win_len;
        uint32_t n1    = win_len - start;
        if (n1 >= ring_fill)
        {
            memcpy(lin_ol, &ring_ol[(size_t) start * M], sizeof(float) * (size_t) ring_fill * M);
            memcpy(lin_cl, &ring_cl[(size_t) start * M], sizeof(float) * (size_t) ring_fill * M);
        }
        else
        {
            uint32_t n2 = ring_fill - n1;
            memcpy(lin_ol, &ring_ol[(size_t) start * M], sizeof(float) * (size_t) n1 * M);
            memcpy(&lin_ol[(size_t) n1 * M], ring_ol, sizeof(float) * (size_t) n2 * M);
            memcpy(lin_cl, &ring_cl[(size_t) start * M], sizeof(float) * (size_t) n1 * M);
            memcpy(&lin_cl[(size_t) n1 * M], ring_cl, sizeof(float) * (size_t) n2 * M);
        }

        const float *rv_ptr = NULL;
        if (has_recvar && imgrecvar.md[0].cnt0 > 0)
        {
            memcpy(rv_local, imgrecvar.im->array.F, sizeof(float) * M);
            rv_ptr = rv_local;
        }
        const float *ga_ptr = NULL;
        if (has_moptga && imgmoptga.md[0].cnt0 > 0)
        {
            memcpy(ga_local, imgmoptga.im->array.F, sizeof(float) * 2u * M);
            ga_ptr = ga_local;
        }

        uint64_t min_swap_fr = (p_min_swap_sec > 0.0f && p_fs_hz > 1.0f)
                                   ? (uint64_t) llround((double) p_min_swap_sec * (double) p_fs_hz)
                                   : 0ULL;
        cmodes_cfg_t cfg;
        cfg.M            = M;
        cfg.nbnotch      = p_nbnotch;
        cfg.notch_order  = p_notch_order;
        cfg.fs_hz        = p_fs_hz;
        cfg.latency_fr   = p_latency_fr;
        cfg.cl_hp_hz     = p_cl_hp_hz;
        cfg.vib_snr_db   = p_vib_snr_db;
        cfg.oos_gain_min = p_oos_gain_min;
        cfg.ar_reg       = p_ar_reg;
        cfg.swap_thresh  = p_swap_thresh;
        cfg.use_whiten   = (p_use_whiten != 0);
        cfg.psol_pca     = (p_psol_pca != 0);
        cfg.pf_active    = pf_act;
        cfg.allow_q_swap = (!has_prev_q || (frames_total >= last_swap_fr + min_swap_fr));

        cmodes_diag_t diag;
        double t0 = cmodes_wall_s();
        int rc = cmodes_solve_all(&cfg, lin_ol, lin_cl, ring_fill, rv_ptr, ga_ptr, has_prev_q,
                                  Q_cur, A_in, A_out, par_buf, &diag);
        double dt_ms = (cmodes_wall_s() - t0) * 1.0e3;
        if (rc != 0)
        {
            continue;
        }

        /* Publish Q FIRST (if swapped), then matching params AFTER so modalfilter sees
         * a consistent (Q, params) pair on every ping-pong commit! */
        if (diag.q_swapped)
        {
            uint32_t wq = milk_shm_pingpong_begin_write(imgQ.im);
            size_t   mm = (size_t) M * M;
            float   *dq = &imgQ.im->array.F[milk_shm_pingpong_slice_offset(2u * mm, wq)];
            memcpy(dq, A_in, sizeof(float) * mm);
            memcpy(dq + mm, A_out, sizeof(float) * mm);
            milk_shm_pingpong_commit_write(imgQ.im, wq);

            has_prev_q   = 1;
            last_swap_fr = frames_total;
            o_q_swaps++;
            o_orth_err = diag.orth_err;
        }

        {
            uint32_t wp = milk_shm_pingpong_begin_write(imgP.im);
            size_t   ps = (size_t) M * CMODES_PSTRIDE;
            float   *dp = &imgP.im->array.F[milk_shm_pingpong_slice_offset(ps, wp)];
            memcpy(dp, par_buf, sizeof(float) * ps);
            milk_shm_pingpong_commit_write(imgP.im, wp);
        }

        o_n_updates++;
        o_k_cl           = diag.k_cl;
        o_n_notch_active = diag.n_notch_active;
        o_max_vib_db     = diag.max_vib_db;
        o_notch_vr_pct   = diag.notch_vr_pct;
        o_drift          = diag.drift;
        o_solve_ms       = (float) dt_ms;

        if (dcfpsptr != NULL)
        {
            fpsresync_modvar_to_fps(dcfpsptr, dcfpsbindings, dcfpsnbindings);
        }
        if (processinfo != NULL)
        {
            processinfo_WriteMessage_fmt(
                processinfo,
                "kCL=%u notch=%u(%.1fdB vr=%.1f%%) swaps=%lu dr=%.3f %.1fms",
                o_k_cl, o_n_notch_active, o_max_vib_db, o_notch_vr_pct,
                (unsigned long) o_q_swaps, o_drift, o_solve_ms);
        }
    }
    MILK_PROCINFO_END(self)

    free(ga_local);
    free(rv_local);
    free(par_buf);
    free(A_out);
    free(A_in);
    free(Q_cur);
    free(lin_cl);
    free(lin_ol);
    free(ring_cl);
    free(ring_ol);
    return RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_mlt_cmodes = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "mlt-cmodes",
              .cmdkey      = "cmodes",
              .description = "Asynchronous inner CMODES basis & AR(P) vibration notch solver",
              .description_long =
                  "Subscribes to PSOL and closed-loop residual telemetry double buffers, "
                  "computes a noise-whitened H1hp hybrid PCA rotation Q and spectral-line-gated "
                  "OOS-validated AR(P) narrowband vibration notch, and publishes atomically "
                  "to modalfilter via lock-free ping-pong SHM." },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(mlt_cmodes),
    .compute = mlt_cmodes_compute,
};
EXPORT_FPSEXEC(milk, "mlt-cmodes", runnable_mlt_cmodes);
