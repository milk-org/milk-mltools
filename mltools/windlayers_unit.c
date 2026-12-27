// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    windlayers.c
 * @brief   MILK_RUNNABLE compute unit: wind layers (speed, direction, distance) from a WFS
 *
 * Builds with `milk-cc windlayers.c` into `cacao-fpsexec-windlayers` (no CMake change).
 *
 * Inputs
 *   .wfs   WFS frames. Pyramid WFS (`.wfsmode 0`): the 4 pupil images are cut out and
 *          co-added into a pupil intensity map, which a wavefront changes only to second
 *          order; their differences give slope maps. `.wfsmode 1`: the stream already is a
 *          pupil intensity map. `.wfsmode 2`: the stream is a pupil amplitude map `A`
 *          (e.g. deconvolved `pyWFSfft` `.outamp`), squared internally to `I = A^2`.
 *   .pha   Optional wavefront OPD map (DM surface, pseudo-open-loop reconstruction...). When
 *          given, its laplacian is the "phase space" channel and layer distances are in
 *          metres. Without it the divergence of the pyramid slopes is used: layers are
 *          found in both spaces, but distances rest on the pyramid model and on the WFS
 *          seeing the full, unsaturated atmosphere (`.res.zvalid` = 0).
 * A 2-D `.wfs` stream is processed live, one frame per trigger. A 3-D image (telemetry cube)
 * is processed once, with `.pha` a cube of as many frames.
 *
 * Outputs (prefix `.outname`)
 *   <p>_vmapk, <p>_vmapi, <p>_vmapx  velocity maps (phase space, intensity, cross), row = vy,
 *                                    column = vx, keywords VMAX and DV [m/s]
 *   <p>_layers                       table [WLU_NCOL x WL_MAXLAYERS], one row per layer:
 *                                    vx vy speed dir snr pk_k pk_i pk_x frac_k frac_i z zerr
 *                                    coh z_axis z_diag valid
 *   <p>_imap, <p>_kmap               the two maps fed to the estimator (`.dbgmaps`)
 *   .res.*                           FPS outputs; `.report`: text table
 *
 * Velocities are the motion of the turbulence pattern across the pupil in WFS pixel
 * coordinates (x = column, y = row), direction = atan2(vy, vx). The method is in
 * `windlayers_core.h`.
 */

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"

#include "windlayers_core.h"
#include "windlayers_pupgeom.h"

#define WLU_NCOL    16
#define WLU_NLAYOUT 3

/* ================================================================
 * 1.  PARAMETERS
 * ============================================================= */

static char    p_wfs[FUNCTION_PARAMETER_STRMAXLEN]        = "";
static char    p_pha[FUNCTION_PARAMETER_STRMAXLEN]        = "";
static char    p_in_pupgeom[FUNCTION_PARAMETER_STRMAXLEN] = "";
static char    p_outname[FUNCTION_PARAMETER_STRMAXLEN]    = "wl";
static int32_t p_wfsmode                                  = 0;
static double  p_frate                                    = 0.0;
static int32_t p_tbin                                     = 1;
static double  p_diam                                     = 8.0;
static double  p_diampix                                  = 0.0;
static char    p_pupx[FUNCTION_PARAMETER_STRMAXLEN]       = "";
static char    p_pupy[FUNCTION_PARAMETER_STRMAXLEN]       = "";
static int64_t p_autocal_pup                              = 1;
static double  p_bg                                       = -1.0;
static double  p_maskthr                                  = 0.5;
static double  p_twarm                                 = 1.0;
static double  p_tmean                                 = 5.0;
static double  p_lagmax                                = 0.6;
static double  p_fmin                                  = 0.0;
static double  p_fmax                                  = 0.0;
static double  p_vmax                                  = 40.0;
static double  p_dv                                    = 0.5;
static double  p_nsigma                                = 8.0;
static double  p_minsep                                = 1.5;
static int32_t p_maxlayers                             = 6;
static double  p_tupdate                               = 10.0;
static double  p_tavg                                  = 0.0;
static double  p_modrad                                = 3.0;
static double  p_blur                                  = 0.6;
static double  p_corefrac                              = -1.0;
static double  p_halo                                  = 15.0;
static double  p_igain                                 = 1.0;
static int64_t p_pyrcoh                                = 1;
static int64_t p_fresnel                               = 1;
static double  p_lambda                                = 0.75;
static double  p_og                                    = 1.0;
static double  p_phaunit                               = 1e-6;
static int32_t p_phasign                               = 0;
static double  p_phapitch                              = 0.0;
static double  p_phacx                                 = 0.0;
static double  p_phacy                                 = 0.0;
static int32_t p_phaorient                             = 0;
static double  p_phalag                                = 0.0;
static int64_t p_autolag                               = 1;
static double  p_phaifc                                = -1.0;
static double  p_dm_plate_k2                           = 0.0;
static double  p_dm_plate_k4                           = 0.0;
static int64_t p_dbgmaps                               = 0;
static char    p_report[FUNCTION_PARAMETER_STRMAXLEN]    = "";
static char    p_history[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static char    p_vmap_hist[FUNCTION_PARAMETER_STRMAXLEN] = "";
static int64_t p_reset                                 = 0;
static int32_t p_nthread                               = 1;

static int64_t o_nframes  = 0;
static int64_t o_nblocks  = 0;
static int64_t o_nupdates = 0;
static double  o_tint     = 0.0;
static int64_t o_nlayers  = 0;
static int64_t o_ksign    = 0;
static int64_t o_zvalid   = 0;
static int64_t o_ngaps    = 0;
static int64_t o_npix     = 0;
static double  o_dx       = 0.0;
static double  o_diampix  = 0.0;
static double  o_bg       = 0.0;
static double  o_corefrac = 1.0;
static double  o_fluxin   = 1.0;
static double  o_klag     = 0.0;
static double  o_speed[WLU_NLAYOUT];
static double  o_dir[WLU_NLAYOUT];
static double  o_z[WLU_NLAYOUT];

#define WINDLAYERS_PARAMS(X)                                                                      \
    X(".wfs", p_wfs, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT | FPFLAG_TRIGGER_STREAM,          \
      "WFS stream: 2D live, or 3D telemetry cube")                                                \
    X(".pha", p_pha, FPTYPE_STRING, 1, FPFLAG_DEFAULT_INPUT,                                      \
      "Optional wavefront OPD map stream or cube (empty: pyramid slopes)")                        \
    X(".outname", p_outname, FPTYPE_STRING, 1, FPFLAG_DEFAULT_INPUT, "Output stream prefix")      \
    X(".wfsmode", &p_wfsmode, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                              \
      "0: pyramid WFS (4 pupils); 1: pupil intensity map; 2: pupil amplitude map (A -> A^2)")     \
    X(".frate", &p_frate, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                \
      "WFS frame rate [Hz], physical time (required)")                                            \
    X(".tbin", &p_tbin, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT, "Frames averaged before analysis") \
    X(".diam", &p_diam, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT, "Pupil diameter [m]")            \
    X(".diampix", &p_diampix, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                            \
      "Pupil diameter [pixels of the intensity map] (0: from the mask)")                          \
    X(".pupx", p_pupx, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                                    \
      "Pyramid: x centres of the 4 pupil images \"a,b,c,d\" [pix] (empty: auto/quadrants)")       \
    X(".pupy", p_pupy, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                                    \
      "Pyramid: y centres of the 4 pupil images, same order")                                     \
    X(".in_pupgeom", p_in_pupgeom, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                        \
      "Pyramid: optional [4x4] SHM pupil geometry stream (xc,yc,rout,corr)")                      \
    X(".autocal_pup", &p_autocal_pup, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                      \
      "Pyramid: auto-detect 4 pupil centres via temporal-variance minimization")                  \
    X(".bg", &p_bg, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                      \
      "Camera dark/bias pedestal [ADU] (<0: auto corner avg in PyWFS mode, 0: none)")             \
    X(".maskthr", &p_maskthr, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                            \
      "Pupil mask threshold [fraction of the bright level]")                                      \
    X(".twarm", &p_twarm, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Live: time averaged to build the mean maps and the mask [s]")                              \
    X(".tmean", &p_tmean, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,              \
      "Live: time constant of the running mean maps [s]")                                         \
    X(".lagmax", &p_lagmax, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT, "Largest time lag [s]")      \
    X(".fmin", &p_fmin, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                  \
      "Lowest spatial frequency [cycles/m] (0: 1.2 / diameter)")                                  \
    X(".fmax", &p_fmax, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                  \
      "Highest spatial frequency [cycles/m] (0: 0.85 Nyquist)")                                   \
    X(".vmax", &p_vmax, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT, "Largest speed searched [m/s]")  \
    X(".dv", &p_dv, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT, "Velocity map step [m/s]")           \
    X(".nsigma", &p_nsigma, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Detection threshold [robust sigma of a velocity map]")                                     \
    X(".minsep", &p_minsep, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Peaks closer than this are one layer [m/s]")                                               \
    X(".maxlayers", &p_maxlayers, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT, "Most layers kept")      \
    X(".tupdate", &p_tupdate, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,          \
      "Live: time between two analyses [s]")                                                      \
    X(".tavg", &p_tavg, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                  \
      "Forgetting time of the spectra [s] (0: cumulative)")                                       \
    X(".modrad", &p_modrad, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Pyramid modulation radius [lambda/D]")                                                     \
    X(".blur", &p_blur, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                  \
      "Pyramid: width of the PSF core on the tip [lambda/D]")                                     \
    X(".corefrac", &p_corefrac, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                          \
      "Pyramid: PSF core fraction (<0: auto from inter-pupil flux, 0..1: fixed)")                 \
    X(".halo", &p_halo, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                  \
      "Pyramid: width of the PSF halo on the tip [lambda/D]")                                     \
    X(".igain", &p_igain, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Intensity response of the WFS relative to the model (calibration)")                        \
    X(".pyrcoh", &p_pyrcoh, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Pyramid: coherent 2D Fourier-optics T_I(f) model from pupil mask (OFF: analytic)")         \
    X(".fresnel", &p_fresnel, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Refine layer distances with pole-free Fresnel/Rytov model at .lambda")                     \
    X(".lambda", &p_lambda, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      "WFS wavelength [um] (Fresnel refinement, and slopes to OPD without .pha)")                 \
    X(".og", &p_og, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                      \
      "Extra optical gain of the slopes (without .pha)")                                          \
    X(".phaunit", &p_phaunit, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                            \
      "Metres of OPD per unit of .pha (1e-6: microns)")                                           \
    X(".phasign", &p_phasign, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Sign of .pha against the atmosphere: 1, -1 (DM), 0: find it")                              \
    X(".phapitch", &p_phapitch, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                          \
      "Pitch of .pha [m/pixel] (0: same field as the intensity map)")                             \
    X(".phacx", &p_phacx, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Pupil centre offset in .pha, x [pixels of .pha]")                                          \
    X(".phacy", &p_phacy, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Pupil centre offset in .pha, y [pixels of .pha]")                                          \
    X(".phaorient", &p_phaorient, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                          \
      "Orientation of .pha: +1 flip x, +2 flip y, +4 transpose")                                  \
    X(".phalag", &p_phalag, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Delay of .pha behind the WFS intensity [WFS frames]")                                      \
    X(".autolag", &p_autolag, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Auto-align sub-frame .pha/.wfs lag when .phalag is 0")                                     \
    X(".phaifc", &p_phaifc, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                              \
      ".pha is: <0 the wavefront, 0 a bilinear surface, 0..1 DM commands (coupling)")             \
    X(".dm_plate_k2", &p_dm_plate_k2, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Force-driven plate DM membrane stiffness (c/(p*w0))^2 (0: disp DM)")                       \
    X(".dm_plate_k4", &p_dm_plate_k4, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Force-driven plate DM flexural stiffness (beta/(p^2*w0))^2 (0: disp DM)")                  \
    X(".dbgmaps", &p_dbgmaps, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Post the two analysed maps as streams")                                                    \
    X(".report", p_report, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT, "Text report file (optional)") \
    X(".history", p_history, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Live: per-update layer history CSV file (optional)")                                       \
    X(".vmap_hist", p_vmap_hist, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                          \
      "Live: per-update quantized velocity-map filmstrip binary file (optional)")                 \
    X(".reset", &p_reset, FPTYPE_ONOFF, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                \
      "Live: set ON to forget what was accumulated")                                              \
    X(".nthread", &p_nthread, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                              \
      "Live: threads of the low-priority analysis worker (cube: all cores)")                      \
    X(".res.nframes", &o_nframes, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Frames analysed")      \
    X(".res.nblocks", &o_nblocks, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Blocks accumulated")   \
    X(".res.nupdates", &o_nupdates, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Analyses published") \
    X(".res.tint", &o_tint, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Integration time [s]")     \
    X(".res.nlayers", &o_nlayers, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layers found")         \
    X(".res.ksign", &o_ksign, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Sign applied to .pha")     \
    X(".res.zvalid", &o_zvalid, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT,                           \
      "1: distances from an OPD stream, 0: from the slopes model")                                \
    X(".res.ngaps", &o_ngaps, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Live: frame gaps seen")    \
    X(".res.npix", &o_npix, FPTYPE_INT64, 0, FPFLAG_DEFAULT_OUTPUT, "Pixels in the pupil mask")   \
    X(".res.dx", &o_dx, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Pixel pitch [m]")              \
    X(".res.diampix", &o_diampix, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                       \
      "Effective pupil diameter [pix]")                                                           \
    X(".res.bg", &o_bg, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                                 \
      "Camera dark/bias pedestal subtracted [ADU]")                                               \
    X(".res.corefrac", &o_corefrac, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                     \
      "Pyramid PSF core fraction used (auto or manual)")                                          \
    X(".res.fluxin", &o_fluxin, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                         \
      "Fraction of WFS camera flux inside the 4 geometric pupils")                                \
    X(".res.klag", &o_klag, FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT,                             \
      "Applied .pha lag behind .wfs [WFS frames]")                                                \
    X(".res.l0speed", &o_speed[0], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 0 [m/s]")     \
    X(".res.l0dir", &o_dir[0], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 0 [deg]")         \
    X(".res.l0z", &o_z[0], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 0 distance [m]")      \
    X(".res.l1speed", &o_speed[1], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 1 [m/s]")     \
    X(".res.l1dir", &o_dir[1], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 1 [deg]")         \
    X(".res.l1z", &o_z[1], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 1 distance [m]")      \
    X(".res.l2speed", &o_speed[2], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 2 [m/s]")     \
    X(".res.l2dir", &o_dir[2], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 2 [deg]")         \
    X(".res.l2z", &o_z[2], FPTYPE_FLOAT64, 0, FPFLAG_DEFAULT_OUTPUT, "Layer 2 distance [m]")

MILK_PARAMS_DEFINE(mlt_windlayers, WINDLAYERS_PARAMS);

/* ================================================================
 * 2.  RUN-TIME STATE
 * ============================================================= */

/** @brief Everything the unit holds between frames. */
typedef struct
{
    int        fw, fh;       /**< WFS frame size */
    int        n;            /**< Map size (n x n) */
    int        sx0[4];       /**< x origin of the 4 pupil cut-outs (integer fast path) */
    int        sy0[4];       /**< y origin */
    double     fx0[4];       /**< Fractional x origin (when subpix == 1) */
    double     fy0[4];       /**< Fractional y origin */
    int        subpix;       /**< 1: bicubic sub-pixel cut-out extraction */
    int        shx[4];       /**< 1: cut-out is on the high-x side */
    int        shy[4];       /**< 1: cut-out is on the high-y side */
    double     pup_cx[4];    /**< Active 4 pupil x centres [pix] */
    double     pup_cy[4];    /**< Active 4 pupil y centres [pix] */
    double     pup_rout[4];  /**< Active 4 pupil outer radii [pix] (0 if unknown) */
    int        have_pupgeom; /**< 1: geometry set from pupx/pupy, in_pupgeom, or autocal */
    double     auto_diampix; /**< Pupil diameter [pix] inferred from pup_rout (0 if unknown) */
    double     bg_est;       /**< Active camera dark/bias pedestal subtracted [ADU] */
    int        kmode;        /**< 0: slopes, 1: OPD map */
    int        pnx, pny;     /**< OPD map size */
    int       *rptr;         /**< CSR row starts of the OPD resampling [n * n + 1] */
    int       *ridx;
    float     *rwgt;
    float     *rsum;         /**< Weight sum per output pixel */
    float     *fwfs;         /**< WFS frame as float */
    float     *fpha;         /**< OPD frame as float */
    double    *pmean;        /**< Mean OPD frame on its own grid (before the mask is known) */
    long       npmean;
    int        nacc;         /**< Frames in the current time bin */
    double     acc_tot;      /**< Bin sum of total WFS camera flux */
    double     mean_tot;     /**< Mean total WFS camera flux */
    double    *acc_i;        /**< Bin sums: intensity; a, b: slopes x, y or OPD */
    double    *acc_a;
    double    *acc_b;
    long       nmean;
    double    *mean_i;
    double    *mean_a;
    double    *mean_b;
    float     *mask_i;
    float     *mask_k;
    float     *imap;
    float     *kmap;
    float     *work;
    double     dx;
    double     dtbin;
    wl_core_t *core;
    long       blocks_at_analysis;
    long       nblkdrop;     /**< Live: blocks dropped because the worker was still busy */
    /* live mode: block transforms and analyses run in a worker thread, so that the frame
     * loop never waits on them */
    pthread_t       th;
    pthread_mutex_t mx;
    pthread_cond_t  cv;
    int             th_on;   /**< Worker thread exists */
    int             th_job;  /**< 1: a block copy waits for the worker */
    int             th_busy; /**< Worker is processing */
    int             th_ana;  /**< Analyse after this block */
    int             th_quit;
    uint64_t        th_wfs_cnt0;    /**< WFS frame counter at block submission */
    int64_t         th_nframes_cum; /**< Cumulative WFS frames analysed at submission */
    int64_t         update_seq;     /**< Monotonic analysis update counter */
    int             hist_hdr_done;      /**< 1: CSV header written to p_history */
    int             vmap_hist_hdr_done; /**< 1: binary header written to p_vmap_hist */
    IMGID      img_pupgeom;
    uint64_t   pupgeom_cnt0;
    IMGID      o_vk, o_vi, o_vx, o_lay, o_im, o_km, o_pupgeom;
} wlu_t;

/* ================================================================
 * 3.  HELPERS
 * ============================================================= */

/** @brief Copy slice @k of an image (any numeric type) into a float buffer. */
static int wlu_to_float(const IMAGE *im, long k, float *restrict dst)
{
    const size_t np  = (size_t) im->md->size[0] * im->md->size[1];
    const size_t off = (size_t) k * np;

    switch (im->md->datatype)
    {
    case _DATATYPE_FLOAT:
        memcpy(dst, im->array.F + off, sizeof(float) * np);
        break;
    case _DATATYPE_DOUBLE:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.D[off + i];
        }
        break;
    case _DATATYPE_UINT16:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.UI16[off + i];
        }
        break;
    case _DATATYPE_INT16:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.SI16[off + i];
        }
        break;
    case _DATATYPE_UINT8:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.UI8[off + i];
        }
        break;
    case _DATATYPE_INT8:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.SI8[off + i];
        }
        break;
    case _DATATYPE_UINT32:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.UI32[off + i];
        }
        break;
    case _DATATYPE_INT32:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.SI32[off + i];
        }
        break;
    case _DATATYPE_UINT64:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.UI64[off + i];
        }
        break;
    case _DATATYPE_INT64:
        for (size_t i = 0; i < np; i++)
        {
            dst[i] = (float) im->array.SI64[off + i];
        }
        break;
    default:
        return -1;
    }
    return 0;
}

static int wlu_cmp_float(const void *a, const void *b)
{
    float fa = *(const float *) a;
    float fb = *(const float *) b;
    return (fa > fb) - (fa < fb);
}

/** @brief 1-D Catmull-Rom cubic interpolation weights for fractional offset t in [0, 1]. */
static inline void wlu_catmull_w(double t, double w[4])
{
    double t2 = t * t;
    double t3 = t2 * t;
    w[0]      = -0.5 * t + t2 - 0.5 * t3;
    w[1]      = 1.0 - 2.5 * t2 + 1.5 * t3;
    w[2]      = 0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3]      = -0.5 * t2 + 0.5 * t3;
}

/** @brief Bicubic (Catmull-Rom) sample of a row-major (ny, nx) float image, clamped at edges. */
static inline double wlu_bicubic_f(const float *img, int nx, int ny, double x, double y)
{
    if (!(x >= 0.0) || !(y >= 0.0) || x > (double) (nx - 1) || y > (double) (ny - 1))
    {
        return 0.0;
    }
    int    ix = (int) floor(x);
    int    iy = (int) floor(y);
    double wx[4], wy[4];
    wlu_catmull_w(x - ix, wx);
    wlu_catmull_w(y - iy, wy);
    double acc = 0.0;
    for (int dy = -1; dy <= 2; dy++)
    {
        int py = iy + dy;
        py     = (py < 0) ? 0 : ((py >= ny) ? ny - 1 : py);
        const float *row = img + (size_t) py * nx;
        double       rx  = 0.0;
        for (int dx = -1; dx <= 2; dx++)
        {
            int px = ix + dx;
            px     = (px < 0) ? 0 : ((px >= nx) ? nx - 1 : px);
            rx += wx[dx + 1] * (double) row[px];
        }
        acc += wy[dy + 1] * rx;
    }
    return acc;
}

/** @brief Post a stream the unit wrote. */
static void wlu_post(PROCESSINFO *pinfo, IMGID *out, IMAGE *in)
{
    if (out->ID == -1)
    {
        return;
    }
    if (pinfo != NULL)
    {
        processinfo_update_output_stream(pinfo, out->im, in);
    }
    else
    {
        ImageStreamIO_UpdateIm(out->im);
    }
}

/** @brief Estimate camera dark/bias pedestal from the 4 outer corners of a WFS frame. */
static double wlu_corner_bg(const float *f, int fw, int fh)
{
    int cb = ((fw < fh) ? fw : fh) / 12;
    if (cb < 2) cb = 2;
    if (cb > 8) cb = 8;
    double sum = 0.0;
    size_t cnt = 0u;
    for (int y = 0; y < cb; y++)
    {
        const float *rt = f + (size_t) y * (size_t) fw;
        const float *rb = f + (size_t) (fh - 1 - y) * (size_t) fw;
        for (int x = 0; x < cb; x++)
        {
            sum += (double) rt[x] + (double) rt[fw - 1 - x];
            sum += (double) rb[x] + (double) rb[fw - 1 - x];
            cnt += 4u;
        }
    }
    return (cnt > 0u) ? (sum / (double) cnt) : 0.0;
}

/** @brief Torn-safe read of a [>=3 x 4] SHM pupil geometry image: row q = [xc, yc, rout, (corr)]. */
static int wlu_read_pupgeom_shm(const IMAGE *im,
                                int          fw,
                                int          fh,
                                double       cx[4],
                                double       cy[4],
                                double       rout[4])
{
    if (im == NULL || im->md == NULL || im->md->naxis < 2 || im->md->size[0] < 3u ||
        im->md->size[1] < 4u)
    {
        return -1;
    }
    const uint32_t ncol = im->md->size[0];
    double         tx[4], ty[4], tr[4];
    int            ok = 0;
    for (int attempt = 0; attempt < 4; attempt++)
    {
        uint64_t c0 = im->md->cnt0;
        uint8_t  w0 = im->md->write;
        for (int q = 0; q < 4; q++)
        {
            size_t off = (size_t) q * (size_t) ncol;
            if (im->md->datatype == _DATATYPE_FLOAT)
            {
                tx[q] = (double) im->array.F[off + 0u];
                ty[q] = (double) im->array.F[off + 1u];
                tr[q] = (double) im->array.F[off + 2u];
            }
            else if (im->md->datatype == _DATATYPE_DOUBLE)
            {
                tx[q] = im->array.D[off + 0u];
                ty[q] = im->array.D[off + 1u];
                tr[q] = im->array.D[off + 2u];
            }
            else
            {
                return -1;
            }
        }
        uint8_t  w1 = im->md->write;
        uint64_t c1 = im->md->cnt0;
        if (w0 == 0u && w1 == 0u && c0 == c1)
        {
            ok = 1;
            break;
        }
    }
    if (!ok)
    {
        return -1;
    }
    for (int q = 0; q < 4; q++)
    {
        if (!isfinite(tx[q]) || !isfinite(ty[q]) || !isfinite(tr[q]) || tx[q] < 2.0 ||
            ty[q] < 2.0 || tx[q] > (double) (fw - 3) || ty[q] > (double) (fh - 3) || tr[q] < 2.0)
        {
            return -1;
        }
        cx[q]   = tx[q];
        cy[q]   = ty[q];
        rout[q] = tr[q];
    }
    return 0;
}

/** @brief Configure Pyramid WFS 4-pupil cut-outs from explicit (cx, cy, optional rout). */
static int wlu_setup_geometry_coords(wlu_t       *u,
                                     const double cx[4],
                                     const double cy[4],
                                     const double rout[4])
{
    int    n  = (u->fw < u->fh ? u->fw : u->fh) / 2;
    double mx = 0.25 * (cx[0] + cx[1] + cx[2] + cx[3]);
    double my = 0.25 * (cy[0] + cy[1] + cy[2] + cy[3]);
    for (int q = 0; q < 4; q++)
    {
        double room = fmin(fmin(cx[q] + 0.5, u->fw - 0.5 - cx[q]),
                           fmin(cy[q] + 0.5, u->fh - 0.5 - cy[q]));
        double sep_min = 1e30;
        for (int r = 0; r < 4; r++)
        {
            if (r == q) continue;
            double d = fmax(fabs(cx[q] - cx[r]), fabs(cy[q] - cy[r]));
            if (d < sep_min) sep_min = d;
        }
        room = fmin(room, 0.5 * sep_min);
        int m = (int) floor(2.0 * room);
        if (m < n)
        {
            n = m;
        }
        u->shx[q] = (cx[q] > mx);
        u->shy[q] = (cy[q] > my);
    }
    while (n >= 8)
    {
        int subpix = 0;
        int fits   = 1;
        for (int q = 0; q < 4; q++)
        {
            u->fx0[q] = cx[q] - 0.5 * (n - 1);
            u->fy0[q] = cy[q] - 0.5 * (n - 1);
            u->sx0[q] = (int) lround(u->fx0[q]);
            u->sy0[q] = (int) lround(u->fy0[q]);
            if (fabs(u->fx0[q] - u->sx0[q]) > 1e-3 || fabs(u->fy0[q] - u->sy0[q]) > 1e-3)
            {
                subpix = 1;
            }
        }
        for (int q = 0; q < 4; q++)
        {
            int xlo = subpix ? (int) floor(u->fx0[q]) : u->sx0[q];
            int ylo = subpix ? (int) floor(u->fy0[q]) : u->sy0[q];
            int xhi = subpix ? ((int) ceil(u->fx0[q]) + n) : (u->sx0[q] + n);
            int yhi = subpix ? ((int) ceil(u->fy0[q]) + n) : (u->sy0[q] + n);
            if (xlo < 0 || ylo < 0 || xhi > u->fw || yhi > u->fh)
            {
                fits = 0;
                break;
            }
        }
        if (fits)
        {
            u->subpix = subpix;
            break;
        }
        n--;
    }
    if (n < 8)
    {
        printf("[windlayers] ERROR: pupil cut-out (%d px) too small or leaves frame\n", n);
        return -1;
    }
    u->n            = n;
    u->have_pupgeom = 1;
    double rsum     = 0.0;
    int    rcnt     = 0;
    for (int q = 0; q < 4; q++)
    {
        u->pup_cx[q]   = cx[q];
        u->pup_cy[q]   = cy[q];
        u->pup_rout[q] = (rout != NULL && rout[q] > 0.0) ? rout[q] : 0.0;
        if (u->pup_rout[q] > 2.0)
        {
            rsum += u->pup_rout[q];
            rcnt++;
        }
    }
    u->auto_diampix = (rcnt == 4) ? (2.0 * (rsum / 4.0)) : 0.0;
    return 0;
}

/** @brief Set up the pupil cut-outs of the WFS frame. Return 0, or -1 on bad geometry. */
static int wlu_setup_geometry(wlu_t *u)
{
    if (p_wfsmode != 0)
    {
        if (u->fw != u->fh)
        {
            printf("[windlayers] ERROR: intensity/amplitude map must be square (%d x %d)\n", u->fw,
                   u->fh);
            return -1;
        }
        u->n = u->fw;
        return 0;
    }
    double cx[4], cy[4], rout[4] = { 0.0, 0.0, 0.0, 0.0 };
    if (p_pupx[0] != '\0' && p_pupy[0] != '\0')
    {
        if (sscanf(p_pupx, "%lf,%lf,%lf,%lf", &cx[0], &cx[1], &cx[2], &cx[3]) != 4 ||
            sscanf(p_pupy, "%lf,%lf,%lf,%lf", &cy[0], &cy[1], &cy[2], &cy[3]) != 4)
        {
            printf("[windlayers] ERROR: .pupx / .pupy need 4 comma-separated values\n");
            return -1;
        }
        return wlu_setup_geometry_coords(u, cx, cy, NULL);
    }
    if (u->img_pupgeom.ID != -1 &&
        wlu_read_pupgeom_shm(u->img_pupgeom.im, u->fw, u->fh, cx, cy, rout) == 0)
    {
        u->pupgeom_cnt0 = u->img_pupgeom.md->cnt0;
        return wlu_setup_geometry_coords(u, cx, cy, rout);
    }
    /* Geometric quadrant fallback (may be replaced later by autocal or live in_pupgeom) */
    int n = ((u->fw < u->fh) ? u->fw : u->fh) / 2;
    if (n < 8 || ((u->fw & 1) || u->fw != u->fh))
    {
        if (p_autocal_pup || p_in_pupgeom[0] != '\0')
        {
            /* Non-square frame: provisional centered 2x2 grid until autocal/in_pupgeom locks */
            u->subpix = 0;
            u->n      = n;
            for (int q = 0; q < 4; q++)
            {
                u->shx[q]      = q & 1;
                u->shy[q]      = (q >> 1) & 1;
                u->sx0[q]      = u->shx[q] * (u->fw - n);
                u->sy0[q]      = u->shy[q] * (u->fh - n);
                u->fx0[q]      = (double) u->sx0[q];
                u->fy0[q]      = (double) u->sy0[q];
                u->pup_cx[q]   = u->fx0[q] + 0.5 * (n - 1);
                u->pup_cy[q]   = u->fy0[q] + 0.5 * (n - 1);
                u->pup_rout[q] = 0.0;
            }
            u->have_pupgeom = 0;
            u->auto_diampix = 0.0;
            return (n >= 8) ? 0 : -1;
        }
        printf("[windlayers] ERROR: quadrant split needs an even square frame (%d x %d)\n", u->fw,
               u->fh);
        return -1;
    }
    u->subpix = 0;
    for (int q = 0; q < 4; q++)
    {
        u->shx[q]      = q & 1;
        u->shy[q]      = (q >> 1) & 1;
        u->sx0[q]      = u->shx[q] * n;
        u->sy0[q]      = u->shy[q] * n;
        u->fx0[q]      = (double) u->sx0[q];
        u->fy0[q]      = (double) u->sy0[q];
        u->pup_cx[q]   = u->fx0[q] + 0.5 * (n - 1);
        u->pup_cy[q]   = u->fy0[q] + 0.5 * (n - 1);
        u->pup_rout[q] = 0.0;
    }
    u->n            = n;
    u->have_pupgeom = 0;
    u->auto_diampix = 0.0;
    return 0;
}

/** @brief Free and (re)allocate the n x n pupil-grid working buffers and reset accumulators. */
static int wlu_alloc_grid(wlu_t *u)
{
    free(u->rptr);  u->rptr  = NULL;
    free(u->ridx);  u->ridx  = NULL;
    free(u->rwgt);  u->rwgt  = NULL;
    free(u->rsum);  u->rsum  = NULL;
    free(u->acc_i); u->acc_i = NULL;
    free(u->acc_a); u->acc_a = NULL;
    free(u->acc_b); u->acc_b = NULL;
    free(u->mean_i); u->mean_i = NULL;
    free(u->mean_a); u->mean_a = NULL;
    free(u->mean_b); u->mean_b = NULL;
    free(u->mask_i); u->mask_i = NULL;
    free(u->mask_k); u->mask_k = NULL;
    free(u->imap);  u->imap  = NULL;
    free(u->kmap);  u->kmap  = NULL;
    free(u->work);  u->work  = NULL;
    if (u->core != NULL)
    {
        wl_destroy(u->core);
        u->core = NULL;
    }
    const size_t np = (size_t) u->n * (size_t) u->n;
    u->acc_i        = (double *) calloc(np, sizeof(double));
    u->acc_a        = (double *) calloc(np, sizeof(double));
    u->acc_b        = (double *) calloc(np, sizeof(double));
    u->mean_i       = (double *) calloc(np, sizeof(double));
    u->mean_a       = (double *) calloc(np, sizeof(double));
    u->mean_b       = (double *) calloc(np, sizeof(double));
    u->mask_i       = (float *) calloc(np, sizeof(float));
    u->mask_k       = (float *) calloc(np, sizeof(float));
    u->imap         = (float *) calloc(np, sizeof(float));
    u->kmap         = (float *) calloc(np, sizeof(float));
    if (u->pmean != NULL)
    {
        memset(u->pmean, 0, sizeof(double) * (size_t) u->pnx * (size_t) u->pny);
    }
    u->npmean             = 0;
    u->nacc               = 0;
    u->nmean              = 0;
    u->acc_tot            = 0.0;
    u->mean_tot           = 0.0;
    u->blocks_at_analysis = 0;
    if (!u->acc_i || !u->acc_a || !u->acc_b || !u->mean_i || !u->mean_a || !u->mean_b ||
        !u->mask_i || !u->mask_k || !u->imap || !u->kmap)
    {
        return -1;
    }
    return 0;
}

/**
 * wlu_setup_resample() - Sparse operator taking the OPD map onto the n x n pupil grid
 *
 * Each pupil pixel averages bilinear samples of the OPD map over its own area, so that the OPD
 * gets the same pixel integration as the intensity. Pixels outside the OPD map get weight 0.
 */
static int wlu_setup_resample(wlu_t *u, double dx)
{
    const int n     = u->n;
    double    pitch = (p_phapitch > 0.0) ? p_phapitch : (n * dx / u->pnx);
    /* finer OPD map: area average of its pixels (nearest sample on a dense sub-grid);
     * coarser: bilinear interpolation, averaged over the pupil pixel */
    const int fine  = (pitch < 0.75 * dx);
    int       ss    = fine ? 2 * (int) ceil(dx / pitch) : 3;
    ss              = (ss < 3) ? 3 : ((ss > 16) ? 16 : ss);
    const int maxe  = ss * ss * 4;
    size_t    cap   = (size_t) n * n * maxe;
    int      *tidx  = (int *) malloc(sizeof(int) * (size_t) maxe);
    double   *twgt  = (double *) malloc(sizeof(double) * (size_t) maxe);

    u->rptr = (int *) malloc(sizeof(int) * ((size_t) n * n + 1));
    u->ridx = (int *) malloc(sizeof(int) * cap);
    u->rwgt = (float *) malloc(sizeof(float) * cap);
    u->rsum = (float *) calloc((size_t) n * n, sizeof(float));
    if (!tidx || !twgt || !u->rptr || !u->ridx || !u->rwgt || !u->rsum)
    {
        free(tidx);
        free(twgt);
        return -1;
    }
    int ne = 0;
    for (int iy = 0; iy < n; iy++)
    {
        for (int ix = 0; ix < n; ix++)
        {
            int nt = 0;
            u->rptr[iy * n + ix] = ne;
            for (int b = 0; b < ss; b++)
            {
                for (int a = 0; a < ss; a++)
                {
                    /* position on the pupil [m], centred */
                    double px = (ix - 0.5 * (n - 1) + (a + 0.5) / ss - 0.5) * dx;
                    double py = (iy - 0.5 * (n - 1) + (b + 0.5) / ss - 0.5) * dx;
                    if (p_phaorient & 4)
                    {
                        double t = px;
                        px       = py;
                        py       = t;
                    }
                    if (p_phaorient & 1)
                    {
                        px = -px;
                    }
                    if (p_phaorient & 2)
                    {
                        py = -py;
                    }
                    double ux = px / pitch + 0.5 * (u->pnx - 1) + p_phacx;
                    double uy = py / pitch + 0.5 * (u->pny - 1) + p_phacy;
                    if (ux < 0.0 || uy < 0.0 || ux > u->pnx - 1 || uy > u->pny - 1)
                    {
                        continue;
                    }
                    int x0 = (int) ux;
                    int y0 = (int) uy;
                    x0     = (x0 > u->pnx - 2) ? u->pnx - 2 : x0;
                    y0     = (y0 > u->pny - 2) ? u->pny - 2 : y0;
                    if (x0 < 0 || y0 < 0)
                    {
                        continue;
                    }
                    double fx   = ux - x0;
                    double fy   = uy - y0;
                    if (fine)
                    {
                        fx = (fx < 0.5) ? 0.0 : 1.0;
                        fy = (fy < 0.5) ? 0.0 : 1.0;
                    }
                    double w[4] = { (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy };
                    int    id[4] = { y0 * u->pnx + x0, y0 * u->pnx + x0 + 1,
                                     (y0 + 1) * u->pnx + x0, (y0 + 1) * u->pnx + x0 + 1 };
                    for (int e = 0; e < 4; e++)
                    {
                        int found = -1;
                        for (int t = 0; t < nt; t++)
                        {
                            if (tidx[t] == id[e])
                            {
                                found = t;
                                break;
                            }
                        }
                        if (found < 0)
                        {
                            found       = nt++;
                            tidx[found] = id[e];
                            twgt[found] = 0.0;
                        }
                        twgt[found] += w[e] / (ss * ss);
                    }
                }
            }
            double sum = 0.0;
            for (int t = 0; t < nt; t++)
            {
                u->ridx[ne] = tidx[t];
                u->rwgt[ne] = (float) twgt[t];
                sum += twgt[t];
                ne++;
            }
            u->rsum[iy * n + ix] = (float) sum;
        }
    }
    u->rptr[n * n] = ne;
    free(tidx);
    free(twgt);
    return 0;
}

/** @brief Add one WFS frame (and OPD frame) to the current time bin. Return 1 when full. */
static int wlu_ingest(wlu_t *u)
{
    const int    n  = u->n;
    const size_t np = (size_t) n * n;
    const float *f  = u->fwfs;

    if (u->nacc == 0)
    {
        u->acc_tot = 0.0;
        memset(u->acc_i, 0, sizeof(double) * np);
        memset(u->acc_a, 0, sizeof(double) * np);
        memset(u->acc_b, 0, sizeof(double) * np);
    }
    const size_t nfw = (size_t) u->fw * u->fh;
    double       bg  = (p_bg >= 0.0) ? p_bg : ((p_wfsmode == 0) ? wlu_corner_bg(f, u->fw, u->fh) : 0.0);
    u->bg_est        = bg;
    double ftot      = 0.0;
    if (p_wfsmode == 2)
    {
        for (size_t i = 0; i < np; i++)
        {
            double a = (double) f[i] - bg;
            double v = (a > 0.0) ? (a * a) : 0.0;
            u->acc_i[i] += v;
            ftot        += v;
        }
    }
    else
    {
        for (size_t i = 0; i < nfw; i++)
        {
            ftot += (double) f[i] - bg;
        }
        if (ftot < 0.0)
        {
            ftot = 0.0;
        }
        if (p_wfsmode != 0)
        {
            for (size_t i = 0; i < np; i++)
            {
                u->acc_i[i] += (double) f[i] - bg;
            }
        }
        else
        {
            for (int y = 0; y < n; y++)
            {
                for (int x = 0; x < n; x++)
                {
                    double tot = 0.0, hx = 0.0, hy = 0.0;
                    for (int q = 0; q < 4; q++)
                    {
                        double v =
                            (u->subpix
                                 ? wlu_bicubic_f(f, u->fw, u->fh, u->fx0[q] + x, u->fy0[q] + y)
                                 : (double) f[(size_t) (u->sy0[q] + y) * u->fw + u->sx0[q] + x]) -
                            bg;
                        tot += v;
                        hx  += u->shx[q] ? v : -v;
                        hy  += u->shy[q] ? v : -v;
                    }
                    size_t i = (size_t) y * n + x;
                    u->acc_i[i] += tot;
                    if (u->kmode == 0 && tot > 1e-6)
                    {
                        u->acc_a[i] += hx / tot;
                        u->acc_b[i] += hy / tot;
                    }
                }
            }
        }
    }
    u->acc_tot += ftot;
    if (u->kmode == 1 && u->rptr != NULL)
    {
        for (size_t i = 0; i < np; i++)
        {
            double s = 0.0;
            for (int e = u->rptr[i]; e < u->rptr[i + 1]; e++)
            {
                s += (double) u->rwgt[e] * u->fpha[u->ridx[e]];
            }
            u->acc_a[i] += s;
        }
    }
    else if (u->kmode == 1)
    {
        /* mask and pixel pitch not known yet: average the OPD on its own grid */
        const size_t npp = (size_t) u->pnx * u->pny;
        for (size_t i = 0; i < npp; i++)
        {
            u->pmean[i] += u->fpha[i];
        }
        u->npmean++;
    }
    u->nacc++;
    if (u->nacc < p_tbin)
    {
        return 0;
    }
    double inv = 1.0 / u->nacc;
    u->acc_tot *= inv;
    for (size_t i = 0; i < np; i++)
    {
        u->acc_i[i] *= inv;
        u->acc_a[i] *= inv;
        u->acc_b[i] *= inv;
    }
    u->nacc = 0;
    return 1;
}

/** @brief Add the current bin to the plain averages (warm-up, or first pass over a cube). */
static void wlu_mean_add(wlu_t *u)
{
    const size_t np = (size_t) u->n * u->n;
    u->mean_tot += u->acc_tot;
    for (size_t i = 0; i < np; i++)
    {
        u->mean_i[i] += u->acc_i[i];
        u->mean_a[i] += u->acc_a[i];
        u->mean_b[i] += u->acc_b[i];
    }
    u->nmean++;
}

/** @brief Turn the sums of wlu_mean_add() into averages. */
static void wlu_mean_finish(wlu_t *u)
{
    const size_t np = (size_t) u->n * u->n;
    if (u->nmean < 1)
    {
        return;
    }
    u->mean_tot /= u->nmean;
    for (size_t i = 0; i < np; i++)
    {
        u->mean_i[i] /= u->nmean;
        u->mean_a[i] /= u->nmean;
        u->mean_b[i] /= u->nmean;
    }
}

/** @brief Pupil mask from the mean intensity, K mask, then the estimator itself. */
static int wlu_make_core(wlu_t *u)
{
    const int    n   = u->n;
    const size_t np  = (size_t) n * n;
    float       *tmp = (float *) malloc(sizeof(float) * np);

    if (tmp == NULL)
    {
        return -1;
    }
    double dpix_known = (p_diampix > 0.0)
                            ? p_diampix
                            : ((u->auto_diampix > 4.0) ? u->auto_diampix : 0.0);
    int    clip_disk  = (p_wfsmode == 0 && dpix_known > 4.0);
    double cx_d       = 0.5 * (double) (n - 1);
    double cy_d       = 0.5 * (double) (n - 1);
    double r_disk     = 0.5 * dpix_known;
    double r_disk2    = r_disk * r_disk;
    double ref        = 0.0;

    if (clip_disk)
    {
        /* PyWFS mode with known pupil diameter: measure brightness inside the clear interior
         * annulus [0.45 R, 0.88 R] so unmodulated inter-pupil diffraction (r > R) and bright
         * outer diffraction rims (r > 0.9 R) cannot inflate ref or punch holes in the pupil. */
        double r_lo2 = (0.45 * r_disk) * (0.45 * r_disk);
        double r_hi2 = (0.88 * r_disk) * (0.88 * r_disk);
        size_t nring = 0;
        for (int y = 0; y < n; y++)
        {
            double dy = (double) y - cy_d;
            for (int x = 0; x < n; x++)
            {
                double dx0 = (double) x - cx_d;
                double r2  = dx0 * dx0 + dy * dy;
                if (r2 >= r_lo2 && r2 <= r_hi2)
                {
                    tmp[nring++] = (float) u->mean_i[(size_t) y * n + x];
                }
            }
        }
        if (nring >= 16)
        {
            qsort(tmp, nring, sizeof(float), wlu_cmp_float);
            ref = tmp[nring / 2];
        }
        else
        {
            size_t nin = 0;
            for (int y = 0; y < n; y++)
            {
                double dy = (double) y - cy_d;
                for (int x = 0; x < n; x++)
                {
                    double dx0 = (double) x - cx_d;
                    if (dx0 * dx0 + dy * dy <= r_disk2)
                    {
                        tmp[nin++] = (float) u->mean_i[(size_t) y * n + x];
                    }
                }
            }
            if (nin > 0)
            {
                qsort(tmp, nin, sizeof(float), wlu_cmp_float);
                ref = tmp[(size_t) (0.9 * (double) (nin - 1))];
            }
        }
    }
    else
    {
        for (size_t i = 0; i < np; i++)
        {
            tmp[i] = (float) u->mean_i[i];
        }
        qsort(tmp, np, sizeof(float), wlu_cmp_float);
        ref = tmp[(size_t) (0.9 * (np - 1))];
    }
    free(tmp);
    if (!(ref > 0.0))
    {
        printf("[windlayers] ERROR: no light in the intensity map\n");
        return -1;
    }
    int npix = 0, xlo = n, xhi = -1, ylo = n, yhi = -1;
    for (int y = 0; y < n; y++)
    {
        double dy = (double) y - cy_d;
        for (int x = 0; x < n; x++)
        {
            double dx0 = (double) x - cx_d;
            int    in  = (u->mean_i[(size_t) y * n + x] > p_maskthr * ref);
            if (in && clip_disk && (dx0 * dx0 + dy * dy > r_disk2))
            {
                in = 0;
            }
            u->mask_i[(size_t) y * n + x] = in ? 1.0f : 0.0f;
            if (in)
            {
                npix++;
                xlo = (x < xlo) ? x : xlo;
                xhi = (x > xhi) ? x : xhi;
                ylo = (y < ylo) ? y : ylo;
                yhi = (y > yhi) ? y : yhi;
            }
        }
    }
    if (npix < 32)
    {
        printf("[windlayers] ERROR: pupil mask has only %d pixels\n", npix);
        return -1;
    }
    double dpix = (dpix_known > 4.0) ? dpix_known : fmax(xhi - xlo + 1, yhi - ylo + 1);
    u->dx       = p_diam / dpix;
    o_dx        = u->dx;
    o_diampix   = dpix;
    o_bg        = u->bg_est;
    o_npix      = npix;

    if (u->kmode == 1)
    {
        /* the OPD resampling needs the pixel pitch: build it now, and take the mean OPD map
         * (averaged so far on its own grid) through it */
        if (wlu_setup_resample(u, u->dx) != 0)
        {
            return -1;
        }
        for (size_t i = 0; i < np; i++)
        {
            double s = 0.0;
            for (int e = u->rptr[i]; e < u->rptr[i + 1]; e++)
            {
                s += (double) u->rwgt[e] * u->pmean[u->ridx[e]];
            }
            u->mean_a[i] = (u->npmean > 0) ? s / u->npmean : 0.0;
            u->mean_b[i] = 0.0;
        }
    }
    /* K needs the pixel and its 4 neighbours (and, for an OPD map, full coverage by it) */
    for (int y = 0; y < n; y++)
    {
        for (int x = 0; x < n; x++)
        {
            size_t i  = (size_t) y * n + x;
            int    ok = (x > 0 && y > 0 && x < n - 1 && y < n - 1);
            if (ok)
            {
                ok = (u->mask_i[i] > 0.0f && u->mask_i[i - 1] > 0.0f && u->mask_i[i + 1] > 0.0f &&
                      u->mask_i[i - n] > 0.0f && u->mask_i[i + n] > 0.0f);
            }
            if (ok && u->kmode == 1)
            {
                ok = (u->rsum[i] > 0.999f && u->rsum[i - 1] > 0.999f && u->rsum[i + 1] > 0.999f &&
                      u->rsum[i - n] > 0.999f && u->rsum[i + n] > 0.999f);
            }
            u->mask_k[i] = ok ? 1.0f : 0.0f;
        }
    }

    /* fraction of camera flux inside the geometric pupil disk (r <= dpix/2 prevents bright
     * diffraction ringing on a flat WF from inflating flux_in via extra outer-rim pixels) */
    double cxm = 0.0, cym = 0.0, nm_f = 0.0;
    for (int y = 0; y < n; y++)
    {
        for (int x = 0; x < n; x++)
        {
            if (u->mask_i[(size_t) y * n + x] > 0.0f)
            {
                cxm += x;
                cym += y;
                nm_f += 1.0;
            }
        }
    }
    cxm /= (nm_f > 0.0) ? nm_f : 1.0;
    cym /= (nm_f > 0.0) ? nm_f : 1.0;
    double rmax2   = 0.25 * dpix * dpix;
    double in_flux = 0.0;
    for (int y = 0; y < n; y++)
    {
        for (int x = 0; x < n; x++)
        {
            size_t i  = (size_t) y * n + x;
            double r2 = (x - cxm) * (x - cxm) + (y - cym) * (y - cym);
            if (u->mask_i[i] > 0.0f && r2 <= rmax2)
            {
                in_flux += u->mean_i[i];
            }
        }
    }
    double flux_in = (u->mean_tot > 0.0) ? (in_flux / u->mean_tot) : 0.0;

    wl_cfg_t cfg  = { 0 };
    cfg.n         = n;
    cfg.dx        = u->dx;
    cfg.dt        = u->dtbin;
    cfg.diam      = p_diam;
    cfg.fmin      = (p_fmin > 0.0) ? p_fmin : (1.2 / p_diam);
    cfg.fmax      = (p_fmax > 0.0) ? p_fmax : (0.85 * 0.5 / u->dx);
    cfg.fmaxk     = cfg.fmax;
    cfg.pad       = 2;
    cfg.lagmax_s  = p_lagmax;
    cfg.vmax      = p_vmax;
    cfg.dv        = p_dv;
    cfg.nsigma    = p_nsigma;
    cfg.minsep    = p_minsep;
    cfg.minfrac   = 0.05;
    cfg.maxlayers = p_maxlayers;
    cfg.tavg      = p_tavg;
    cfg.kmode     = u->kmode;
    cfg.klag      = (u->kmode == 1) ? (p_phalag / p_tbin) : 0.0;
    cfg.autolag   = (p_autolag != 0);
    cfg.ksign     = (u->kmode == 1) ? p_phasign : 1;
    cfg.og          = p_og;
    cfg.phaifc      = p_phaifc;
    cfg.dm_plate_k2 = (p_dm_plate_k2 > 0.0) ? p_dm_plate_k2 : 0.0;
    cfg.dm_plate_k4 = (p_dm_plate_k4 > 0.0) ? p_dm_plate_k4 : 0.0;
    cfg.pyr         = (p_wfsmode == 0);
    cfg.modrad    = p_modrad;
    cfg.blur      = p_blur;
    cfg.corefrac  = p_corefrac;
    cfg.halo      = p_halo;
    cfg.igain     = (p_igain > 0.0) ? p_igain : 1.0;
    cfg.pyr_coh   = (p_pyrcoh != 0);
    cfg.flux_in   = flux_in;
    cfg.lambda_m  = (p_lambda > 0.0) ? (p_lambda * 1e-6) : 0.0;
    cfg.fresnel   = (p_fresnel != 0);
    if (u->kmode == 1)
    {
        cfg.phapitch = (p_phapitch > 0.0) ? p_phapitch : (n * u->dx / u->pnx);
        if (cfg.phapitch > 1.001 * u->dx)
        {
            /* a coarser OPD map carries nothing beyond its own Nyquist frequency */
            double fk = 0.8 * 0.5 / cfg.phapitch;
            cfg.fmaxk = (fk < cfg.fmax) ? fk : cfg.fmax;
        }
    }
    u->core = wl_create(&cfg, u->mask_k, u->mask_i);
    if (u->core == NULL)
    {
        printf("[windlayers] ERROR: cannot set up the estimator (band %.3f-%.3f cycles/m,"
               " dx %.4f m, dt %.4f s)\n",
               cfg.fmin, cfg.fmax, cfg.dx, cfg.dt);
        return -1;
    }
    o_corefrac = u->core->corefrac_used;
    o_fluxin   = flux_in;
    o_klag     = (u->kmode == 1) ? p_phalag : 0.0;
    u->work = (float *) malloc(sizeof(float) * 2 * (size_t) u->core->nfx * n);
    if (u->work == NULL)
    {
        return -1;
    }
    printf("[windlayers] map %d x %d%s, dx = %.4f m, %d pupil pixels (%d for K), dt = %.2f ms\n", n,
           n, u->subpix ? " (subpix)" : "", u->dx, npix, (int) lround(u->core->t0_kk),
           1e3 * u->dtbin);
    printf("[windlayers] band %.3f-%.3f cycles/m (K: %.3f), %d modes, lags to %d frames,"
           " blocks of %d frames\n",
           cfg.fmin, cfg.fmax, u->core->cfg.fmaxk, u->core->nm, u->core->lmax, u->core->nt);
    if (cfg.pyr)
    {
        printf("[windlayers] pyr T_I: %s, flux_in=%.4f (model %.4f..%.4f) -> corefrac=%.2f%s,"
               " fresnel=%s\n",
               cfg.pyr_coh ? "coherent" : "analytic", flux_in, u->core->flux_flat,
               u->core->flux_halo, u->core->corefrac_used, (p_corefrac < 0.0) ? " (auto)" : "",
               cfg.fresnel ? "ON" : "OFF");
    }
    fflush(stdout);
    return 0;
}

/** @brief Build the K and I maps of the current bin and hand them to the estimator. */
static int wlu_push(wlu_t *u, int update_mean)
{
    const int    n  = u->n;
    const size_t np = (size_t) n * n;

    if (update_mean && p_tmean > 0.0)
    {
        double a = u->dtbin / p_tmean;
        a        = (a > 1.0) ? 1.0 : a;
        for (size_t i = 0; i < np; i++)
        {
            u->mean_i[i] += a * (u->acc_i[i] - u->mean_i[i]);
            u->mean_a[i] += a * (u->acc_a[i] - u->mean_a[i]);
            u->mean_b[i] += a * (u->acc_b[i] - u->mean_b[i]);
        }
    }
    double si = 0.0, ni = 0.0;
    for (size_t i = 0; i < np; i++)
    {
        float v = 0.0f;
        if (u->mask_i[i] > 0.0f && u->mean_i[i] > 0.0)
        {
            v  = (float) (u->acc_i[i] / u->mean_i[i] - 1.0);
            si += v;
            ni += 1.0;
        }
        u->imap[i] = v;
    }
    float mi = (ni > 0.0) ? (float) (si / ni) : 0.0f;
    for (size_t i = 0; i < np; i++)
    {
        if (u->mask_i[i] > 0.0f)
        {
            u->imap[i] -= mi;
        }
    }
    /* K: laplacian of the OPD [1/m], or divergence of the slopes times lambda / (2 pi) */
    const double ka = u->kmode ? (p_phaunit / (u->dx * u->dx))
                               : (p_lambda * 1e-6 / (2.0 * WL_PI) / (2.0 * u->dx));
    double       sk = 0.0, nk = 0.0;
    for (size_t i = 0; i < np; i++)
    {
        float v = 0.0f;
        if (u->mask_k[i] > 0.0f)
        {
            if (u->kmode)
            {
                v = (float) (ka * ((u->acc_a[i - 1] - u->mean_a[i - 1]) +
                                   (u->acc_a[i + 1] - u->mean_a[i + 1]) +
                                   (u->acc_a[i - n] - u->mean_a[i - n]) +
                                   (u->acc_a[i + n] - u->mean_a[i + n]) -
                                   4.0 * (u->acc_a[i] - u->mean_a[i])));
            }
            else
            {
                v = (float) (ka * ((u->acc_a[i + 1] - u->mean_a[i + 1]) -
                                   (u->acc_a[i - 1] - u->mean_a[i - 1]) +
                                   (u->acc_b[i + n] - u->mean_b[i + n]) -
                                   (u->acc_b[i - n] - u->mean_b[i - n])));
            }
            sk += v;
            nk += 1.0;
        }
        u->kmap[i] = v;
    }
    float mk = (nk > 0.0) ? (float) (sk / nk) : 0.0f;
    for (size_t i = 0; i < np; i++)
    {
        if (u->mask_k[i] > 0.0f)
        {
            u->kmap[i] -= mk;
        }
    }
    return wl_push(u->core, u->kmap, u->imap, u->work);
}

/** @brief Text table of the layers. */
static void wlu_report(const wlu_t *u, FILE *f)
{
    const wl_core_t *c = u->core;
    fprintf(f, "# windlayers: %ld frames, %.1f s, %d layers, K from %s, sign %+d\n",
            (long) c->nframes, c->tint_s, c->nlayers, u->kmode ? "OPD map" : "pyramid slopes",
            c->ksign_used);
    if (o_ngaps > 0 || u->nblkdrop > 0)
    {
        fprintf(f, "# live: %ld frame gaps, %ld blocks dropped\n", (long) o_ngaps, u->nblkdrop);
    }
    double      klag_fr = c->klag_used * p_tbin;
    const char *lag_src = (c->cfg.autolag && fabs(c->cfg.klag) < 1e-9 && fabs(klag_fr) > 1e-3)
                              ? " (auto)"
                              : "";
    fprintf(f, "# dx %.4f m, dt %.4f s, diampix %.2f, bg %.2f ADU, band %.3f-%.3f cycles/m, corefrac %.2f, klag %+.2f fr%s, distance %s\n",
            u->dx, u->dtbin, o_diampix, u->bg_est, c->cfg.fmin, c->cfg.fmax, c->corefrac_used,
            klag_fr, lag_src,
            u->kmode ? "calibrated by the OPD stream" : "from the slopes model (indicative)");
    if (u->kmode && (c->cfg.dm_plate_k2 > 0.0 || c->cfg.dm_plate_k4 > 0.0))
    {
        fprintf(f, "# dm_plate: force-driven plate stiffness k2=%.4f k4=%.4f (phapitch=%.4f m, phaifc=%.3f)\n",
                c->cfg.dm_plate_k2, c->cfg.dm_plate_k4, c->cfg.phapitch, c->cfg.phaifc);
    }
    if (p_wfsmode == 0)
    {
        fprintf(f, "# pupgeom: p0=(%.2f,%.2f) p1=(%.2f,%.2f) p2=(%.2f,%.2f) p3=(%.2f,%.2f) R=%.2f (%s)\n",
                u->pup_cx[0], u->pup_cy[0], u->pup_cx[1], u->pup_cy[1], u->pup_cx[2], u->pup_cy[2],
                u->pup_cx[3], u->pup_cy[3],
                0.25 * (u->pup_rout[0] + u->pup_rout[1] + u->pup_rout[2] + u->pup_rout[3]),
                u->have_pupgeom ? (u->subpix ? "subpix" : "aligned") : "quadrants");
    }
    fprintf(f, "# %2s %7s %7s %7s %7s %7s %6s %6s %6s %6s %6s %9s %8s %6s %9s %9s\n", "l", "vx",
            "vy", "speed", "dir", "snr", "pk_k", "pk_i", "pk_x", "frac_k", "frac_i", "z[m]",
            "zerr", "coh", "z_axis", "z_diag");
    for (int l = 0; l < c->nlayers; l++)
    {
        const wl_layer_t *L = &c->layers[l];
        fprintf(f, "  %2d %7.2f %7.2f %7.2f %7.1f %7.1f %6.3f %6.3f %6.3f %6.3f %6.3f %9.0f"
                   " %8.0f %6.2f %9.0f %9.0f\n",
                l, L->vx, L->vy, L->speed, L->dir, L->snr, L->pk_k, L->pk_i, L->pk_x, L->frac_k,
                L->frac_i, L->z, L->zerr, L->coh, L->z_axis, L->z_diag);
    }
    if (c->nlayers > 0)
    {
        fprintf(f, "# diag (xarg[rad], zerr_f/zerr_blk[m]):");
        for (int l = 0; l < c->nlayers; l++)
        {
            const wl_layer_t *L = &c->layers[l];
            fprintf(f, " l%d=(%+.2f,%.0f/%.0f)", l, L->xarg, L->zerr_f, L->zerr_blk);
        }
        fprintf(f, "\n");
    }
    fflush(f);
}

/** @brief Helper: print a finite double or empty string for CSV history. */
static void wlu_csv_opt_f(FILE *f, double v, int digits)
{
    if (isfinite(v))
    {
        fprintf(f, "%.*f", digits, v);
    }
}

/** @brief Append one analysis snapshot (one row per detected layer) to p_history CSV. */
static void wlu_history_append(wlu_t *u, uint64_t wfs_cnt0, int64_t nframes_cum)
{
    if (p_history[0] == '\0')
    {
        return;
    }
    const wl_core_t *c    = u->core;
    const char      *mode = u->hist_hdr_done ? "a" : "w";
    FILE            *f    = fopen(p_history, mode);
    if (f == NULL)
    {
        return;
    }
    if (!u->hist_hdr_done)
    {
        fprintf(f,
                "update_idx,wfs_cnt0,nframes_cum,c_nframes,nblocks,tint_s,ksign,zvalid,"
                "layer_idx,vx_mps,vy_mps,speed_mps,dir_deg,snr,pk_k,pk_i,pk_x,frac_k,frac_i,"
                "z_m,zerr_m,coh,z_axis_m,z_diag_m\n");
        u->hist_hdr_done = 1;
    }
    long long uid = (long long) u->update_seq;
    if (c->nlayers <= 0)
    {
        fprintf(f, "%lld,%llu,%lld,%ld,%ld,%.4f,%d,%d,-1,,,,,,,,,,,,,,,\n", uid,
                (unsigned long long) wfs_cnt0, (long long) nframes_cum, (long) c->nframes,
                (long) c->nblk_total, c->tint_s, c->ksign_used, u->kmode);
    }
    else
    {
        for (int l = 0; l < c->nlayers; l++)
        {
            const wl_layer_t *L = &c->layers[l];
            fprintf(f, "%lld,%llu,%lld,%ld,%ld,%.4f,%d,%d,%d,%.4f,%.4f,%.4f,%.2f,%.2f,%.5f,%.5f,%.5f,%.5f,%.5f,",
                    uid, (unsigned long long) wfs_cnt0, (long long) nframes_cum, (long) c->nframes,
                    (long) c->nblk_total, c->tint_s, c->ksign_used, u->kmode, l, L->vx, L->vy,
                    L->speed, L->dir, L->snr, L->pk_k, L->pk_i, L->pk_x, L->frac_k, L->frac_i);
            wlu_csv_opt_f(f, L->z, 1);
            fputc(',', f);
            wlu_csv_opt_f(f, L->zerr, 1);
            fputc(',', f);
            wlu_csv_opt_f(f, L->coh, 4);
            fputc(',', f);
            wlu_csv_opt_f(f, L->z_axis, 1);
            fputc(',', f);
            wlu_csv_opt_f(f, L->z_diag, 1);
            fputc('\n', f);
        }
    }
    fclose(f);
}

static int wlu_cmp_f32(const void *a, const void *b)
{
    float fa = *(const float *) a;
    float fb = *(const float *) b;
    return (fa > fb) - (fa < fb);
}

/** @brief Append one quantized (vmapk, vmapi, vmapx) filmstrip frame to p_vmap_hist. */
static void wlu_vmap_hist_append(wlu_t *u, uint64_t wfs_cnt0)
{
    if (p_vmap_hist[0] == '\0')
    {
        return;
    }
    const wl_core_t *c = u->core;
    if (c == NULL || c->nv <= 0 || c->vmap_k == NULL || c->vmap_i == NULL || c->vmap_x == NULL)
    {
        return;
    }

    const int    nv    = c->nv;
    const int    gn    = (nv <= 80) ? nv : 80;
    const size_t n2    = (size_t) gn * (size_t) gn;
    const float *sv[3] = { c->vmap_k, c->vmap_i, c->vmap_x };

    float   *resamp = (float *) malloc(sizeof(float) * n2);
    float   *sorted = (float *) malloc(sizeof(float) * n2);
    uint8_t *qbuf   = (uint8_t *) malloc(3u * n2);
    if (resamp == NULL || sorted == NULL || qbuf == NULL)
    {
        free(resamp);
        free(sorted);
        free(qbuf);
        return;
    }

    float        vrange[6] = { 0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f };
    const double scale     = (gn > 1) ? ((double) (nv - 1) / (double) (gn - 1)) : 0.0;

    for (int m = 0; m < 3; m++)
    {
        const float *src = sv[m];
        for (int oy = 0; oy < gn; oy++)
        {
            double sy = (double) oy * scale;
            int    y0 = (int) sy;
            int    y1 = (y0 + 1 < nv) ? (y0 + 1) : (nv - 1);
            double fy = sy - (double) y0;
            for (int ox = 0; ox < gn; ox++)
            {
                double sx  = (double) ox * scale;
                int    x0  = (int) sx;
                int    x1  = (x0 + 1 < nv) ? (x0 + 1) : (nv - 1);
                double fx  = sx - (double) x0;
                double v00 = (double) src[(size_t) y0 * (size_t) nv + (size_t) x0];
                double v10 = (double) src[(size_t) y0 * (size_t) nv + (size_t) x1];
                double v01 = (double) src[(size_t) y1 * (size_t) nv + (size_t) x0];
                double v11 = (double) src[(size_t) y1 * (size_t) nv + (size_t) x1];
                double v   = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) +
                             fy * ((1.0 - fx) * v01 + fx * v11);
                if (!isfinite(v))
                {
                    v = 0.0;
                }
                size_t idx  = (size_t) oy * (size_t) gn + (size_t) ox;
                resamp[idx] = (float) v;
                sorted[idx] = (m == 2) ? fabsf((float) v) : (float) v;
            }
        }

        qsort(sorted, n2, sizeof(float), wlu_cmp_f32);
        float vlo = 0.0f;
        float vhi = 1e-9f;
        if (m == 2)
        {
            float lim = sorted[(size_t) (0.996 * (double) (n2 - 1u))];
            if (!isfinite(lim) || lim < 1e-9f)
            {
                lim = 1e-9f;
            }
            vlo = -lim;
            vhi = lim;
        }
        else
        {
            float p10  = sorted[(size_t) (0.10 * (double) (n2 - 1u))];
            float p997 = sorted[(size_t) (0.997 * (double) (n2 - 1u))];
            vlo        = (isfinite(p10) && p10 > 0.0f) ? p10 : 0.0f;
            vhi        = (isfinite(p997) && p997 > 1e-9f) ? p997 : 1e-9f;
            if (vlo >= 0.8f * vhi)
            {
                vlo = 0.0f;
            }
        }
        vrange[2 * m]     = vlo;
        vrange[2 * m + 1] = vhi;

        const double inv_span = 1.0 / (double) (vhi - vlo);
        uint8_t     *dst      = qbuf + (size_t) m * n2;
        for (size_t i = 0; i < n2; i++)
        {
            double norm = ((double) resamp[i] - (double) vlo) * inv_span;
            if (!isfinite(norm) || norm <= 0.0)
            {
                dst[i] = 0u;
            }
            else if (norm >= 1.0)
            {
                dst[i] = 255u;
            }
            else
            {
                dst[i] = (uint8_t) llround(norm * 255.0);
            }
        }
    }

    const char *mode = u->vmap_hist_hdr_done ? "ab" : "wb";
    FILE       *f    = fopen(p_vmap_hist, mode);
    if (f != NULL)
    {
        if (!u->vmap_hist_hdr_done)
        {
            uint8_t  fh[32];
            uint32_t ver   = 1u;
            uint32_t gnu   = (uint32_t) gn;
            uint32_t nmaps = 3u;
            uint32_t flags = 1u; /* bit 0: vmapx symmetric around 0 */
            float    vmax  = (float) ((nv / 2) * c->cfg.dv);
            float    dvo   = (float) c->cfg.dv;
            memcpy(fh + 0, "WLVHIST1", 8);
            memcpy(fh + 8, &ver, 4);
            memcpy(fh + 12, &gnu, 4);
            memcpy(fh + 16, &nmaps, 4);
            memcpy(fh + 20, &flags, 4);
            memcpy(fh + 24, &vmax, 4);
            memcpy(fh + 28, &dvo, 4);
            if (fwrite(fh, 1, sizeof(fh), f) == sizeof(fh))
            {
                u->vmap_hist_hdr_done = 1;
            }
        }
        if (u->vmap_hist_hdr_done)
        {
            uint8_t rec[48];
            int64_t uid   = u->update_seq;
            float   tints = (float) c->tint_s;
            int32_t ks    = (int32_t) c->ksign_used;
            memcpy(rec + 0, &uid, 8);
            memcpy(rec + 8, &wfs_cnt0, 8);
            memcpy(rec + 16, &tints, 4);
            memcpy(rec + 20, &ks, 4);
            memcpy(rec + 24, vrange, 24);
            (void) fwrite(rec, 1, sizeof(rec), f);
            (void) fwrite(qbuf, 1, 3u * n2, f);
        }
        fclose(f);
    }

    free(resamp);
    free(sorted);
    free(qbuf);
}

/** @brief Run the analysis and publish maps, table, FPS outputs and report. */
static void wlu_analyze(wlu_t *u, PROCESSINFO *pinfo, uint64_t wfs_cnt0, int64_t nframes_cum)
{
    wl_core_t *c  = u->core;
    int        nk = wl_analyze(c);
    if (nk < 0)
    {
        return;
    }
    const size_t nq = (size_t) c->nv * c->nv;
    IMGID       *vm[3] = { &u->o_vk, &u->o_vi, &u->o_vx };
    const float *sv[3] = { c->vmap_k, c->vmap_i, c->vmap_x };
    for (int k = 0; k < 3; k++)
    {
        if (vm[k]->ID == -1)
        {
            continue;
        }
        vm[k]->md->write = 1;
        memcpy(vm[k]->im->array.F, sv[k], sizeof(float) * nq);
        wlu_post(pinfo, vm[k], NULL);
    }
    if (u->o_lay.ID != -1)
    {
        float *t         = u->o_lay.im->array.F;
        u->o_lay.md->write = 1;
        memset(t, 0, sizeof(float) * WLU_NCOL * WL_MAXLAYERS);
        for (int l = 0; l < nk; l++)
        {
            const wl_layer_t *L = &c->layers[l];
            float            *r = t + (size_t) l * WLU_NCOL;
            r[0]  = (float) L->vx;
            r[1]  = (float) L->vy;
            r[2]  = (float) L->speed;
            r[3]  = (float) L->dir;
            r[4]  = (float) L->snr;
            r[5]  = (float) L->pk_k;
            r[6]  = (float) L->pk_i;
            r[7]  = (float) L->pk_x;
            r[8]  = (float) L->frac_k;
            r[9]  = (float) L->frac_i;
            r[10] = (float) L->z;
            r[11] = (float) L->zerr;
            r[12] = (float) L->coh;
            r[13] = (float) L->z_axis;
            r[14] = (float) L->z_diag;
            r[15] = 1.0f;
        }
        wlu_post(pinfo, &u->o_lay, NULL);
    }
    u->update_seq++;
    o_nupdates = u->update_seq;
    o_nlayers  = nk;
    o_nblocks  = c->nblk_total;
    o_tint     = c->tint_s;
    o_ksign    = c->ksign_used;
    o_klag     = c->klag_used * p_tbin;
    o_zvalid   = u->kmode;
    for (int l = 0; l < WLU_NLAYOUT; l++)
    {
        o_speed[l] = (l < nk) ? c->layers[l].speed : 0.0;
        o_dir[l]   = (l < nk) ? c->layers[l].dir : 0.0;
        o_z[l]     = (l < nk && isfinite(c->layers[l].z)) ? c->layers[l].z : 0.0;
    }
    wlu_history_append(u, wfs_cnt0, nframes_cum);
    wlu_vmap_hist_append(u, wfs_cnt0);
    wlu_report(u, stdout);
    if (p_report[0] != '\0')
    {
        FILE *f = fopen(p_report, "w");
        if (f != NULL)
        {
            wlu_report(u, f);
            fclose(f);
        }
    }
    o_nblocks = c->nblk_total;
}

/* ---------------------------------------------------------------- worker thread (live) */

/** @brief Worker: transform each block copy, and analyse when asked. */
static void *wlu_worker(void *arg)
{
    wlu_t *u = (wlu_t *) arg;

    /* the worker must never take CPU from the loops it observes: few threads, low priority */
#ifdef _OPENMP
    omp_set_num_threads((p_nthread > 0) ? p_nthread : 1);
#endif
    if (setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 10) != 0)
    {
        /* not fatal: the worker then runs at the priority of the unit */
    }

    pthread_mutex_lock(&u->mx);
    while (!u->th_quit)
    {
        if (!u->th_job)
        {
            pthread_cond_wait(&u->cv, &u->mx);
            continue;
        }
        int      ana         = u->th_ana;
        uint64_t wfs_cnt0    = u->th_wfs_cnt0;
        int64_t  nframes_cum = u->th_nframes_cum;
        u->th_job            = 0;
        u->th_busy           = 1;
        pthread_mutex_unlock(&u->mx);

        wl_block_process(u->core);
        if (ana)
        {
            /* streams are posted without the processinfo of the frame loop */
            wlu_analyze(u, NULL, wfs_cnt0, nframes_cum);
        }

        pthread_mutex_lock(&u->mx);
        u->th_busy = 0;
        pthread_cond_broadcast(&u->cv);
    }
    pthread_mutex_unlock(&u->mx);
    return NULL;
}

static int wlu_worker_start(wlu_t *u)
{
    pthread_mutex_init(&u->mx, NULL);
    pthread_cond_init(&u->cv, NULL);
    u->th_job = u->th_busy = u->th_ana = u->th_quit = 0;
    if (pthread_create(&u->th, NULL, wlu_worker, u) != 0)
    {
        printf("[windlayers] ERROR: cannot start the worker thread\n");
        return -1;
    }
    u->th_on = 1;
    return 0;
}

/** @brief Wait until the worker has nothing left to do. */
static void wlu_worker_wait(wlu_t *u)
{
    if (!u->th_on)
    {
        return;
    }
    pthread_mutex_lock(&u->mx);
    while (u->th_job || u->th_busy)
    {
        pthread_cond_wait(&u->cv, &u->mx);
    }
    pthread_mutex_unlock(&u->mx);
}

/**
 * wlu_worker_submit() - Give the full block to the worker
 *
 * Return: 1 when the block was taken, 0 when it was dropped because the worker is still on the
 * previous one (the frame loop does not wait).
 */
static int wlu_worker_submit(wlu_t *u, int analyze, uint64_t wfs_cnt0, int64_t nframes_cum)
{
    int taken = 0;

    pthread_mutex_lock(&u->mx);
    if (!u->th_job && !u->th_busy)
    {
        wl_block_take(u->core, 1);
        u->th_job         = 1;
        u->th_ana         = analyze;
        u->th_wfs_cnt0    = wfs_cnt0;
        u->th_nframes_cum = nframes_cum;
        taken             = 1;
        pthread_cond_broadcast(&u->cv);
    }
    else
    {
        wl_block_take(u->core, 0);
        u->nblkdrop++;
    }
    pthread_mutex_unlock(&u->mx);
    return taken;
}

static void wlu_worker_stop(wlu_t *u)
{
    if (!u->th_on)
    {
        return;
    }
    pthread_mutex_lock(&u->mx);
    u->th_quit = 1;
    pthread_cond_broadcast(&u->cv);
    pthread_mutex_unlock(&u->mx);
    pthread_join(u->th, NULL);
    pthread_mutex_destroy(&u->mx);
    pthread_cond_destroy(&u->cv);
    u->th_on = 0;
}

static void wlu_free(wlu_t *u)
{
    free(u->rptr);
    free(u->ridx);
    free(u->rwgt);
    free(u->rsum);
    free(u->fwfs);
    free(u->fpha);
    free(u->pmean);
    free(u->acc_i);
    free(u->acc_a);
    free(u->acc_b);
    free(u->mean_i);
    free(u->mean_a);
    free(u->mean_b);
    free(u->mask_i);
    free(u->mask_k);
    free(u->imap);
    free(u->kmap);
    free(u->work);
    wl_destroy(u->core);
    if (u->img_pupgeom.ID != -1)
    {
        imgid_free(&u->img_pupgeom);
    }
    imgid_free(&u->o_vk);
    imgid_free(&u->o_vi);
    imgid_free(&u->o_vx);
    imgid_free(&u->o_lay);
    imgid_free(&u->o_im);
    imgid_free(&u->o_km);
    imgid_free(&u->o_pupgeom);
}

/** @brief Post the active 4-pupil geometry stream [4 x 4] (xc, yc, rout, valid). */
static void wlu_post_pupgeom(wlu_t *u, PROCESSINFO *pinfo)
{
    if (u->o_pupgeom.ID == -1)
    {
        return;
    }
    u->o_pupgeom.md->write = 1;
    float *dst             = u->o_pupgeom.im->array.F;
    for (int q = 0; q < 4; q++)
    {
        float *row = dst + (size_t) q * 4u;
        row[0]     = (float) u->pup_cx[q];
        row[1]     = (float) u->pup_cy[q];
        row[2]     = (float) ((u->pup_rout[q] > 0.0) ? u->pup_rout[q] : (0.5 * o_diampix));
        row[3]     = u->have_pupgeom ? 1.0f : 0.0f;
    }
    wlu_post(pinfo, &u->o_pupgeom, NULL);
}

/** @brief Create the output streams once the estimator exists (idempotent on re-warm). */
static void wlu_make_outputs(wlu_t *u)
{
    char        name[STRINGMAXLEN_IMAGE_NAME];
    const int   nv    = u->core->nv;
    IMGID      *vm[3] = { &u->o_vk, &u->o_vi, &u->o_vx };
    const char *sf[3] = { "vmapk", "vmapi", "vmapx" };

    for (int k = 0; k < 3; k++)
    {
        if (vm[k]->ID == -1)
        {
            snprintf(name, sizeof(name), "%.40s_%s", p_outname, sf[k]);
            *vm[k] = stream_connect_create_2Df32(name, (uint32_t) nv, (uint32_t) nv);
            image_write_keyword_D(name, "VMAX", (nv / 2) * u->core->cfg.dv, "map half-width [m/s]");
            image_write_keyword_D(name, "DV", u->core->cfg.dv, "map step [m/s]");
        }
    }
    if (u->o_lay.ID == -1)
    {
        snprintf(name, sizeof(name), "%.40s_layers", p_outname);
        u->o_lay = stream_connect_create_2Df32(name, WLU_NCOL, WL_MAXLAYERS);
    }
    if (p_wfsmode == 0)
    {
        if (u->o_pupgeom.ID == -1)
        {
            snprintf(name, sizeof(name), "%.40s_pupgeom", p_outname);
            u->o_pupgeom = stream_connect_create_2Df32(name, 4u, 4u);
        }
        wlu_post_pupgeom(u, NULL);
    }
    if (p_dbgmaps)
    {
        if (u->o_im.ID == -1)
        {
            snprintf(name, sizeof(name), "%.40s_imap", p_outname);
            u->o_im = stream_connect_create_2Df32(name, (uint32_t) u->n, (uint32_t) u->n);
        }
        if (u->o_km.ID == -1)
        {
            snprintf(name, sizeof(name), "%.40s_kmap", p_outname);
            u->o_km = stream_connect_create_2Df32(name, (uint32_t) u->n, (uint32_t) u->n);
        }
    }
}

/** @brief Post the two analysed maps (debug). */
static void wlu_post_maps(wlu_t *u, PROCESSINFO *pinfo)
{
    const size_t np = (size_t) u->n * u->n;
    if (u->o_im.ID != -1)
    {
        u->o_im.md->write = 1;
        memcpy(u->o_im.im->array.F, u->imap, sizeof(float) * np);
        wlu_post(pinfo, &u->o_im, NULL);
    }
    if (u->o_km.ID != -1)
    {
        u->o_km.md->write = 1;
        memcpy(u->o_km.im->array.F, u->kmap, sizeof(float) * np);
        wlu_post(pinfo, &u->o_km, NULL);
    }
}

/* ================================================================
 * 4.  COMPUTE
 * ============================================================= */

static errno_t windlayers_compute(const MILK_RUNNABLE *self)
{
    wlu_t u;
    memset(&u, 0, sizeof(u));
    u.img_pupgeom.ID = -1;
    u.o_vk.ID = u.o_vi.ID = u.o_vx.ID = u.o_lay.ID = u.o_im.ID = u.o_km.ID = u.o_pupgeom.ID = -1;

    IMGID img_wfs = stream_connect(p_wfs);
    if (img_wfs.ID == -1)
    {
        printf("[windlayers] ERROR: WFS stream \"%s\" not found\n", p_wfs);
        return RETURN_FAILURE;
    }
    IMGID img_pha = { 0 };
    img_pha.ID    = -1;
    if (p_pha[0] != '\0')
    {
        img_pha = stream_connect(p_pha);
        if (img_pha.ID == -1)
        {
            printf("[windlayers] ERROR: OPD stream \"%s\" not found\n", p_pha);
            return RETURN_FAILURE;
        }
    }
    const int  iscube = (img_wfs.md->naxis == 3);
    const long nz     = iscube ? (long) img_wfs.md->size[2] : 0;

    u.fw    = (int) img_wfs.md->size[0];
    u.fh    = (int) img_wfs.md->size[1];
    u.kmode = (img_pha.ID != -1) ? 1 : 0;
    if (p_tbin < 1)
    {
        p_tbin = 1;
    }
    if (!(p_frate > 0.0))
    {
        printf("[windlayers] ERROR: set .frate, the WFS frame rate [Hz]\n");
        return RETURN_FAILURE;
    }
    if (p_wfsmode < 0 || p_wfsmode > 2)
    {
        printf("[windlayers] ERROR: .wfsmode must be 0 (PyWFS), 1 (intensity), or 2 (amplitude)\n");
        return RETURN_FAILURE;
    }
    if (u.kmode == 0 && p_wfsmode != 0)
    {
        printf("[windlayers] ERROR: .wfsmode %d requires an OPD stream (.pha)\n", p_wfsmode);
        return RETURN_FAILURE;
    }
    if (iscube && u.kmode == 1 &&
        (img_pha.md->naxis != 3 || (long) img_pha.md->size[2] < nz))
    {
        printf("[windlayers] ERROR: .pha must be a cube of at least %ld frames\n", nz);
        return RETURN_FAILURE;
    }
    if (p_wfsmode == 0 && p_pupx[0] == '\0' && p_pupy[0] == '\0' && p_in_pupgeom[0] != '\0')
    {
        u.img_pupgeom = stream_connect(p_in_pupgeom);
    }
    if (wlu_setup_geometry(&u) != 0)
    {
        wlu_free(&u);
        return RETURN_FAILURE;
    }
    if (u.have_pupgeom && u.img_pupgeom.ID != -1)
    {
        printf("[windlayers] geometry from SHM \"%s\": "
               "p0=(%.2f,%.2f) p1=(%.2f,%.2f) p2=(%.2f,%.2f) p3=(%.2f,%.2f) R=%.2f -> %dx%d\n",
               p_in_pupgeom, u.pup_cx[0], u.pup_cy[0], u.pup_cx[1], u.pup_cy[1], u.pup_cx[2],
               u.pup_cy[2], u.pup_cx[3], u.pup_cy[3], 0.5 * u.auto_diampix, u.n, u.n);
    }

    /* Offline 3D cube: temporal-variance 4-pupil auto-calibration before Pass 0 */
    if (iscube && p_wfsmode == 0 && !u.have_pupgeom && p_autocal_pup && nz >= 8)
    {
        uint32_t     ncal   = (nz > 64) ? 64u : (uint32_t) nz;
        const size_t nfw    = (size_t) u.fw * (size_t) u.fh;
        float       *calbuf = (float *) malloc((size_t) ncal * nfw * sizeof(float));
        if (calbuf != NULL)
        {
            int ok_read = 1;
            for (uint32_t ci = 0u; ci < ncal; ci++)
            {
                long sl = (long) (((uint64_t) ci * (uint64_t) nz) / ncal);
                if (wlu_to_float(img_wfs.im, sl, calbuf + (size_t) ci * nfw) != 0)
                {
                    ok_read = 0;
                    break;
                }
            }
            double acx[4], acy[4], arout[4];
            if (ok_read &&
                wl_detect_pupils_cube(calbuf, (uint32_t) u.fw, (uint32_t) u.fh, ncal, acx, acy,
                                      arout) == 0 &&
                wlu_setup_geometry_coords(&u, acx, acy, arout) == 0)
            {
                printf("[windlayers] autocal (cube N=%u): "
                       "p0=(%.2f,%.2f) p1=(%.2f,%.2f) p2=(%.2f,%.2f) p3=(%.2f,%.2f) R=%.2f -> %dx%d\n",
                       ncal, acx[0], acy[0], acx[1], acy[1], acx[2], acy[2], acx[3], acy[3],
                       arout[0], u.n, u.n);
                fflush(stdout);
            }
            free(calbuf);
        }
    }

    u.dtbin = p_tbin / p_frate;

    u.fwfs = (float *) malloc(sizeof(float) * (size_t) u.fw * (size_t) u.fh);
    int ok = (u.fwfs != NULL);
    if (ok && u.kmode == 1)
    {
        u.pnx   = (int) img_pha.md->size[0];
        u.pny   = (int) img_pha.md->size[1];
        u.fpha  = (float *) malloc(sizeof(float) * (size_t) u.pnx * (size_t) u.pny);
        u.pmean = (double *) calloc((size_t) u.pnx * (size_t) u.pny, sizeof(double));
        ok      = (u.fpha != NULL && u.pmean != NULL);
    }
    if (ok && wlu_alloc_grid(&u) != 0)
    {
        ok = 0;
    }
    if (!ok)
    {
        wlu_free(&u);
        return RETURN_FAILURE;
    }
    o_nframes  = 0;
    o_nupdates = 0;
    o_ngaps    = 0;
    o_nlayers  = 0;

    errno_t ret      = RETURN_SUCCESS;
    long    nsub     = 0; /* blocks handed to the worker */
    long    nwarm    = (long) ceil(p_twarm / u.dtbin);
    long    lastcnt  = -1;
    int     warming  = 1;
    nwarm            = (nwarm < 8) ? 8 : nwarm;

    /* Live temporal-variance 4-pupil autocal buffer (collected before warmup if needed) */
    const int    watch_pupgeom = (!iscube && p_wfsmode == 0 && p_pupx[0] == '\0' &&
                                  p_pupy[0] == '\0' && p_in_pupgeom[0] != '\0');
    uint32_t     live_cal_cap  = (!iscube && p_wfsmode == 0 && !u.have_pupgeom && p_autocal_pup)
                                     ? 64u
                                     : 0u;
    uint32_t     live_cal_cnt  = 0u;
    uint64_t     live_cal_tick = 0u;
    uint32_t     live_cal_str  = (uint32_t) lround(0.004 * p_frate);
    if (live_cal_str < 1u) live_cal_str = 1u;
    if (live_cal_str > 8u) live_cal_str = 8u;
    float *live_cal_buf = (live_cal_cap > 0u)
                              ? (float *) malloc((size_t) live_cal_cap * (size_t) u.fw *
                                                 (size_t) u.fh * sizeof(float))
                              : NULL;
    if (live_cal_buf == NULL)
    {
        live_cal_cap = 0u;
    }
    uint64_t poll_tick = 0u;

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        if (iscube)
        {
            /* telemetry cube: first pass for the mean maps and the mask, second pass to
             * accumulate, then one analysis */
            for (int pass = 0; pass < 2 && ret == RETURN_SUCCESS; pass++)
            {
                u.nacc = 0;
                for (long k = 0; k < nz; k++)
                {
                    if (wlu_to_float(img_wfs.im, k, u.fwfs) != 0 ||
                        (u.kmode == 1 && wlu_to_float(img_pha.im, k, u.fpha) != 0))
                    {
                        printf("[windlayers] ERROR: unsupported image data type\n");
                        ret = RETURN_FAILURE;
                        break;
                    }
                    if (!wlu_ingest(&u))
                    {
                        continue;
                    }
                    if (pass == 0)
                    {
                        wlu_mean_add(&u);
                    }
                    else
                    {
                        if (wlu_push(&u, 0))
                        {
                            wl_block_take(u.core, 1);
                            wl_block_process(u.core);
                        }
                        o_nframes += p_tbin;
                    }
                }
                if (pass == 0 && ret == RETURN_SUCCESS)
                {
                    wlu_mean_finish(&u);
                    if (wlu_make_core(&u) != 0)
                    {
                        ret = RETURN_FAILURE;
                        break;
                    }
                    wlu_make_outputs(&u);
                }
            }
            if (ret == RETURN_SUCCESS)
            {
                wlu_analyze(&u, processinfo, (uint64_t) nz, o_nframes);
            }
            processloopOK = 0;
        }
        else
        {
            long cnt   = (long) img_wfs.md->cnt0;
            int  fresh = (cnt != lastcnt); /* 0: woken twice for one frame */
            if (fresh && lastcnt >= 0 && cnt != lastcnt + 1)
            {
                /* frames were missed: the time series is broken, start the bin and block again */
                o_ngaps++;
                u.nacc = 0;
                if (u.core != NULL)
                {
                    wl_reset_block(u.core);
                }
            }
            lastcnt = cnt;
            if (!fresh)
            {
                /* nothing new to analyse */
            }
            else if (wlu_to_float(img_wfs.im, 0, u.fwfs) != 0 ||
                     (u.kmode == 1 && wlu_to_float(img_pha.im, 0, u.fpha) != 0))
            {
                printf("[windlayers] ERROR: unsupported image data type\n");
                ret           = RETURN_FAILURE;
                processloopOK = 0;
            }
            else
            {
                /* Poll optional live .in_pupgeom SHM stream (lazily connects & hot-reconfigures) */
                if (watch_pupgeom)
                {
                    if (u.img_pupgeom.ID == -1 && ((poll_tick % 64u) == 0u))
                    {
                        u.img_pupgeom = stream_connect(p_in_pupgeom);
                        if (u.img_pupgeom.ID != -1)
                        {
                            u.pupgeom_cnt0 = u.img_pupgeom.md->cnt0 - 1u; /* force initial check */
                        }
                    }
                    poll_tick++;
                    if (u.img_pupgeom.ID != -1 && u.img_pupgeom.md->cnt0 != u.pupgeom_cnt0)
                    {
                        double ncx[4], ncy[4], nrout[4];
                        u.pupgeom_cnt0 = u.img_pupgeom.md->cnt0;
                        if (wlu_read_pupgeom_shm(u.img_pupgeom.im, u.fw, u.fh, ncx, ncy, nrout) == 0)
                        {
                            double maxd = 0.0;
                            double rnew = 0.25 * (nrout[0] + nrout[1] + nrout[2] + nrout[3]);
                            double rold = 0.25 * (u.pup_rout[0] + u.pup_rout[1] + u.pup_rout[2] +
                                                  u.pup_rout[3]);
                            for (int q = 0; q < 4; q++)
                            {
                                double d = hypot(ncx[q] - u.pup_cx[q], ncy[q] - u.pup_cy[q]);
                                if (d > maxd) maxd = d;
                            }
                            if (!u.have_pupgeom || maxd > 0.25 || fabs(rnew - rold) > 0.5)
                            {
                                wlu_worker_stop(&u);
                                if (wlu_setup_geometry_coords(&u, ncx, ncy, nrout) == 0 &&
                                    wlu_alloc_grid(&u) == 0)
                                {
                                    free(live_cal_buf);
                                    live_cal_buf = NULL;
                                    live_cal_cap = 0u;
                                    nsub         = 0;
                                    warming      = 1;
                                    wlu_post_pupgeom(&u, processinfo);
                                    printf("[windlayers] geometry updated from SHM \"%s\": "
                                           "p0=(%.2f,%.2f) p1=(%.2f,%.2f) p2=(%.2f,%.2f) "
                                           "p3=(%.2f,%.2f) R=%.2f -> %dx%d (re-warming)\n",
                                           p_in_pupgeom, ncx[0], ncy[0], ncx[1], ncy[1], ncx[2],
                                           ncy[2], ncx[3], ncy[3], rnew, u.n, u.n);
                                    fflush(stdout);
                                }
                            }
                            else if (live_cal_buf != NULL)
                            {
                                free(live_cal_buf);
                                live_cal_buf = NULL;
                                live_cal_cap = 0u;
                            }
                        }
                    }
                }

                /* Initial live temporal-variance 4-pupil autocal before warmup */
                if (live_cal_cap > 0u && live_cal_buf != NULL)
                {
                    if ((live_cal_tick++ % live_cal_str) == 0u)
                    {
                        const size_t nfw = (size_t) u.fw * (size_t) u.fh;
                        memcpy(live_cal_buf + (size_t) live_cal_cnt * nfw, u.fwfs,
                               nfw * sizeof(float));
                        live_cal_cnt++;
                        if (live_cal_cnt >= live_cal_cap)
                        {
                            double acx[4], acy[4], arout[4];
                            if (wl_detect_pupils_cube(live_cal_buf, (uint32_t) u.fw,
                                                      (uint32_t) u.fh, live_cal_cnt, acx, acy,
                                                      arout) == 0 &&
                                wlu_setup_geometry_coords(&u, acx, acy, arout) == 0 &&
                                wlu_alloc_grid(&u) == 0)
                            {
                                printf("[windlayers] autocal (live N=%u): "
                                       "p0=(%.2f,%.2f) p1=(%.2f,%.2f) p2=(%.2f,%.2f) "
                                       "p3=(%.2f,%.2f) R=%.2f -> %dx%d\n",
                                       live_cal_cnt, acx[0], acy[0], acx[1], acy[1], acx[2],
                                       acy[2], acx[3], acy[3], arout[0], u.n, u.n);
                                fflush(stdout);
                            }
                            free(live_cal_buf);
                            live_cal_buf = NULL;
                            live_cal_cap = 0u;
                        }
                    }
                }
                else if (wlu_ingest(&u))
                {
                    if (warming)
                    {
                        wlu_mean_add(&u);
                        if (u.nmean >= nwarm)
                        {
                            wlu_mean_finish(&u);
                            if (wlu_make_core(&u) != 0)
                            {
                                ret           = RETURN_FAILURE;
                                processloopOK = 0;
                            }
                            else
                            {
                                wlu_make_outputs(&u);
                                warming = 0;
                                if (wlu_worker_start(&u) != 0)
                                {
                                    ret           = RETURN_FAILURE;
                                    processloopOK = 0;
                                }
                            }
                        }
                    }
                    else
                    {
                        if (p_reset)
                        {
                            wlu_worker_wait(&u);
                            wl_reset(u.core);
                            u.blocks_at_analysis = 0;
                            nsub                 = 0;
                            p_reset              = 0;
                        }
                        int full   = wlu_push(&u, 1);
                        o_nframes += p_tbin;
                        if (p_dbgmaps)
                        {
                            wlu_post_maps(&u, processinfo);
                        }
                        if (full)
                        {
                            /* hand the block to the worker; analyse every .tupdate seconds */
                            double hop = 0.5 * u.core->nt * u.dtbin;
                            int    ana = ((nsub + 1 - u.blocks_at_analysis) * hop >= p_tupdate);
                            if (wlu_worker_submit(&u, ana, (uint64_t) cnt, o_nframes))
                            {
                                nsub++;
                                if (ana)
                                {
                                    u.blocks_at_analysis = nsub;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    MILK_PROCINFO_END(self)

    free(live_cal_buf);
    wlu_worker_stop(&u);
    if (dcfpsptr != NULL)
    {
        fpsresync_modvar_to_fps(dcfpsptr, dcfpsbindings, dcfpsnbindings);
    }
    wlu_free(&u);
    imgid_free(&img_wfs);
    if (img_pha.ID != -1)
    {
        imgid_free(&img_pha);
    }
    return ret;
}

const MILK_RUNNABLE runnable_mlt_windlayers = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name         = "mltwindlayers",
              .cmdkey           = "windlayers",
              .description      = "estimate wind layers (speed, direction, distance) from a WFS",
              .description_long = "Finds frozen-flow turbulence layers in the pupil intensity map "
                                  "of a WFS (sum of the 4 pupil images of a pyramid WFS) and in "
                                  "its wavefront curvature, and derives each layer's distance "
                                  "from the intensity-curvature cross spectrum." },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(mlt_windlayers),
    .compute = windlayers_compute,
};

EXPORT_FPSEXEC(milk, "mlt-windlayers", runnable_mlt_windlayers);
