# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""End-to-end accuracy and integration tests for milk-mltools."""

import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

MILK_INSTALLDIR = Path(
    os.environ.get("MILK_INSTALLDIR", "/home/guyon/src/milk/_build_dev/_install")
)
MILK_CLI = MILK_INSTALLDIR / "bin" / "milk-cli"


@pytest.fixture()
def milk_env(tmp_path):
    """Return an isolated environment dictionary for headless milk-cli tests."""
    shm_dir = tmp_path / "shm"
    cache_dir = tmp_path / "calc_cache"
    tmp_dir = tmp_path / "tmp"
    shm_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MILK_INSTALLDIR"] = str(MILK_INSTALLDIR)
    env["MILK_SHM_DIR"] = str(shm_dir)
    env["MILK_CALC_CACHE"] = str(cache_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["MILK_QUIET"] = "1"
    env["PATH"] = f"{MILK_INSTALLDIR / 'bin'}:{env.get('PATH', '')}"
    return env


def run_milk(cmd: str, env: dict, check: bool = True) -> subprocess.CompletedProcess:
    """Execute a milk-cli command string with strict error checking."""
    res = subprocess.run(
        [str(MILK_CLI), "-q", "-e", "-o", "-c", cmd],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"milk-cli failed (rc={res.returncode})\nCMD: {cmd}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def parse_kv(path: Path) -> dict[str, str]:
    """Parse key=value text files produced by mltools."""
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def load_stream_cubes(directory: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Load and concatenate all FITS cubes and effective timestamps for a stream."""
    txt_files = sorted(directory.glob(f"{prefix}_*.txt"))
    assert txt_files, f"No {prefix}_*.txt files in {directory}"
    frames = []
    times = []
    for tf in txt_files:
        ff = tf.with_suffix(".fits")
        if not ff.exists():
            continue
        arr = np.loadtxt(tf, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        # Column 3 is t_log, column 4 is t_acq; prefer t_acq if non-zero.
        t_eff = np.where(arr[:, 4] > 0.0, arr[:, 4], arr[:, 3])
        with fits.open(ff) as hdul:
            data = hdul[0].data.astype(np.float64)  # (N, ny, nx) in astropy
        if data.ndim == 2:
            data = data[None, :, :]
        frames.append(data)
        times.append(t_eff)
    cube = np.concatenate(frames, axis=0)
    ts = np.concatenate(times, axis=0)
    order = np.argsort(ts)
    return cube[order], ts[order]


def write_synthetic_cube(
    directory: Path, prefix: str, cube: np.ndarray, t_sec: np.ndarray, fps: float
) -> None:
    """Write a (N, ny, nx) cube + 7-column logshmim ASCII .txt file."""
    directory.mkdir(parents=True, exist_ok=True)
    epoch_ns = 1767225600 * 1_000_000_000 + 43200 * 1_000_000_000  # 2026-01-01 12:00:00
    t0_ns = epoch_ns + int(round(t_sec[0] * 1e9))
    sec_tot = t0_ns // 1_000_000_000
    nsec = t0_ns % 1_000_000_000
    hh = (sec_tot % 86400) // 3600
    mm = (sec_tot % 3600) // 60
    ss = sec_tot % 60
    stem = f"{prefix}_{hh:02d}:{mm:02d}:{ss:02d}.{nsec:09d}"

    fits.writeto(directory / f"{stem}.fits", cube.astype(np.float32), overwrite=True)
    lines = []
    for i in range(len(t_sec)):
        ti_ns = epoch_ns + int(round(t_sec[i] * 1e9))
        s = ti_ns / 1e9
        t_log = s + 0.0001
        lines.append(f"{i} {i} 0 {t_log:.9f} {s:.9f} {i} 0\n")
    (directory / f"{stem}.txt").write_text("".join(lines))


def subspace_cosines(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute column-wise max correlation / principal cosines between mode matrices (P, k)."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    return np.linalg.svd(Qa.T @ Qb, compute_uv=False)


def test_tlm_io_edge_cases(tmp_path, milk_env):
    """Verify tlmindex, tlmload, tlmsave, orphans, drops, acq=0 fallback, mask/ROI/bin, >63 path."""
    # Deep (>75 chars) path to exercise __mlt_short_path
    deep_dir = tmp_path / ("very_long_directory_name_" * 3) / "synth"
    assert len(str(deep_dir)) > 75

    run_milk(
        f"mlt.tlmsynth '{deep_dir}' 1200 1000.0 1000.0 12 10 3 0.0 0.8 0.5 0.7 0.1 500 3 1",
        milk_env,
    )

    # Inject 1 orphan .txt and 1 orphan .fits for streamA
    (deep_dir / "streamA_23:59:58.000000000.txt").write_text("0 0 0 1767311998.0 0 0 0\n")
    fits.writeto(
        deep_dir / "streamA_23:59:59.000000000.fits",
        np.zeros((2, 10, 12), dtype=np.float32),
        overwrite=True,
    )

    rep_a = tmp_path / "report_a.txt"
    rep_b = tmp_path / "report_b.txt"
    run_milk(f"mlt.tlmcheck '{deep_dir}' streamA '' '' '{rep_a}'", milk_env)
    kva = parse_kv(rep_a)
    assert int(kva["ncubes_a"]) == 3
    assert int(kva["nframes_a"]) == 1200
    assert int(kva["ndropped_a"]) == 3
    assert int(kva["norphan_txt_a"]) == 1
    assert int(kva["norphan_fits_a"]) == 1
    assert int(kva["has_acq_a"]) == 1
    assert abs(float(kva["fps_a"]) - 1000.0) < 1.0

    # Stream B has acq_zero=1 -> has_acq == 0 fallback to t_log, plus two-stream overlap check
    run_milk(f"mlt.tlmcheck '{deep_dir}' streamA '{deep_dir}' streamB '{rep_b}'", milk_env)
    kvb = parse_kv(rep_b)
    assert int(kvb["has_acq_b"]) == 0
    assert int(kvb["nframes_b"]) >= 1200
    assert float(kvb["overlap_sec"]) > 1.0

    # Also verify mlt.pca shortens >75-char input and output paths automatically via __mlt_short_path
    deep_pca = deep_dir / "pca_long_path"
    run_milk(f"mlt.pca '{deep_dir}' streamA '{deep_pca}' 2 cov", milk_env)
    assert (deep_pca / "modes.fits").is_file()

    # Test ROI + bin + 2D mask via raw C tlmload -> tlmsave -> tlmload round-trip (< 63-char paths)
    with tempfile.TemporaryDirectory(prefix="mlt_") as short_tmp:
        sp = Path(short_tmp)
        s_in = sp / "in"
        s_in.symlink_to(deep_dir)
        mask = np.zeros((5, 6), dtype=np.float32)  # matches ROI 0:11,0:9 binned 2x2 => 6x5!
        mask[1:4, 1:5] = 1.0
        mask_fits = sp / "mask.fits"
        fits.writeto(mask_fits, mask, overwrite=True)

        rt_dir = sp / "rt"
        run_milk(
            f"mlt.tlmload .dir='{s_in}' .stream=streamA .out=@L:sub "
            f".roi=0:11,0:9 .bin=2 .mask='{mask_fits}' .maxframes=200; "
            f"mlt.tlmsave sub sub_t '{rt_dir}' rtA; "
            f"@calc -v p0,n0,ep0 's.sub.xsize; s.sub.ysize; s.sub.kw.MLTEPOCH'; "
            f"echo \"SHAPE=$p0,$n0,$ep0\"",
            milk_env,
        )
        res_check = run_milk(
            f"mlt.tlmload .dir='{rt_dir}' .stream=rtA .out=@L:rt; "
            f"@calc -v p1,n1 's.rt.xsize; s.rt.ysize'; echo \"RT=$p1,$n1\"",
            milk_env,
        )
        assert "RT=12,200" in res_check.stdout

        # Compare pixel + timestamp round-trip
        rt_cube, rt_ts = load_stream_cubes(rt_dir, "rtA")
        raw_cube, raw_ts = load_stream_cubes(deep_dir, "streamA")
        assert rt_cube.shape == (200, 1, 12)
        cropped = raw_cube[:200, 0:10, 0:12]
        binned = cropped.reshape(200, 5, 2, 6, 2).mean(axis=(2, 4))
        expected_vec = binned[:, mask > 0.5]
        np.testing.assert_allclose(rt_cube[:, 0, :], expected_vec, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(rt_ts, raw_ts[:200], rtol=0.0, atol=1e-8)


def test_pca_all_solvers_and_proj(tmp_path, milk_env):
    """Compare mlt.pca (cov, gram, rsvd) + mlt.pcaproj against numpy.linalg.svd."""
    sdir = tmp_path / "synth_pca"
    run_milk(
        f"mlt.tlmsynth '{sdir}' 800 1000.0 1000.0 16 16 4 0.0 0.85 0.6 0.8 0.12 400 0 0",
        milk_env,
    )
    cube, _ = load_stream_cubes(sdir, "streamA")
    X = cube.reshape(cube.shape[0], -1).T  # (P, N) with astropy order flattened (y*nx+x)
    # Note: in milk column-major, (x, y) linearized index is y*nx + x, identical to C (y, x)!
    mu_np = X.mean(axis=1, keepdims=True)
    Xc = X - mu_np
    U_np, s_np, _ = np.linalg.svd(Xc, full_matrices=False)
    eig_np = (s_np**2) / (X.shape[1] - 1)

    for method, maxf in [("cov", 800), ("rsvd", 800), ("gram", 120)]:
        outdir = tmp_path / f"pca_{method}"
        run_milk(
            f"mlt.pca '{sdir}' streamA '{outdir}' 4 {method} 1 '' '' {maxf}",
            milk_env,
        )
        with fits.open(outdir / "modes.fits") as hm:
            modes = hm[0].data.reshape(4, -1).T  # (P, 4)
        with fits.open(outdir / "mean.fits") as hm:
            mean_mlt = hm[0].data.reshape(-1)
        eig_tbl = np.loadtxt(outdir / "eigval.txt", comments="#")
        eig_mlt = eig_tbl[:, 1]

        if maxf == 800:
            np.testing.assert_allclose(mean_mlt, mu_np[:, 0], rtol=1e-4, atol=1e-4)
            # Compare against numpy SVD mode-by-mode
            for m in range(4):
                cos_m = abs(np.dot(modes[:, m], U_np[:, m]))
                assert cos_m > 0.99, f"{method} mode {m} cosine={cos_m}"
            np.testing.assert_allclose(eig_mlt, eig_np[:4], rtol=2e-2, atol=1e-5)
        else:
            X_sub = X[:, :120]
            Xc_sub = X_sub - X_sub.mean(axis=1, keepdims=True)
            U_sub, s_sub, _ = np.linalg.svd(Xc_sub, full_matrices=False)
            eig_sub = (s_sub**2) / (120 - 1)
            for m in range(4):
                cos_m = abs(np.dot(modes[:, m], U_sub[:, m]))
                assert cos_m > 0.99, f"gram mode {m} cosine={cos_m}"
            np.testing.assert_allclose(eig_mlt, eig_sub[:4], rtol=1e-2, atol=1e-5)

        if method == "cov":
            proj_dir = tmp_path / "proj"
            run_milk(
                f"mlt.pcaproj '{sdir}' streamA '{outdir}/modes.fits' '{outdir}/mean.fits' '{proj_dir}'",
                milk_env,
            )
            c_mlt, _ = load_stream_cubes(proj_dir, "coeffs")
            c_mlt = c_mlt[:, 0, :]  # (N, 4)
            c_ref = (modes.T @ Xc).T
            np.testing.assert_allclose(c_mlt, c_ref, rtol=1e-3, atol=1e-3)


def test_latency_subframe_and_unequal_fps(tmp_path, milk_env):
    """Verify continuous sub-frame lag estimation on equal and unequal frame rates."""
    # Case A: 1000 Hz vs 1000 Hz with +2.35 ms lag and strong AR(1)=0.90 temporal color
    d_eq = tmp_path / "lat_eq"
    out_eq = tmp_path / "lat_eq_out"
    run_milk(
        f"mlt.tlmsynth '{d_eq}' 3000 1000.0 1000.0 12 12 4 0.00235 0.90 0.65 0.90 0.12 1500 0 0",
        milk_env,
    )
    run_milk(
        f"mlt.latency '{d_eq}' streamA '{d_eq}' streamB '{out_eq}' 30.0 2.0 0.05 4 8 4",
        milk_env,
    )
    kv_eq = parse_kv(out_eq / "latency_summary.txt")
    tau_eq = float(kv_eq["tau_ms"])
    assert abs(tau_eq - 2.35) < 0.12, f"Expected ~+2.35 ms, got {tau_eq}"
    assert float(kv_eq["peak_corr"]) > 0.25

    # Case B: Unequal rate 1000 Hz vs 500 Hz with negative lag -3.70 ms, via OS wrapper script!
    d_un = tmp_path / "lat_un"
    out_un = tmp_path / "lat_un_out"
    run_milk(
        f"mlt.tlmsynth '{d_un}' 3000 1000.0 500.0 12 12 4 -0.00370 0.90 0.65 0.85 0.12 1500 0 0",
        milk_env,
    )
    wrapper = MILK_INSTALLDIR / "bin" / "milk-mlt-latency"
    res = subprocess.run(
        [
            str(wrapper),
            str(d_un),
            "streamA",
            str(d_un),
            "streamB",
            str(out_un),
            "30.0",
            "2.0",
            "0.05",
            "4",
            "8",
            "4",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    kv_un = parse_kv(out_un / "latency_summary.txt")
    tau_un = float(kv_un["tau_ms"])
    assert abs(tau_un - (-3.70)) < 0.20, f"Expected ~-3.70 ms, got {tau_un}"


def test_cca_heldout_cv(tmp_path, milk_env):
    """Verify mlt.cca with lag=auto recovers injected canonical correlations on held-out test set."""
    sdir = tmp_path / "synth_cca"
    cdir = tmp_path / "cca_out"
    run_milk(
        f"mlt.tlmsynth '{sdir}' 3500 1000.0 1000.0 12 12 4 0.00235 0.90 0.65 0.82 0.10 1750 0 0",
        milk_env,
    )
    run_milk(
        f"mlt.cca '{sdir}' streamA '{sdir}' streamB '{cdir}' 4 12 12 1e-3 1e-3 auto 0.7",
        milk_env,
    )
    kv = parse_kv(cdir / "cca_summary.txt")
    assert abs(float(kv["lag_sec"]) * 1000.0 - 2.35) < 0.15

    rho_tbl = np.loadtxt(cdir / "cca_rho.txt", comments="#")
    rho_test = rho_tbl[:, 2]
    assert abs(rho_test[0] - 0.90) < 0.07, f"rho_test[0]={rho_test[0]}"
    assert abs(rho_test[1] - 0.65) < 0.09, f"rho_test[1]={rho_test[1]}"
    assert rho_test[2] < 0.20, f"noise mode rho_test[2]={rho_test[2]} too high"
    assert rho_test[3] < 0.20, f"noise mode rho_test[3]={rho_test[3]} too high"

    # Check forward spatial loading patterns against ground truth correlated subspace
    with fits.open(sdir / "truth_modesA.fits") as ha, fits.open(cdir / "cca_A_patterns.fits") as hc:
        true_a = ha[0].data[:2].reshape(2, -1).T
        est_a = hc[0].data[:2].reshape(2, -1).T
    cos_sub = subspace_cosines(true_a, est_a)
    assert np.min(cos_sub) > 0.90, f"CCA pattern subspace cosines={cos_sub}"

    u_var, _ = load_stream_cubes(cdir, "cca_U")
    v_var, _ = load_stream_cubes(cdir, "cca_V")
    assert u_var.shape[0] > 3000 and u_var.shape[2] == 4
    c0 = np.corrcoef(u_var[:, 0, 0], v_var[:, 0, 0])[0, 1]
    assert c0 > 0.80


def test_psd_and_coherence(tmp_path, milk_env):
    """Verify Welch PSD tone recovery and two-stream magnitude-squared coherence."""
    rng = np.random.default_rng(123)
    n = 2048
    fps = 1000.0
    t = np.arange(n, dtype=np.float64) / fps
    f_tone = 73.0
    tone = 2.5 * np.sin(2.0 * np.pi * f_tone * t)
    cube_a = tone[:, None, None] * np.ones((1, 4, 4)) + 0.15 * rng.normal(size=(n, 4, 4))
    cube_b = tone[:, None, None] * np.ones((1, 4, 4)) + 0.15 * rng.normal(size=(n, 4, 4))

    sdir = tmp_path / "synth_psd"
    pdir = tmp_path / "psd_out"
    write_synthetic_cube(sdir, "sigA", cube_a, t, fps)
    write_synthetic_cube(sdir, "sigB", cube_b, t, fps)

    run_milk(
        f"mlt.psd '{sdir}' sigA '{pdir}' 512 0.5 '{sdir}' sigB 0.0",
        milk_env,
    )
    tbl = np.loadtxt(pdir / "psd_mean.txt", comments="#")
    freqs = tbl[:, 0]
    psd = tbl[:, 1]
    coh = tbl[:, 2]

    ipk = int(np.argmax(psd))
    df = fps / 512.0
    assert abs(freqs[ipk] - f_tone) <= df + 0.5, f"Peak freq {freqs[ipk]} != {f_tone}"
    assert coh[ipk] > 0.85, f"Coherence at tone bin = {coh[ipk]}"



def test_aoopt_modal_psd_and_gain_optimizer(tmp_path, milk_env):
    """Verify mlt.aoopt / milk-mlt-aoopt recovers selfRM optical gains, vibration peak, & optimal gains."""
    rng = np.random.default_rng(2026)
    n = 4096
    fs = 2000.0
    nmodes = 4
    og_true = np.array([0.65, 0.75, 0.80, 0.85], dtype=np.float32)
    g_curr = np.array([0.06, 0.72, 0.45, 0.45], dtype=np.float32)
    alpha = 0.98

    t = np.arange(n, dtype=np.float64) / fs
    turb = np.zeros((n, nmodes), dtype=np.float64)
    # Mode 0: strong AR(1) turbulence + 62.5 Hz vibration
    e0 = rng.normal(0.0, 0.12, size=n)
    for k in range(1, n):
        turb[k, 0] = 0.992 * turb[k - 1, 0] + e0[k]
    turb[:, 0] += 0.35 * np.sin(2.0 * np.pi * 62.5 * t)
    # Mode 1: moderate AR(1) turbulence (over-gained at g=0.72)
    e1 = rng.normal(0.0, 0.08, size=n)
    for k in range(1, n):
        turb[k, 1] = 0.985 * turb[k - 1, 1] + e1[k]
    # Modes 2, 3: negligible turbulence, pure WFS noise -> optimal gain ~ 0

    noise = np.column_stack(
        [
            rng.normal(0.0, 0.015, size=n),
            rng.normal(0.0, 0.015, size=n),
            rng.normal(0.0, 0.25, size=n),
            rng.normal(0.0, 0.25, size=n),
        ]
    )

    m_wfs = np.zeros((n, nmodes), dtype=np.float32)
    m_dm = np.zeros((n, nmodes), dtype=np.float32)
    for k in range(2, n):
        res_sky = turb[k] + m_dm[k - 2]
        m_wfs[k] = (og_true * res_sky + noise[k]).astype(np.float32)
        m_dm[k] = (alpha * m_dm[k - 1] - g_curr * m_wfs[k]).astype(np.float32)

    sdir = tmp_path / "aoopt_tlm"
    odir = tmp_path / "aoopt_out"
    write_synthetic_cube(sdir, "aol2_modevalWFS", m_wfs[:, None, :], t, fs)
    write_synthetic_cube(sdir, "aol2_modevalDM", m_dm[:, None, :], t, fs)

    fits.writeto(sdir / "mgain.fits", g_curr[None, :], overwrite=True)
    srm_cal = np.zeros((6, nmodes, nmodes), dtype=np.float32)
    srm_sky = np.zeros((6, nmodes, nmodes), dtype=np.float32)
    for m in range(nmodes):
        srm_cal[3, m, m] = 1.0
        srm_sky[3, m, m] = og_true[m]
    fits.writeto(sdir / "selfRM_cal.fits", srm_cal, overwrite=True)
    fits.writeto(sdir / "selfRM_sky.fits", srm_sky, overwrite=True)

    wrapper = MILK_INSTALLDIR / "bin" / "milk-mlt-aoopt"
    res = subprocess.run(
        [
            str(wrapper),
            str(sdir),
            str(odir),
            "2",
            str(fs),
            "2.0",
            "0.35",
            str(alpha),
            str(sdir / "mgain.fits"),
            "",
            str(sdir / "selfRM_cal.fits"),
            str(sdir / "selfRM_sky.fits"),
            "0",
            "512",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr

    kv = parse_kv(odir / "aoopt_summary.txt")
    assert int(kv["nmodes"]) == nmodes
    assert abs(float(kv["dom_vib_hz"]) - 62.5) <= (fs / 512.0) + 0.5
    assert float(kv["var_red_pct"]) > 15.0

    og_est = fits.getdata(odir / "ogain_est.fits").ravel()
    np.testing.assert_allclose(og_est, og_true, atol=1e-3)

    g_opt = fits.getdata(odir / "opt_mgain.fits").ravel()
    assert g_opt[0] > 0.18, f"Under-gained mode 0 should increase gain: {g_opt}"
    assert g_opt[1] < 0.65 and g_opt[1] < g_curr[1], (
        f"Over-gained mode 1 should reduce gain to stability margin: {g_opt}"
    )
    assert g_opt[2] < 0.08 and g_opt[3] < 0.08, f"Noise modes should suppress gain: {g_opt}"


def test_psfrecon_strehl_and_profile(tmp_path, milk_env):
    """Verify mlt.psfrecon / milk-mlt-psfrecon matches exact polychromatic MFT PSF."""
    rng = np.random.default_rng(99)
    nwf = 64
    ncam = 64
    nmodes = 3
    nt = 240
    lam0 = 1.65
    pixscale_ld = 2.5

    yy, xx = np.indices((nwf, nwf), dtype=np.float32)
    ctr = 0.5 * (nwf - 1.0)
    rr = np.hypot(xx - ctr, yy - ctr) / (0.5 * 0.9375 * nwf)
    pup = ((rr <= 1.0) & (rr >= 0.30)).astype(np.float32)

    # Define 3 smooth modes directly on the [nwf x nwf] pupil grid (opd_scale = 2.0)
    ux = (xx - ctr) / (0.5 * 0.9375 * nwf)
    uy = (yy - ctr) / (0.5 * 0.9375 * nwf)
    modes = np.stack(
        [
            0.5 * ux * pup,
            0.5 * uy * pup,
            0.5 * (2.0 * rr * rr - 1.0) * pup,
        ],
        axis=0,
    ).astype(np.float32)  # FITS (nmodes, nwf, nwf) -> NAXIS1=nwf, NAXIS2=nwf, NAXIS3=nmodes

    og = np.array([0.70, 0.70, 0.80], dtype=np.float32)
    true_coeff = rng.normal(0.0, [0.18, 0.15, 0.22], size=(nt, nmodes)).astype(np.float32)
    meas_mval = (true_coeff * og[None, :]).astype(np.float32)

    # Reference monochromatic MFT PSF in Python
    dpix = 0.9375 * nwf
    f0 = float(ncam // 2)
    eta = (np.arange(ncam, dtype=np.float64) - f0) / pixscale_ld
    yt = (np.arange(nwf, dtype=np.float64) - ctr) / dpix
    nrm = 1.0 / np.sqrt(np.sum(pup))
    U = nrm * np.exp(-2j * np.pi * np.outer(eta, yt))
    V = nrm * np.exp(-2j * np.pi * np.outer(yt, eta))

    psf_true = np.zeros((ncam, ncam), dtype=np.float64)
    for k in range(nt):
        opd = 2.0 * (
            true_coeff[k, 0] * modes[0]
            + true_coeff[k, 1] * modes[1]
            + true_coeff[k, 2] * modes[2]
        )
        epup = pup * np.exp(1j * (2.0 * np.pi / lam0) * opd)
        efoc = U @ epup @ V
        psf_true += np.abs(efoc) ** 2 / nt

    sdir = tmp_path / "psfr_in"
    odir = tmp_path / "psfr_out"
    t = np.arange(nt, dtype=np.float64) / 1000.0
    write_synthetic_cube(sdir, "aol2_modevalWFS", meas_mval[:, None, :], t, 1000.0)
    fits.writeto(sdir / "CMmodesDM.fits", modes, overwrite=True)
    fits.writeto(sdir / "pup.fits", pup, overwrite=True)
    fits.writeto(sdir / "ogain.fits", og[None, :], overwrite=True)
    fits.writeto(sdir / "psf_ref.fits", psf_true.astype(np.float32), overwrite=True)

    wrapper = MILK_INSTALLDIR / "bin" / "milk-mlt-psfrecon"
    res = subprocess.run(
        [
            str(wrapper),
            str(sdir),
            str(sdir / "CMmodesDM.fits"),
            str(odir),
            "aol2_modevalWFS",
            "short_exp",
            str(lam0),
            "0.0",
            "1",
            str(pixscale_ld),
            str(nwf),
            str(ncam),
            "8.2",
            "0.9375",
            "0.30",
            "0.9375",
            "0.15",
            "2.0",
            "0.0",
            str(sdir / "pup.fits"),
            "",
            str(sdir / "ogain.fits"),
            str(sdir / "psf_ref.fits"),
            "1",
            "0",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr

    kv = parse_kv(odir / "psfrecon_summary.txt")
    assert float(kv["sr_abs_err"]) < 0.008, f"Strehl error too large: {kv}"
    assert float(kv["corr_2d"]) > 0.999, f"2D correlation too low: {kv}"


def test_arfit_firfilt_and_expint_sync(milk_env):
    """Verify mlt_arfit + mlt_firfilt match numpy and mlt.tlmsync expint integrates ZOH exact."""
    rng = np.random.default_rng(123)
    n, k = 1500, 6
    x = np.zeros((n, k), dtype=np.float64)
    for t in range(2, n):
        x[t] = 1.15 * x[t - 1] - 0.30 * x[t - 2] + rng.normal(0.0, 0.25, size=k)
    y = 0.7 * x + rng.normal(0.0, 0.05, size=(n, k))

    # MILK FPS string parameters are capped at 63 chars; keep paths short under /tmp.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="m_") as short_dir:
        base = Path(short_dir)
        f_x = base / "x.fits"
        f_y = base / "y.fits"
        f_taps = base / "h.fits"
        f_xw = base / "xw.fits"
        f_yw = base / "yw.fits"
        fits.writeto(f_x, x.astype(np.float32), overwrite=True)
        fits.writeto(f_y, y.astype(np.float32), overwrite=True)

        run_milk(
            f'iofits.loadfits "{f_x}" _tx 2; '
            f'iofits.loadfits "{f_y}" _ty 2; '
            '@calc "_h = mlt_arfit(_tx, order=4, ridge=1e-4, normch=1); '
            '_xw = mlt_firfilt(_tx, _h, demean=1); '
            '_yw = mlt_firfilt(_ty, _h, demean=1);"; '
            f'iofits.saveFITS _h "{f_taps}"; '
            f'iofits.saveFITS _xw "{f_xw}"; '
            f'iofits.saveFITS _yw "{f_yw}"',
            milk_env,
        )
        taps = fits.getdata(f_taps).astype(np.float64).ravel()
        xw = fits.getdata(f_xw).astype(np.float64)
        yw = fits.getdata(f_yw).astype(np.float64)
        assert taps.shape == (5,)
        assert abs(taps[0] - 1.0) < 1e-6
        assert np.all(xw[:4] == 0.0)
        # Linear relation y = 0.7 x + noise must survive shared FIR filtering without bias
        slope = np.sum(xw[4:] * yw[4:]) / np.sum(xw[4:] ** 2)
        assert abs(slope - 0.7) < 0.015, f"Shared FIR slope distorted: {slope}"
        # Output should be strongly whitened (lag-1 autocorr << raw ~0.92)
        ac1_raw = np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1]
        ac1_w = np.corrcoef(xw[5:, 0], xw[4:-1, 0])[0, 1]
        assert ac1_raw > 0.85 and abs(ac1_w) < 0.08, f"ac1_raw={ac1_raw}, ac1_w={ac1_w}"

        # Verify expint piecewise-constant ZOH integration on a step change at t = 0.005 s
        sdir = base / "ei"
        t_b = np.arange(20, dtype=np.float64) * 0.001  # 1 kHz ZOH source
        vals_b = np.zeros((20, 1, 2), dtype=np.float32)
        vals_b[5:, 0, 0] = 1.0  # step from 0 -> 1 at t = 0.005 s
        vals_b[5:, 0, 1] = 2.0
        t_a = np.arange(10, dtype=np.float64) * 0.002 + 0.0005  # 500 Hz ref, dt=2ms
        vals_a = np.zeros((10, 1, 2), dtype=np.float32)
        write_synthetic_cube(sdir, "refA", vals_a, t_a, 500.0)
        write_synthetic_cube(sdir, "srcB", vals_b, t_b, 1000.0)
        f_sync = base / "so.fits"
        run_milk(
            f'mlt.tlmload .dir="{sdir}" .stream=refA .out=@L:_ra .packed=1; '
            f'mlt.tlmload .dir="{sdir}" .stream=srcB .out=@L:_sb .packed=1; '
            'mlt.tlmsync _ra_t _sb _sb_t @L:_so .lag=0.0 .mode=expint .texp=0.002; '
            f'iofits.saveFITS _so "{f_sync}"',
            milk_env,
        )
        so = fits.getdata(f_sync).astype(np.float64)
        # At frame i=2, t_a=0.0045 s -> window [0.0035, 0.0055]: 1.5ms of 0 + 0.5ms of 1 -> 0.25!
        assert abs(so[2, 0] - 0.25) < 1e-4, f"Expected 0.25, got {so[2, 0]}"
        assert abs(so[2, 1] - 0.50) < 1e-4, f"Expected 0.50, got {so[2, 1]}"


def test_sysid_and_calib2wfs1dm_closed_loop_recovery(tmp_path, milk_env):
    """Verify mlt.sysid & mlt.calib2wfs1dm recover Mab, Mdb, b0, and virtual Mda_virt."""
    rng = np.random.default_rng(77)
    n = 3000
    dA, dB, dD = 8, 6, 6
    # True optical matrices: invertible-ish Mab (6x8), near-diagonal Mdb (6x6), static b0
    Q_ab, _ = np.linalg.qr(rng.normal(size=(dA, dB)))
    Mab_true = 0.85 * Q_ab.T  # (6 x 8)
    og_true = np.array([0.82, 0.78, 0.74, 0.70, 0.68, 0.65], dtype=np.float64)
    Mdb_true = np.diag(og_true) + 0.03 * rng.normal(size=(dB, dD))
    b0_true = np.array([0.04, -0.03, 0.02, -0.015, 0.01, -0.02], dtype=np.float64)

    # Simulate strongly autocorrelated turbulence A and closed-loop feedback D(t) with 2-frame lag
    # B(t) = Mab * A(t) + Mdb * D(t - 2) + b0 + eps_B(t)
    # D(t) = 0.97 * D(t - 1) - 0.35 * B(t) + dither(t)
    A = np.zeros((n, dA), dtype=np.float64)
    B = np.zeros((n, dB), dtype=np.float64)
    D = np.zeros((n, dD), dtype=np.float64)
    for t in range(2, n):
        A[t] = 0.96 * A[t - 1] + rng.normal(0.0, 0.12, size=dA)
        B[t] = (
            A[t] @ Mab_true.T
            + D[t - 2] @ Mdb_true.T
            + b0_true
            + rng.normal(0.0, 0.015, size=dB)
        )
        D[t] = 0.97 * D[t - 1] - 0.35 * (B[t] - b0_true) + rng.normal(0.0, 0.01, size=dD)

    # Save telemetry cubes at 1000 Hz (A, B, D)
    sdir = tmp_path / "sysid_tlm"
    odir = tmp_path / "sysid_out"
    t_sec = np.arange(n, dtype=np.float64) / 1000.0
    write_synthetic_cube(sdir, "wfsA", A[:, None, :].astype(np.float32), t_sec, 1000.0)
    write_synthetic_cube(sdir, "wfsB", B[:, None, :].astype(np.float32), t_sec, 1000.0)
    write_synthetic_cube(sdir, "dmD", D[:, None, :].astype(np.float32), t_sec, 1000.0)

    wrapper = MILK_INSTALLDIR / "bin" / "milk-mlt-calib2wfs1dm"
    res = subprocess.run(
        [
            str(wrapper),
            str(sdir),
            str(odir),
            "wfsA",
            "wfsB",
            "dmD",
            str(dA),
            str(dB),
            str(dD),
            "0.0",
            "auto",
            "4",
            "0.01",
            "0.70",
            ".method=whiten",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"

    kv = parse_kv(odir / "sysid_summary.txt")
    # Auto lag scan must find exact 2.0-frame causal plant delay
    assert abs(float(kv["lag_db_fr"]) - 2.0) <= 0.51, f"Wrong lag_db_fr: {kv}"
    # AR whitening must dramatically increase conditional excitation eta_D
    assert float(kv["eta_d_white"]) > float(kv["eta_d_raw"]) * 2.0, f"Whitening did not boost eta_D: {kv}"
    assert float(kv["r2_b_w_med"]) > 0.90, f"Low whitened test R2: {kv}"
    assert float(kv["r2_ol_raw_med"]) > 0.95, f"Low OL test R2: {kv}"

    Mab_est = fits.getdata(odir / "Mab.fits").astype(np.float64)
    Mdb_est = fits.getdata(odir / "Mdb.fits").astype(np.float64)
    Mda_virt = fits.getdata(odir / "Mda_virt.fits").astype(np.float64)
    b0_est = fits.getdata(odir / "b0.fits").astype(np.float64).ravel()

    err_mdb = np.linalg.norm(Mdb_est - Mdb_true) / np.linalg.norm(Mdb_true)
    err_mab = np.linalg.norm(Mab_est - Mab_true) / np.linalg.norm(Mab_true)
    err_b0 = np.linalg.norm(b0_est - b0_true) / np.linalg.norm(b0_true)
    err_cross = np.linalg.norm(Mab_est @ Mda_virt - Mdb_est) / np.linalg.norm(Mdb_est)
    assert err_mdb < 0.05, f"Mdb relative error too large: {err_mdb:.4f}"
    assert err_mab < 0.05, f"Mab relative error too large: {err_mab:.4f}"
    assert err_b0 < 0.15, f"b0 relative error too large: {err_b0:.4f}"
    assert err_cross < 0.12, f"Algebraic cross-check Mab*Mda_virt vs Mdb failed: {err_cross:.4f}"


def test_sysid_ivdiff_multirate_skew_and_dm_kernel(tmp_path, milk_env):
    """Verify default ivdiff 2SLS on aligned/250us-skewed multi-rate streams, H_mimo & gate."""
    rng = np.random.default_rng(2026)
    fs_b = 2000.0
    per_b = 1.0 / fs_b
    per_a = 2.0 * per_b
    n_b = 10000
    dA, dB = 18, 12

    # True 12-mode optical gain profile & Stage-1->Stage-2 projection (full column rank)
    g_true = np.linspace(0.86, 0.64, dB)
    Q, _ = np.linalg.qr(rng.normal(size=(dA, dB)))
    M_geom = Q  # (dA, dB), so A = phi_in = M_geom @ phi_2 + orth + WFS_A noise
    # Underdamped multi-tap 3D MIMO DM2 impulse kernel (6 taps, ringing + 15% cross-talk)
    L_k = 6
    H_mimo = np.zeros((L_k, dB, dB), dtype=np.float64)
    # Causal: H[0]=0, H[1]=0, H[2]=0.75, H[3]=0.55, H[4]=-0.40, H[5]=0.10 (sum=1.0)
    diag_taps = np.array([0.0, 0.0, 0.75, 0.55, -0.40, 0.10])
    for l in range(L_k):
        H_mimo[l] = np.diag(np.full(dB, diag_taps[l]))
    for m in range(dB - 1):
        H_mimo[2, m, m + 1] += 0.16
        H_mimo[3, m, m + 1] -= 0.16
        H_mimo[2, m + 1, m] += 0.12
        H_mimo[3, m + 1, m] -= 0.12

    # Simulate 2-stage loop at 2 kHz fine rate (Stage-1 closes at 1 kHz with WFS-A noise!)
    phi_atm = np.zeros((n_b, dA), dtype=np.float64)
    for t in range(1, n_b):
        phi_atm[t] = 0.985 * phi_atm[t - 1] + rng.normal(0.0, 0.10, size=dA)

    dm1 = np.zeros((n_b, dA), dtype=np.float64)
    A_fine = np.zeros((n_b, dA), dtype=np.float64)
    A_meas_all = np.zeros((n_b // 2, dA), dtype=np.float64)
    B_arr = np.zeros((n_b, dB), dtype=np.float64)
    D_arr = np.zeros((n_b, dB), dtype=np.float64)
    dm1_cmd = np.zeros(dA, dtype=np.float64)
    for t in range(L_k, n_b):
        # Stage-1 updates every 2 B-frames (1 kHz) with WFS-A noise fed onto DM1
        dm1[t] = dm1_cmd
        post_dm1 = phi_atm[t] + dm1[t]
        A_fine[t] = post_dm1
        if (t % 2) == 1:
            a_meas = 0.5 * (A_fine[t - 1] + A_fine[t]) + rng.normal(0.0, 0.09, size=dA)
            A_meas_all[t // 2] = a_meas
            dm1_cmd = 0.98 * dm1_cmd - 0.35 * a_meas
        # Stage-2 sees M_geom^T @ post_dm1 + g_true * (H_mimo * D)[t]
        d_eff = np.zeros(dB, dtype=np.float64)
        for l in range(1, L_k):
            d_eff += H_mimo[l] @ D_arr[t - l]
        B_arr[t] = g_true * (post_dm1 @ M_geom + d_eff) + rng.normal(0.0, 0.015, size=dB)
        D_arr[t] = 0.98 * D_arr[t - 1] - 0.35 * B_arr[t]

    # Drop warmup (first 200 B-frames = 100 A-frames)
    sl_b = slice(200, n_b)
    B_sci = B_arr[sl_b]
    D_sci = D_arr[sl_b]
    A_sci = A_meas_all[100 : n_b // 2]
    n_a = len(A_sci)

    t_b = (np.arange(len(B_sci), dtype=np.float64) + 1.0) * per_b
    t_d = t_b + 0.00005  # DM written right after B
    # Deliberately test +0.10 ms Stage-1 lead (would trigger the old searchsorted-1 bug!)
    t_a = (np.arange(n_a, dtype=np.float64) + 1.0) * per_a - 0.00010

    sdir = tmp_path / "iv_tlm"
    write_synthetic_cube(sdir, "wfsA", A_sci[:, None, :].astype(np.float32), t_a, 1000.0)
    write_synthetic_cube(sdir, "wfsB", B_sci[:, None, :].astype(np.float32), t_b, 2000.0)
    write_synthetic_cube(sdir, "dmD", D_sci[:, None, :].astype(np.float32), t_d, 2000.0)

    kpath = tmp_path / "H_mimo.fits"
    fits.writeto(kpath, H_mimo.astype(np.float32), overwrite=True)

    wrapper = MILK_INSTALLDIR / "bin" / "milk-mlt-calib2wfs1dm"
    odir_k = tmp_path / "iv_out_kern"
    res = subprocess.run(
        [
            str(wrapper),
            str(sdir),
            str(odir_k),
            "wfsA",
            "wfsB",
            "dmD",
            str(dA),
            str(dB),
            str(dB),
            f".dm_kernel={kpath}",
            f".per_a_s={per_a}",
            f".per_b_s={per_b}",
            ".n_boot=100",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    kv = parse_kv(odir_k / "sysid_summary.txt")
    assert kv["method"] == "ivdiff"
    assert int(kv["used_dm_kernel"]) == 1
    assert int(kv["b_per_win"]) == 2 and int(kv["a_cut"]) == 0 and int(kv["lag0_used"]) == 2
    assert int(kv["usable_ok"]) == 1 and float(kv["usable_med"]) > 0.15

    g_est = fits.getdata(odir_k / "mdb_diag.fits").astype(np.float64).ravel()
    og_se = fits.getdata(odir_k / "og_se.fits").astype(np.float64).ravel()
    mda_virt = fits.getdata(odir_k / "Mda_virt.fits").astype(np.float64)
    rel_bias = abs(float(np.median(g_est / g_true - 1.0)))
    rel_mad = float(np.median(np.abs(g_est / g_true - 1.0)))
    assert rel_bias < 0.025, f"H_mimo ivdiff median bias too large: {rel_bias:.4f}"
    assert rel_mad < 0.04, f"H_mimo ivdiff per-mode MAD too large: {rel_mad:.4f}"
    assert float(np.median(og_se)) > 0.002 and float(np.median(og_se)) < 0.08
    # Verify multivariate level-IV Mda_virt aligns accurately with true M_geom
    cos_v = [
        float(np.dot(mda_virt[:, j], M_geom[:, j]) / (np.linalg.norm(mda_virt[:, j]) + 1e-12))
        for j in range(dB)
    ]
    assert float(np.median(cos_v)) > 0.95, f"Low Mda_virt geometry cosine: {cos_v}"

    # Verify low-usable health gate (< 5%) trips when DM2 is driven by uncorrelated white noise
    D_noise = rng.normal(0.0, 2.0, size=D_sci.shape)
    sdir_bad = tmp_path / "iv_tlm_bad"
    write_synthetic_cube(sdir_bad, "wfsA", A_sci[:, None, :].astype(np.float32), t_a, 1000.0)
    write_synthetic_cube(sdir_bad, "wfsB", B_sci[:, None, :].astype(np.float32), t_b, 2000.0)
    write_synthetic_cube(sdir_bad, "dmD", D_noise[:, None, :].astype(np.float32), t_d, 2000.0)
    odir_bad = tmp_path / "iv_out_bad"
    res_bad = subprocess.run(
        [
            str(wrapper),
            str(sdir_bad),
            str(odir_bad),
            "wfsA",
            "wfsB",
            "dmD",
            str(dA),
            str(dB),
            str(dB),
            ".lag_db_fr=2.0",
            f".per_a_s={per_a}",
            f".per_b_s={per_b}",
            ".n_boot=20",
        ],
        env=milk_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res_bad.returncode == 0, res_bad.stderr
    kv_bad = parse_kv(odir_bad / "sysid_summary.txt")
    assert int(kv_bad["usable_ok"]) == 0, f"Expected usable_ok=0 health gate, got {kv_bad}"
    assert float(kv_bad["usable_med"]) < 0.05

    # Verify mlt.apply2wfs1dm updates a 2D [NBmode, 1] aol2_mWFSfact stream even for >63-char paths
    mw_out = Path(f"/tmp/mwfs2_{os.getpid()}.fits")
    try:
        chk_ok = run_milk(
            f'@calc "@S:aol2_mWFSfact = zeros({dB + 8}, 1) + 1.0"; '
            f'mlt.apply2wfs1dm "{odir_k}" 2 .psol_safety=1.0; '
            f'iofits.saveFITS aol2_mWFSfact "!{mw_out}"',
            milk_env,
            check=True,
        )
        assert "aol2_mWFSfact updated" in chk_ok.stdout, chk_ok.stdout
        mw2 = fits.getdata(mw_out).astype(np.float64).ravel()
        assert mw2.shape[0] == dB + 8
        assert abs(float(np.median(mw2[:dB] * g_true)) - 1.0) < 0.04, (
            f"mw2*g_true={mw2[:dB] * g_true}"
        )
    finally:
        mw_out.unlink(missing_ok=True)

    # Verify mlt.apply2wfs1dm blocks degraded directory (rc=2) unless .force=1
    chk_blk = run_milk(f'mlt.apply2wfs1dm "{odir_bad}" 2', milk_env, check=False)
    assert chk_blk.returncode == 2, f"Expected health gate rc=2, got {chk_blk.returncode}"


def test_mlt_windlayers_synthetic_two_layer(milk_env, tmp_path):
    """Verify promoted milk-fpsexec-mlt-windlayers recovers 2 synthetic layers (vx, vy, z)."""
    rng = np.random.default_rng(17)
    nfr, nf, n = 2000, 256, 32
    dxf = 0.0625  # 256 px * 0.0625 = 16 m periodic screen; 4x bin -> 0.25 m WFS pixel
    frate = 200.0
    za, zb = 8000.0, 15000.0
    # Fine-pixel shifts per frame -> v = shift * dxf * frate [m/s]
    # A: (+1.5 -> +2 px -> +25.0? Use shift=1 -> 12.5 m/s, B: (-1, +1) -> (-12.5, +12.5) m/s)
    sfx, sfy = 1, 0   # (12.5, 0.0) m/s
    tfx, tfy = -1, 1  # (-12.5, 12.5) m/s
    vax, vay = sfx * dxf * frate, sfy * dxf * frate
    vbx, vby = tfx * dxf * frate, tfy * dxf * frate

    k1 = np.fft.fftfreq(nf) * nf
    kx, ky = np.meshgrid(k1, k1)
    flt = np.exp(-(kx**2 + ky**2) / (2.0 * 14.0**2))

    def _screen():
        s = np.fft.ifft2(np.fft.fft2(rng.normal(size=(nf, nf))) * flt).real
        return s * (1e-7 / np.std(s))

    sa, sb = _screen(), _screen()
    d2 = dxf * dxf
    la = (
        np.roll(sa, 1, axis=1)
        + np.roll(sa, -1, axis=1)
        + np.roll(sa, 1, axis=0)
        + np.roll(sa, -1, axis=0)
        - 4.0 * sa
    ) / d2
    lb = (
        np.roll(sb, 1, axis=1)
        + np.roll(sb, -1, axis=1)
        + np.roll(sb, 1, axis=0)
        + np.roll(sb, -1, axis=0)
        - 4.0 * sb
    ) / d2

    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - (n / 2.0 - 0.5), yy - (n / 2.0 - 0.5))
    pup = ((rr <= 15.0) & (rr >= 4.5)).astype(np.float64)

    icube = np.empty((nfr, n, n), dtype=np.float32)
    pcube = np.empty((nfr, 2 * n, 2 * n), dtype=np.float32)
    for k in range(nfr):
        ra = np.roll(np.roll(sa, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        rb = np.roll(np.roll(sb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        qa = np.roll(np.roll(la, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        qb = np.roll(np.roll(lb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        qa_b = qa.reshape(n, 4, n, 4).mean(axis=(1, 3))
        qb_b = qb.reshape(n, 4, n, 4).mean(axis=(1, 3))
        icube[k] = (pup * (1.0 - za * qa_b - zb * qb_b)).astype(np.float32)
        opd_b = (ra + rb).reshape(2 * n, 2, 2 * n, 2).mean(axis=(1, 3))
        pcube[k] = (opd_b * 1e6).astype(np.float32)

    fits.writeto(tmp_path / "wl_i.fits", icube, overwrite=True)
    fits.writeto(tmp_path / "wl_p.fits", pcube, overwrite=True)

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir(exist_ok=True)
    env = milk_env | {"MILK_PROC_DIR": str(proc_dir)}
    script = f"""
set -euo pipefail
cd "{tmp_path}"
milk-FITS2shm --no-procinfo -n ldi exec wl_i.fits @S:wlt_i >/dev/null
milk-FITS2shm --no-procinfo -n ldp exec wl_p.fits @S:wlt_p >/dev/null
milk-fpsexec-mlt-windlayers --no-procinfo -n wlt exec \\
    .wfs=wlt_i .pha=wlt_p .outname=wlt .wfsmode=1 \\
    .frate={frate} .diam=7.5 .diampix=30 .phaunit=1e-6 .phasign=1 .vmax=30 \\
    .history=wl_hist.csv .vmap_hist=wl_vmap_hist.bin >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svl exec wlt_layers "!wl_layers.fits" >/dev/null
"""
    res = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    tbl = fits.getdata(tmp_path / "wl_layers.fits").astype(np.float64)
    assert tbl.shape[1] == 16
    valid = tbl[tbl[:, 15] >= 0.5]
    assert len(valid) >= 2, f"Expected >=2 valid layers, got:\n{tbl}"

    for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
        ok = any(
            np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.5 and abs(r[10] / z_t - 1.0) < 0.10
            for r in valid
        )
        assert ok, f"Missing layer ({vx_t},{vy_t}) @ {z_t} m in:\n{valid[:, [0, 1, 8, 10, 15]]}"

    # Verify per-update .history CSV output matches detected layers and 24-column schema
    import csv

    hist_p = tmp_path / "wl_hist.csv"
    assert hist_p.is_file(), "Expected .history CSV output"
    with hist_p.open("r", encoding="utf-8", newline="") as fh:
        hrows = list(csv.DictReader(fh))
    assert len(hrows) == len(valid), f"Expected {len(valid)} history rows, got {len(hrows)}"
    assert int(hrows[0]["update_idx"]) == 1
    assert int(hrows[0]["wfs_cnt0"]) == nfr
    for (vx_t, vy_t) in ((vax, vay), (vbx, vby)):
        assert any(
            np.hypot(float(hr["vx_mps"]) - vx_t, float(hr["vy_mps"]) - vy_t) < 0.5
            for hr in hrows
        ), f"History CSV missing layer ({vx_t},{vy_t}): {hrows}"

    # Verify quantized velocity-map filmstrip (.vmap_hist) binary header, frame record & peak alignment
    import struct

    vh_p = tmp_path / "wl_vmap_hist.bin"
    assert vh_p.is_file(), "Expected .vmap_hist binary output"
    raw = vh_p.read_bytes()
    assert len(raw) >= 32 and raw[:8] == b"WLVHIST1"
    ver, gn, nmaps, flags, vmax_h, dvo_h = struct.unpack_from("<IIIIff", raw, 8)
    assert ver == 1 and 16 <= gn <= 80 and nmaps == 3 and (flags & 1) == 1
    assert vmax_h >= 29.0 and dvo_h > 0.0
    rec_sz = 48 + 3 * gn * gn
    assert len(raw) == 32 + rec_sz
    uid, wcnt, tint_s, ks, k0, k1, i0, i1, x0, x1 = struct.unpack_from("<qQfi6f", raw, 32)
    assert uid == 1 and wcnt == nfr and tint_s > 0.0 and ks == 1
    assert k1 > k0 and i1 > i0 and x1 > 0.0 and abs(x0 + x1) < 1e-6
    vk = np.frombuffer(raw, dtype=np.uint8, count=gn * gn, offset=32 + 48).reshape(gn, gn)
    for (vx_t, vy_t) in ((vax, vay), (vbx, vby)):
        ox = int(round(((vx_t + vmax_h) / (2.0 * vmax_h)) * (gn - 1)))
        oy = int(round(((vy_t + vmax_h) / (2.0 * vmax_h)) * (gn - 1)))
        patch = vk[max(0, oy - 2) : min(gn, oy + 3), max(0, ox - 2) : min(gn, ox + 3)]
        assert int(patch.max()) >= 180, f"Expected bright vmapk peak near ({vx_t},{vy_t}), got {patch.max()}"


def test_mlt_windlayers_pywfs_shifted_autocal_bg_and_in_pupgeom(milk_env, tmp_path):
    """Verify windlayers wfsmode=0 with shifted 4 pupils + 100 ADU dark bias via autocal_pup & in_pupgeom."""
    rng = np.random.default_rng(29)
    nfr, nf, n = 1400, 256, 32
    fw, fh = 80, 80
    dxf = 0.0625
    frate = 200.0
    za, zb = 8000.0, 15000.0
    sfx, sfy = 1, 0   # (12.5, 0.0) m/s
    tfx, tfy = -1, 1  # (-12.5, 12.5) m/s
    vax, vay = sfx * dxf * frate, sfy * dxf * frate
    vbx, vby = tfx * dxf * frate, tfy * dxf * frate

    k1 = np.fft.fftfreq(nf) * nf
    kx, ky = np.meshgrid(k1, k1)
    flt = np.exp(-(kx**2 + ky**2) / (2.0 * 12.0**2))

    def _screen():
        s = np.fft.ifft2(np.fft.fft2(rng.normal(size=(nf, nf))) * flt).real
        return s * (1e-7 / np.std(s))

    sa, sb = _screen(), _screen()
    d2 = dxf * dxf
    la = (
        np.roll(sa, 1, axis=1) + np.roll(sa, -1, axis=1) +
        np.roll(sa, 1, axis=0) + np.roll(sa, -1, axis=0) - 4.0 * sa
    ) / d2
    lb = (
        np.roll(sb, 1, axis=1) + np.roll(sb, -1, axis=1) +
        np.roll(sb, 1, axis=0) + np.roll(sb, -1, axis=0) - 4.0 * sb
    ) / d2

    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - (n / 2.0 - 0.5), yy - (n / 2.0 - 0.5))
    R_pix = 14.0
    pup = ((rr <= R_pix) & (rr >= 4.0)).astype(np.float64)

    # Shifted & unequally spaced 4 pupils in 80x80 frame + 100 ADU dark pedestal!
    # True centers (BL, TL, BR, TR) off-center by (+3.5, -2.5) with non-centered sep
    true_c = np.array([
        [23.5, 18.5],
        [23.5, 55.5],
        [60.5, 18.5],
        [60.5, 55.5],
    ], dtype=np.float64)
    sx_sign = [-1.0, -1.0, +1.0, +1.0]
    sy_sign = [-1.0, +1.0, -1.0, +1.0]
    dark_adu = 100.0
    sig_adu = 25.0  # deliberately small compared to 100 ADU dark bias!

    wfscube = np.full((nfr, fh, fw), dark_adu, dtype=np.float32)
    pcube = np.empty((nfr, 2 * n, 2 * n), dtype=np.float32)

    # Precompute integer placement offsets (exact half-integer centers on even 32x32 -> integer origin!)
    ox = [int(round(c[0] - 0.5 * (n - 1))) for c in true_c]
    oy = [int(round(c[1] - 0.5 * (n - 1))) for c in true_c]

    for k in range(nfr):
        ra = np.roll(np.roll(sa, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        rb = np.roll(np.roll(sb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        qa = np.roll(np.roll(la, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        qb = np.roll(np.roll(lb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        opd_n = (ra + rb).reshape(n, 4, n, 4).mean(axis=(1, 3))
        qa_b = qa.reshape(n, 4, n, 4).mean(axis=(1, 3))
        qb_b = qb.reshape(n, 4, n, 4).mean(axis=(1, 3))
        itot = pup * (1.0 - za * qa_b - zb * qb_b)
        # Realistic PyWFS slope modulation (~20% RMS, cancels identically in 4-pupil sum!)
        gx = (np.roll(opd_n, -1, axis=1) - np.roll(opd_n, 1, axis=1)) * 4.0e6
        gy = (np.roll(opd_n, -1, axis=0) - np.roll(opd_n, 1, axis=0)) * 4.0e6
        frm = np.full((fh, fw), dark_adu, dtype=np.float64)
        for q in range(4):
            pq = sig_adu * 0.25 * itot * (1.0 + sx_sign[q] * gx + sy_sign[q] * gy)
            frm[oy[q] : oy[q] + n, ox[q] : ox[q] + n] += pq
        wfscube[k] = frm.astype(np.float32)
        opd_b = (ra + rb).reshape(2 * n, 2, 2 * n, 2).mean(axis=(1, 3))
        pcube[k] = (opd_b * 1e6).astype(np.float32)

    pupgeom = np.column_stack([true_c[:, 0], true_c[:, 1], np.full(4, R_pix), np.ones(4)]).astype(np.float32)
    fits.writeto(tmp_path / "pyr_wfs.fits", wfscube, overwrite=True)
    fits.writeto(tmp_path / "pyr_pha.fits", pcube, overwrite=True)
    fits.writeto(tmp_path / "pyr_geom.fits", pupgeom, overwrite=True)

    proc_dir = tmp_path / "proc_pyr"
    proc_dir.mkdir(exist_ok=True)
    env = milk_env | {"MILK_PROC_DIR": str(proc_dir)}
    script = f"""
set -euo pipefail
cd "{tmp_path}"
milk-FITS2shm --no-procinfo -n ldw exec pyr_wfs.fits @S:wlp_w >/dev/null
milk-FITS2shm --no-procinfo -n ldp exec pyr_pha.fits @S:wlp_p >/dev/null
milk-FITS2shm --no-procinfo -n ldg exec pyr_geom.fits @S:wlp_g >/dev/null

# Mode A: standalone temporal-variance autocal_pup=ON + auto corner bg=-1 + auto diampix=0
milk-fpsexec-mlt-windlayers --no-procinfo -n wla exec \\
    .wfs=wlp_w .pha=wlp_p .outname=wla .wfsmode=0 .autocal_pup=ON .bg=-1.0 .diampix=0.0 \\
    .frate={frate} .diam=7.0 .phapitch=0.125 .phaunit=1e-6 .phasign=1 .vmax=30 .pyrcoh=OFF .igain=1.0 \\
    .modrad=15.0 .blur=0.6 .fresnel=OFF >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n sva exec wla_layers "!wla_layers.fits" >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svag exec wla_pupgeom "!wla_pupgeom.fits" >/dev/null

# Mode B: direct SHM .in_pupgeom=wlp_g + explicit bg=100.0
milk-fpsexec-mlt-windlayers --no-procinfo -n wlb exec \\
    .wfs=wlp_w .pha=wlp_p .in_pupgeom=wlp_g .outname=wlb .wfsmode=0 .bg=100.0 .diampix=0.0 \\
    .frate={frate} .diam=7.0 .phapitch=0.125 .phaunit=1e-6 .phasign=1 .vmax=30 .pyrcoh=OFF .igain=1.0 \\
    .modrad=15.0 .blur=0.6 .fresnel=OFF >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svb exec wlb_layers "!wlb_layers.fits" >/dev/null
"""
    res = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"

    # Verify autocal detected shifted pupils accurately
    g_auto = fits.getdata(tmp_path / "wla_pupgeom.fits").astype(np.float64)
    assert g_auto.shape == (4, 4)
    assert np.max(np.abs(g_auto[:, 0] - true_c[:, 0])) < 0.6, f"autocal xc err: {g_auto[:, 0]} vs {true_c[:, 0]}"
    assert np.max(np.abs(g_auto[:, 1] - true_c[:, 1])) < 0.6, f"autocal yc err: {g_auto[:, 1]} vs {true_c[:, 1]}"
    assert np.all(np.abs(g_auto[:, 2] - R_pix) < 1.5), f"autocal Rout: {g_auto[:, 2]} vs {R_pix}"

    # Verify both Mode A (autocal) and Mode B (in_pupgeom) recover both layers (vx, vy, z)
    for tag, fn in (("autocal", "wla_layers.fits"), ("in_pupgeom", "wlb_layers.fits")):
        tbl = fits.getdata(tmp_path / fn).astype(np.float64)
        valid = tbl[tbl[:, 15] >= 0.5]
        assert len(valid) >= 2, f"{tag}: expected >=2 layers, got:\n{tbl}"
        for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
            ok = any(
                np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.6 and abs(r[10] / z_t - 1.0) < 0.25
                for r in valid
            )
            assert ok, f"{tag}: missing ({vx_t},{vy_t}) @ {z_t} m in:\n{valid[:, [0, 1, 8, 10, 15]]}"


def test_mlt_windlayers_force_driven_plate_dm(milk_env, tmp_path):
    """Verify .dm_plate_k2/.dm_plate_k4 corrects force-driven plate DM commands for exact z."""
    rng = np.random.default_rng(77)
    n, nfr, dx, frate = 32, 480, 0.25, 250.0
    dt = 1.0 / frate
    # 16x16 DM grid (phapitch = 0.50 m = 2*dx) with ALPAO-like stiffness (k2=2.2, k4=0.36)
    ndm = 16
    k2_dm, k4_dm = 2.206558, 0.361519
    y, x = np.mgrid[:n, :n] - 0.5 * (n - 1)
    pup = (np.hypot(x, y) <= 14.0).astype(np.float64)
    vax, vay, za = 12.0, -4.0, 9000.0
    vbx, vby, zb = -6.0, 10.0, 16000.0

    # Periodic 128x128 base screens (dx=0.25 m); DM grid is 64x64 (p=0.50 m) before crop to 16x16
    nb = 128
    fx = np.fft.fftfreq(nb, d=dx)
    FY, FX = np.meshgrid(fx, fx, indexing="ij")
    f2 = FX**2 + FY**2
    f2_safe = np.where(f2 > 0, f2, 1.0)
    amp = np.where((f2 > 0) & (np.sqrt(f2) <= 0.75 / (2 * dx)), f2_safe ** (-11.0 / 12.0), 0.0)

    def make_screen(scale_m):
        w = np.fft.fft2(rng.standard_normal((nb, nb))) * amp
        s = np.fft.ifft2(w).real
        s *= scale_m / np.std(s)
        lap = np.fft.ifft2(-4.0 * np.pi**2 * f2 * np.fft.fft2(s)).real
        return s, lap

    def disc_lap(a):
        return (
            np.roll(a, 1, axis=0)
            + np.roll(a, -1, axis=0)
            + np.roll(a, 1, axis=1)
            + np.roll(a, -1, axis=1)
            - 4.0 * a
        )

    sa, la = make_screen(1.2e-7)
    sb, lb = make_screen(1.2e-7)
    icube = np.empty((nfr, n, n), dtype=np.float32)
    ucube = np.empty((nfr, ndm, ndm), dtype=np.float32)

    for k in range(nfr):
        sfx, sfy = int(round(vax * k * dt / dx)), int(round(vay * k * dt / dx))
        tfx, tfy = int(round(vbx * k * dt / dx)), int(round(vby * k * dt / dx))
        ra_full = np.roll(np.roll(sa, sfx, axis=1), sfy, axis=0)
        rb_full = np.roll(np.roll(sb, tfx, axis=1), tfy, axis=0)
        qa = np.roll(np.roll(la, sfx, axis=1), sfy, axis=0)[:n, :n]
        qb = np.roll(np.roll(lb, tfx, axis=1), tfy, axis=0)[:n, :n]
        icube[k] = (pup * (1.0 - za * qa - zb * qb)).astype(np.float32)
        # Sample displacement on full periodic 64x64 DM grid, apply force operator, then crop 16x16
        w_full = (ra_full + rb_full).reshape(nb // 2, 2, nb // 2, 2).mean(axis=(1, 3)) * 1e6
        Lw = disc_lap(w_full)
        LLw = disc_lap(Lw)
        u_full = w_full - k2_dm * Lw + k4_dm * LLw
        ucube[k] = u_full[:ndm, :ndm].astype(np.float32)

    fits.writeto(tmp_path / "pl_i.fits", icube, overwrite=True)
    fits.writeto(tmp_path / "pl_u.fits", ucube, overwrite=True)
    proc_dir = tmp_path / "proc_plate"
    proc_dir.mkdir(exist_ok=True)
    env = milk_env | {"MILK_PROC_DIR": str(proc_dir)}
    script = f"""
set -euo pipefail
cd "{tmp_path}"
milk-FITS2shm --no-procinfo -n ldi exec pl_i.fits @S:wpl_i >/dev/null
milk-FITS2shm --no-procinfo -n ldu exec pl_u.fits @S:wpl_u >/dev/null
milk-fpsexec-mlt-windlayers --no-procinfo -n wpl exec \\
    .wfs=wpl_i .pha=wpl_u .outname=wpl .wfsmode=1 .bg=0.0 .diampix=28.0 \\
    .frate={frate} .diam=7.0 .phapitch=0.50 .phaunit=1e-6 .phaifc=-1.0 \\
    .dm_plate_k2={k2_dm} .dm_plate_k4={k4_dm} .lagmax=0.25 .phasign=1 .vmax=25 .fresnel=OFF >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svp exec wpl_layers "!wpl_layers.fits" >/dev/null
milk-fpsexec-mlt-windlayers --no-procinfo -n wpl0 exec \\
    .wfs=wpl_i .pha=wpl_u .outname=wpl0 .wfsmode=1 .bg=0.0 .diampix=28.0 \\
    .frate={frate} .diam=7.0 .phapitch=0.50 .phaunit=1e-6 .phaifc=-1.0 \\
    .dm_plate_k2=0.0 .dm_plate_k4=0.0 .lagmax=0.25 .phasign=1 .vmax=25 .fresnel=OFF >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svp0 exec wpl0_layers "!wpl0_layers.fits" >/dev/null
"""
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    tbl = fits.getdata(tmp_path / "wpl_layers.fits").astype(np.float64)
    valid = tbl[tbl[:, 15] >= 0.5]
    assert len(valid) >= 2, f"plate DM: expected >=2 layers, got:\n{tbl}"
    for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
        ok = any(
            np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.8 and abs(r[10] / z_t - 1.0) < 0.15
            for r in valid
        )
        assert ok, f"plate DM: missing ({vx_t},{vy_t}) @ {z_t} m in:\n{valid[:, [0, 1, 8, 10, 15]]}"
    # Confirm uncalibrated (k2=k4=0) severely underestimates z on the same force-driven cube
    tbl0 = fits.getdata(tmp_path / "wpl0_layers.fits").astype(np.float64)
    valid0 = tbl0[tbl0[:, 15] >= 0.5]
    assert np.max(valid0[:, 10]) < 0.35 * zb, f"expected uncalibrated z << {zb}, got {valid0[:, 10]}"


def test_mlt_windlayers_unmod_interpupil_mask(milk_env, tmp_path):
    """Unmodulated (modrad=0) bright inter-pupil cross & outer rim must not corrupt mask_i."""
    rng = np.random.default_rng(91)
    nfr, n, fw = 1200, 32, 64
    r_pup = 14.5
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - 0.5 * (n - 1), yy - 0.5 * (n - 1))
    pup = ((rr <= r_pup) & (rr >= 0.30 * r_pup)).astype(np.float64)
    # Simulate an unmodulated PyWFS mean profile: bright outer rim (2.5x) + bright
    # inter-pupil corners (r > r_pup, 2.0x brighter than pupil interior!)
    mean_prof = np.where(pup > 0, 1.0, 0.15)
    mean_prof = np.where((rr > 0.88 * r_pup) & (rr <= r_pup), 2.5, mean_prof)
    mean_prof = np.where(rr > r_pup, 2.0, mean_prof)

    # Single moving synthetic layer inside the pupil
    nf = 128
    dxf = 0.0625
    frate = 200.0
    za = 10000.0
    k1 = np.fft.fftfreq(nf) * nf
    kx, ky = np.meshgrid(k1, k1)
    flt = np.exp(-(kx**2 + ky**2) / (2.0 * 10.0**2))
    sa = np.fft.ifft2(np.fft.fft2(rng.normal(size=(nf, nf))) * flt).real
    sa *= 1e-7 / np.std(sa)
    la = (
        np.roll(sa, 1, 1) + np.roll(sa, -1, 1) + np.roll(sa, 1, 0) + np.roll(sa, -1, 0) - 4.0 * sa
    ) / (dxf * dxf)

    wfs = np.empty((nfr, fw, fw), dtype=np.float32)
    pha = np.empty((nfr, n, n), dtype=np.float32)
    for k in range(nfr):
        ra = np.roll(sa, k, axis=1)[: 4 * n, : 4 * n]
        qa = np.roll(la, k, axis=1)[: 4 * n, : 4 * n]
        q_b = qa.reshape(n, 4, n, 4).mean(axis=(1, 3))
        opd = ra.reshape(n, 4, n, 4).mean(axis=(1, 3)) * 1e6
        # Intensity inside pupil carries scintillation; outside r > r_pup is static cross
        im_q = 0.25 * mean_prof * (1.0 - np.where(pup > 0, za * q_b, 0.0))
        wfs[k, :n, :n] = im_q
        wfs[k, :n, n:] = im_q
        wfs[k, n:, :n] = im_q
        wfs[k, n:, n:] = im_q
        pha[k] = opd.astype(np.float32)

    fits.writeto(tmp_path / "um_wfs.fits", wfs, overwrite=True)
    fits.writeto(tmp_path / "um_pha.fits", pha, overwrite=True)
    proc_dir = tmp_path / "proc_unmod"
    proc_dir.mkdir(exist_ok=True)
    env = milk_env | {"MILK_PROC_DIR": str(proc_dir)}
    script = f"""
set -euo pipefail
cd "{tmp_path}"
milk-FITS2shm --no-procinfo -n ldw exec um_wfs.fits @S:wum_w >/dev/null
milk-FITS2shm --no-procinfo -n ldp exec um_pha.fits @S:wum_p >/dev/null
milk-fpsexec-mlt-windlayers --no-procinfo -n wum exec \\
    .wfs=wum_w .pha=wum_p .outname=wum .wfsmode=0 .autocal_pup=OFF .bg=0.0 \\
    .diampix={2.0 * r_pup:.2f} .frate={frate} .diam=7.25 .phaunit=1e-6 .phasign=1 \\
    .modrad=0.0 .vmax=25 .fresnel=OFF
"""
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=90)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    # Clean disk-clipped mask must match pupil area (~600 px), NOT include >300 outside corners
    m_npix = re.search(r"(\d+) pupil pixels", res.stdout)
    assert m_npix, res.stdout
    npix = int(m_npix.group(1))
    assert abs(npix - int(pup.sum())) <= 12, f"npix={npix} vs true pup={int(pup.sum())}\n{res.stdout}"
    # Coherent model flux_flat at modrad=0 must be < 0.72 (buggy corner-flooded mask gave ~0.93)
    m_fl = re.search(r"model ([\d.]+)\.\.([\d.]+)", res.stdout)
    assert m_fl, res.stdout
    flux_flat = float(m_fl.group(1))
    assert flux_flat < 0.72, f"flux_flat={flux_flat} too high (corrupted mask)\n{res.stdout}"


def test_mlt_windlayers_autolag_and_wfsmode2_amp(milk_env, tmp_path):
    """Verify .autolag recovers both negative (lead) & positive (lag) shifts, and wfsmode=2 squares A."""
    rng = np.random.default_rng(113)
    nfr, nf, n = 1600, 256, 32
    dxf = 0.0625
    frate = 200.0
    za, zb = 8000.0, 15000.0
    # Layer A: fast jet along +x (+25 m/s) so a 3-frame shift rotates xarg strongly
    # Layer B: diagonal (-12.5, +12.5) m/s
    sfx, sfy = 2, 0
    tfx, tfy = -1, 1
    vax, vay = sfx * dxf * frate, sfy * dxf * frate
    vbx, vby = tfx * dxf * frate, tfy * dxf * frate

    k1 = np.fft.fftfreq(nf) * nf
    kx, ky = np.meshgrid(k1, k1)
    flt = np.exp(-(kx**2 + ky**2) / (2.0 * 14.0**2))

    def _scr():
        s = np.fft.ifft2(np.fft.fft2(rng.normal(size=(nf, nf))) * flt).real
        return s * (1e-7 / np.std(s))

    sa, sb = _scr(), _scr()
    d2 = dxf * dxf
    la = (
        np.roll(sa, 1, 1) + np.roll(sa, -1, 1) + np.roll(sa, 1, 0) + np.roll(sa, -1, 0) - 4.0 * sa
    ) / d2
    lb = (
        np.roll(sb, 1, 1) + np.roll(sb, -1, 1) + np.roll(sb, 1, 0) + np.roll(sb, -1, 0) - 4.0 * sb
    ) / d2

    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - (n / 2.0 - 0.5), yy - (n / 2.0 - 0.5))
    pup = ((rr <= 15.0) & (rr >= 4.5)).astype(np.float64)

    icube = np.empty((nfr, n, n), dtype=np.float32)
    acube = np.empty((nfr, n, n), dtype=np.float32)
    pcube = np.empty((nfr, 2 * n, 2 * n), dtype=np.float32)
    for k in range(nfr):
        ra = np.roll(np.roll(sa, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        rb = np.roll(np.roll(sb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        qa = np.roll(np.roll(la, sfx * k, axis=1), sfy * k, axis=0)[:128, :128]
        qb = np.roll(np.roll(lb, tfx * k, axis=1), tfy * k, axis=0)[:128, :128]
        im = pup * np.clip(
            1.0 - za * qa.reshape(n, 4, n, 4).mean(axis=(1, 3))
            - zb * qb.reshape(n, 4, n, 4).mean(axis=(1, 3)),
            0.05,
            None,
        )
        icube[k] = im.astype(np.float32)
        acube[k] = np.sqrt(im).astype(np.float32)  # amplitude A = sqrt(I)
        pcube[k] = ((ra + rb).reshape(2 * n, 2, 2 * n, 2).mean(axis=(1, 3)) * 1e6).astype(np.float32)

    # Shifted OPD cubes on a shared interior slice [3 : nfr-3]
    # lead: pha(t) = opd(t + 3) -> pha LEADS wfs by 3 frames -> klag = -3.0
    # lag:  pha(t) = opd(t - 2) -> pha LAGS  wfs by 2 frames -> klag = +2.0
    m0, m1 = 3, nfr - 3
    fits.writeto(tmp_path / "al_i.fits", icube[m0:m1], overwrite=True)
    fits.writeto(tmp_path / "al_a.fits", acube[m0:m1], overwrite=True)
    fits.writeto(tmp_path / "al_p0.fits", pcube[m0:m1], overwrite=True)
    fits.writeto(tmp_path / "al_pm3.fits", pcube[m0 + 3 : m1 + 3], overwrite=True)
    fits.writeto(tmp_path / "al_pp2.fits", pcube[m0 - 2 : m1 - 2], overwrite=True)

    proc_dir = tmp_path / "proc_al"
    proc_dir.mkdir(exist_ok=True)
    env = milk_env | {"MILK_PROC_DIR": str(proc_dir)}
    script = f"""
set -euo pipefail
cd "{tmp_path}"
milk-FITS2shm --no-procinfo -n ldi exec al_i.fits @S:wal_i >/dev/null
milk-FITS2shm --no-procinfo -n lda exec al_a.fits @S:wal_a >/dev/null
milk-FITS2shm --no-procinfo -n ldp0 exec al_p0.fits @S:wal_p0 >/dev/null
milk-FITS2shm --no-procinfo -n ldpm3 exec al_pm3.fits @S:wal_pm3 >/dev/null
milk-FITS2shm --no-procinfo -n ldpp2 exec al_pp2.fits @S:wal_pp2 >/dev/null

# 1. Predictive lead (-3 frames): autolag=ON vs autolag=OFF
milk-fpsexec-mlt-windlayers --no-procinfo -n wlm3on exec \\
    .wfs=wal_i .pha=wal_pm3 .outname=wlm3on .wfsmode=1 .autolag=ON .bg=0.0 \\
    .frate={frate} .diam=7.5 .diampix=30 .phaunit=1e-6 .phasign=1 .vmax=35 .fresnel=OFF \\
    .report=rep_m3on.txt >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svm3on exec wlm3on_layers "!m3on.fits" >/dev/null

milk-fpsexec-mlt-windlayers --no-procinfo -n wlm3off exec \\
    .wfs=wal_i .pha=wal_pm3 .outname=wlm3off .wfsmode=1 .autolag=OFF .bg=0.0 \\
    .frate={frate} .diam=7.5 .diampix=30 .phaunit=1e-6 .phasign=1 .vmax=35 .fresnel=OFF \\
    .report=rep_m3off.txt >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svm3off exec wlm3off_layers "!m3off.fits" >/dev/null

# 2. Integrator lag (+2 frames): autolag=ON
milk-fpsexec-mlt-windlayers --no-procinfo -n wlp2on exec \\
    .wfs=wal_i .pha=wal_pp2 .outname=wlp2on .wfsmode=1 .autolag=ON .bg=0.0 \\
    .frate={frate} .diam=7.5 .diampix=30 .phaunit=1e-6 .phasign=1 .vmax=35 .fresnel=OFF \\
    .report=rep_p2on.txt >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svp2on exec wlp2on_layers "!p2on.fits" >/dev/null

# 3. Pupil amplitude stream A=sqrt(I) with wfsmode=2 (must recover exact z, no 2x error)
milk-fpsexec-mlt-windlayers --no-procinfo -n wlamp exec \\
    .wfs=wal_a .pha=wal_p0 .outname=wlamp .wfsmode=2 .autolag=ON .bg=0.0 \\
    .frate={frate} .diam=7.5 .diampix=30 .phaunit=1e-6 .phasign=1 .vmax=35 .fresnel=OFF \\
    .report=rep_amp.txt >/dev/null
milk-fpsexec-iofits-saveFITS --no-procinfo -n svamp exec wlamp_layers "!amp.fits" >/dev/null
"""
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"

    def _klag_from(path: Path) -> float:
        txt = path.read_text(encoding="utf-8")
        m = re.search(r"klag ([+-]?\d+\.\d+) fr", txt)
        assert m, f"Missing klag in {path}:\n{txt}"
        return float(m.group(1))

    # 1. Lead (-3 frames): autolag=ON recovers klag ~ -3.0 and accurate z; OFF underestimates fast jet
    kl_m3 = _klag_from(tmp_path / "rep_m3on.txt")
    assert abs(kl_m3 - (-3.0)) < 0.25, f"Expected klag ~ -3.0, got {kl_m3}"
    t_m3on = fits.getdata(tmp_path / "m3on.fits").astype(np.float64)
    t_m3off = fits.getdata(tmp_path / "m3off.fits").astype(np.float64)
    v_on = t_m3on[t_m3on[:, 15] >= 0.5]
    v_off = t_m3off[t_m3off[:, 15] >= 0.5]
    for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
        assert any(
            np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.6 and abs(r[10] / z_t - 1.0) < 0.08
            for r in v_on
        ), f"autolag ON (-3 fr) missed ({vx_t},{vy_t}) @ {z_t}:\n{v_on[:, [0, 1, 10]]}"
    jet_off = [r[10] for r in v_off if np.hypot(r[0] - vax, r[1] - vay) < 0.8]
    assert jet_off and jet_off[0] < 0.70 * za, f"Expected autolag OFF jet z << {za}, got {jet_off}"

    # 2. Lag (+2 frames): autolag=ON recovers klag ~ +2.0 and accurate z
    kl_p2 = _klag_from(tmp_path / "rep_p2on.txt")
    assert abs(kl_p2 - 2.0) < 0.25, f"Expected klag ~ +2.0, got {kl_p2}"
    t_p2on = fits.getdata(tmp_path / "p2on.fits").astype(np.float64)
    v_p2 = t_p2on[t_p2on[:, 15] >= 0.5]
    for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
        assert any(
            np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.6 and abs(r[10] / z_t - 1.0) < 0.08
            for r in v_p2
        ), f"autolag ON (+2 fr) missed ({vx_t},{vy_t}) @ {z_t}:\n{v_p2[:, [0, 1, 10]]}"

    # 3. wfsmode=2 on pupil amplitude A = sqrt(I): exact z (within 6%, NOT 0.5x) and klag ~ 0
    kl_amp = _klag_from(tmp_path / "rep_amp.txt")
    assert abs(kl_amp) < 0.15, f"Expected klag ~ 0 on unshifted amp cube, got {kl_amp}"
    t_amp = fits.getdata(tmp_path / "amp.fits").astype(np.float64)
    v_amp = t_amp[t_amp[:, 15] >= 0.5]
    for (vx_t, vy_t), z_t in (((vax, vay), za), ((vbx, vby), zb)):
        assert any(
            np.hypot(r[0] - vx_t, r[1] - vy_t) < 0.6 and abs(r[10] / z_t - 1.0) < 0.06
            for r in v_amp
        ), f"wfsmode=2 missed ({vx_t},{vy_t}) @ {z_t}:\n{v_amp[:, [0, 1, 10]]}"




