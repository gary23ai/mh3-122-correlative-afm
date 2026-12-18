"""Cheap-channel features (SE / BSD only) and expensive-channel truth on the AFM grid."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from register import fill, sample_at


def bsd_gradients(q):
    """Normalised quadrant asymmetries. NE,NW,SE,SW: x = east-west, y = south-north (image rows down)."""
    ne, nw, se, sw = [fill(a) for a in q]
    s = np.maximum(ne + nw + se + sw, 1e-9)
    gx = (ne + se - nw - sw) / s
    gy = (se + sw - ne - nw) / s
    return gx, gy, s


def fourier_integrate(gx, gy, hp_sigma=25):
    """Frankot-Chellappa least-squares integration (teammate baseline), detrended."""
    ky, kx = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n) for n in gx.shape], indexing="ij")
    div = -1j * (kx * np.fft.fft2(gx) + ky * np.fft.fft2(gy))
    h = np.fft.ifft2(div / np.maximum(kx * kx + ky * ky, 1e-8)).real
    return h - gaussian_filter(h, hp_sigma) if hp_sigma else h


def stack_on_afm(N, T, Te=None):
    """All channels on the native AFM grid using AFM->SEM transform T (and EDS->SEM Te).

    Cheap features are computed on the native SEM grid first, then sampled with
    an anti-alias prefilter matched to the resampling factor.
    """
    shape = N.afm.shape
    sig = max(T["a"] / 2.0, 0.0) if T["a"] > 1 else None
    S = {}
    se = fill(N.se)
    S["se"] = sample_at(se, T, shape, prefilter_sigma=sig)
    gy_, gx_ = np.gradient(gaussian_filter(se, 1.0))
    S["se_edge"] = sample_at(np.hypot(gx_, gy_), T, shape, prefilter_sigma=sig)
    if N.quadrants is not None:
        gx, gy, s = bsd_gradients(N.quadrants)
        S["bsd_gx"] = sample_at(gx, T, shape, prefilter_sigma=sig)
        S["bsd_gy"] = sample_at(gy, T, shape, prefilter_sigma=sig)
        S["bsd_sum"] = sample_at(s, T, shape, prefilter_sigma=sig)
        # baseline integration on the native SEM grid (as teammate), then sampled
        S["bsd_hfft"] = sample_at(fourier_integrate(gx, gy, 25), T, shape, prefilter_sigma=sig)
        S["bsd_slope"] = np.hypot(S["bsd_gx"], S["bsd_gy"])
        if "vendor_sfs_height" in N.extra:
            S["vendor_sfs"] = sample_at(N.extra["vendor_sfs_height"], T, shape, prefilter_sigma=sig)
    # inside-SEM support
    S["support"] = np.isfinite(S["se"])
    # expensive (held-out) channels
    X = dict(afm=N.afm)
    if N.afm_trace is not None:
        X["afm_trace"] = N.afm_trace
    for k, v in N.mech.items():
        X[k] = v
    if N.eds and Te is not None:
        # EDS px coords for each AFM px: sem = a_e*p_e + t_e ; sem = a*p + t
        rr, cc = np.mgrid[: shape[0], : shape[1]].astype("f8")
        sy, sx = T["a"] * rr + T["ty"], T["a"] * cc + T["tx"]
        from scipy.ndimage import map_coordinates
        for el, m in N.eds.items():
            X["eds_" + el] = map_coordinates(fill(m), [(sy - Te["ty"]) / Te["a"], (sx - Te["tx"]) / Te["a"]],
                                             order=1, mode="constant", cval=np.nan)
    return S, X


# --------------------------------------------------------------------- tiles
def tiles(shape, n=10):
    th, tw = shape[0] // n, shape[1] // n
    return [(r, c, np.s_[r * th:(r + 1) * th, c * tw:(c + 1) * tw]) for r in range(n) for c in range(n)]


def detrend_tile(x):
    yy, xx = np.mgrid[: x.shape[0], : x.shape[1]]
    m = np.isfinite(x)
    if m.sum() < 10:
        return x
    A = np.c_[xx[m], yy[m], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(A, x[m], rcond=None)
    return x - (c[0] * xx + c[1] * yy + c[2])


def spread(x):
    v = x[np.isfinite(x)]
    return float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size > 10 else np.nan


def tile_table(S, X, n=10):
    """Per-tile cheap features and held-out truths."""
    rows = []
    for r, c, sl in tiles(X["afm"].shape, n):
        sup = S["support"][sl].mean()
        f = dict(r=r, c=c, support=float(sup))
        se = S["se"][sl]
        f["se_std"] = float(np.nanstd(se))
        f["se_mean"] = float(np.nanmean(se))
        f["se_edge_mean"] = float(np.nanmean(S["se_edge"][sl]))
        f["se_edge_p90"] = float(np.nanpercentile(S["se_edge"][sl], 90)) if np.isfinite(S["se_edge"][sl]).any() else np.nan
        if "bsd_gx" in S:
            f["baseline_hfft_spread"] = spread(S["bsd_hfft"][sl])
            f["hfft_spread_detr"] = spread(detrend_tile(S["bsd_hfft"][sl]))
            sl_ = S["bsd_slope"][sl]
            f["bsd_slope_mean"] = float(np.nanmean(sl_))
            f["bsd_slope_p90"] = float(np.nanpercentile(sl_, 90)) if np.isfinite(sl_).any() else np.nan
            f["bsd_sum_mean"] = float(np.nanmean(S["bsd_sum"][sl]))
            f["bsd_sum_std"] = float(np.nanstd(S["bsd_sum"][sl]))
        else:
            f["baseline_se_spread"] = spread(S["se"][sl])
        if "h_learned" in S:
            f["learned_spread_detr"] = spread(detrend_tile(S["h_learned"][sl]))
        # truths (never used by the cheap ranker)
        h = X["afm"][sl]
        f["afm_valid"] = float(np.isfinite(h).mean())
        f["truth_relief"] = spread(detrend_tile(h))  # local roughness (per-tile plane removed)
        f["truth_relief_raw"] = spread(h)  # teammate definition (no per-tile plane)
        if "afm_trace" in X:
            d = X["afm"][sl] - X["afm_trace"][sl]
            f["trace_retrace_mad"] = float(np.nanmedian(np.abs(d - np.nanmedian(d))))
        for k in X:
            if k.startswith("eds_"):
                f["truth_" + k] = float(np.nanmean(X[k][sl]))
                f["truth_" + k + "_std"] = float(np.nanstd(X[k][sl]))
        if "stiffness" in X:
            st = np.log(X["stiffness"][sl])
            f["truth_soft_frac"] = float(np.mean(st < np.nanmedian(np.log(X["stiffness"])) - 0.5))
            f["truth_stiff_std"] = float(np.nanstd(st))
        rows.append(f)
    return rows
