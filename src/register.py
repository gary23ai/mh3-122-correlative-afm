"""Independent registration check: do not trust vendor/nominal placement silently.

Convention: sem_xy = a * native_xy + (tx, ty)   (isotropic scale, rotation 0 deg).

AFM -> SEM: maximise masked NCC between *edge-strength* images, |grad SE| on the
SEM grid vs |grad AFM height| warped into it. Rationale: SE edge contrast is
dominated by local slope (edge effect), so |grad SE| ~ |grad z|; and we do NOT
register on BSD, which is the predictor we later validate (that would leak).
Wire (SE is mostly material contrast, no BSD): global template matching of the
AFM height against SE intensity, cross-checked against the EDS Cu map; the two
independent channels must agree.

EDS -> SEM: translation search between the smoothed EDS map and the SE image at
EDS resolution (the brass inclusion / wire Cu channels dominate both).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.feature import match_template
from skimage.registration import phase_cross_correlation


def fill(img):
    return np.nan_to_num(img, nan=float(np.nanmedian(img)))


def edge(img, sigma):
    g = gaussian_filter(fill(img), sigma)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def hp(img, sigma):
    a = fill(img)
    return a - gaussian_filter(a, sigma)


def warp_into(native, out_shape, T, order=1):
    """Resample a native-grid image into the target grid: out[y,x]=native[(y-ty)/a,(x-tx)/a]."""
    yy, xx = np.mgrid[: out_shape[0], : out_shape[1]].astype("f8")
    return map_coordinates(native, [(yy - T["ty"]) / T["a"], (xx - T["tx"]) / T["a"]],
                           order=order, mode="constant", cval=np.nan)


def sample_at(img, T, shape, order=1, prefilter_sigma=None):
    """Sample an SEM-grid image at the positions of a native (AFM) grid of `shape`."""
    if prefilter_sigma:
        img = gaussian_filter(fill(img), prefilter_sigma)
    rr, cc = np.mgrid[: shape[0], : shape[1]].astype("f8")
    return map_coordinates(img, [T["a"] * rr + T["ty"], T["a"] * cc + T["tx"]], order=order,
                           mode="constant", cval=np.nan)


def ncc(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 200:
        return float("nan")
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30))


def masked_search(fixed, moving, T0, scales, min_overlap=0.5):
    """For each scale (relative to T0.a, centre fixed) find translation by masked FFT NCC."""
    rows, best = [], None
    hn, wn = moving.shape
    fm = np.ones(fixed.shape, bool)
    n_ref = None
    for s in scales:
        a = T0["a"] * s
        cy, cx = T0["ty"] + T0["a"] * (hn - 1) / 2, T0["tx"] + T0["a"] * (wn - 1) / 2
        T = dict(a=a, ty=cy - a * (hn - 1) / 2, tx=cx - a * (wn - 1) / 2)
        w = warp_into(moving, fixed.shape, T)
        wm = np.isfinite(w)
        n_ref = n_ref or wm.sum()
        sh = phase_cross_correlation(fixed, np.nan_to_num(w), reference_mask=fm, moving_mask=wm,
                                     overlap_ratio=min_overlap)
        sh = np.asarray(sh[0] if isinstance(sh, tuple) else sh, float)
        T2 = dict(a=a, ty=T["ty"] + sh[0], tx=T["tx"] + sh[1])
        w2 = warp_into(moving, fixed.shape, T2)
        ov = np.isfinite(w2).sum() / max(n_ref, 1)
        r = ncc(fixed, w2) if ov >= min_overlap else float("nan")
        rows.append(dict(scale=float(s), ty=float(T2["ty"]), tx=float(T2["tx"]), ncc=r, overlap=float(ov)))
        if np.isfinite(r) and (best is None or r > best[1]):
            best = (T2, r)
    return best, rows


def _score(fixed, moving, T):
    return ncc(fixed, warp_into(moving, fixed.shape, T))


def strip_edge(afm, sigma, strip):
    """Edge map of the AFM restricted to a calibration strip of rows [r0, r1); NaN elsewhere
    (border rows dropped so the fill value cannot create a fake edge)."""
    if strip is None:
        return edge(afm, sigma)
    r0, r1 = strip
    a = np.full_like(afm, np.nan)
    a[r0:r1] = afm[r0:r1]
    e = edge(a, sigma)
    pad = int(np.ceil(3 * sigma)) + 1
    out = np.full_like(e, np.nan)
    out[r0 + pad:r1 - pad] = e[r0 + pad:r1 - pad]
    return out


def register_afm(N, strip=None):
    """Return (T_refined, report). strip=(r0, r1): use ONLY those AFM rows (a calibration line-scan
    strip) for registration, so the blind replay never depends on the rest of the AFM map."""
    rep = dict(field=N.name, nominal=dict(N.nominal), strip_rows=list(strip) if strip else None)
    if N.name == "wire":
        return _register_wire(N, rep, strip)
    sig_um = 0.08
    fixed = edge(N.se, max(sig_um / N.sem_px_um, 1.0))
    moving = strip_edge(N.afm, max(sig_um / N.afm_px_um, 1.0), strip)
    starts = {"nominal": N.nominal}
    if "vendor" in N.extra:
        starts["vendor"] = N.extra["vendor"]
    rep["start_ncc"] = {k: _score(fixed, moving, T) for k, T in starts.items()}
    best = None
    rep["landscape"] = {}
    for k, T0 in starts.items():
        b, rows = masked_search(fixed, moving, T0, np.linspace(0.92, 1.1, 10))
        # coarse wide pass (gross field-size errors)
        bw, roww = masked_search(fixed, moving, T0, np.linspace(0.75, 1.3, 12))
        rep["landscape"][k] = rows + roww
        for cand in (b, bw):
            if cand and (best is None or cand[1] > best[1]):
                best = (cand[0], cand[1], k)
    T, r, k = best
    rep["refined"] = dict(T, ncc=r, searched_from=k)
    rep["shift_vs_nominal_um"] = _shift_um(N, N.nominal, T)
    if "vendor" in N.extra:
        rep["shift_vs_vendor_um"] = _shift_um(N, N.extra["vendor"], T)
    rep["scale_vs_nominal"] = T["a"] / N.nominal["a"]
    rep["method"] = "masked NCC of |grad SE| vs |grad AFM| (predictor-independent)"
    return T, rep


def _shift_um(N, T1, T2):
    """Displacement of the AFM field centre between two transforms, in um."""
    c = (np.array(N.afm.shape) - 1) / 2
    p1 = np.array([T1["a"] * c[0] + T1["ty"], T1["a"] * c[1] + T1["tx"]])
    p2 = np.array([T2["a"] * c[0] + T2["ty"], T2["a"] * c[1] + T2["tx"]])
    return float(np.hypot(*(p2 - p1)) * N.sem_px_um)


def _register_wire(N, rep, strip=None):
    """Global template match on a 4x-binned grid, both against SE and against -Cu EDS."""
    b = 4
    se_c = N.se.reshape(N.se.shape[0] // b, b, -1, b).mean((1, 3))
    cu = N.eds["Cu"]  # 1000 px over same nominal 60 um -> 2000 grid at a=2
    cu_c = cu.reshape(cu.shape[0] // 2, 2, -1, 2).mean((1, 3))  # 500 grid, same as se_c
    res = {}
    for label, fixed, sign in (("SE", se_c, 1), ("EDS_Cu_inverted", cu_c, -1)):
        f = hp(gaussian_filter(fixed, 1.0), 25)
        out = []
        for s in np.linspace(0.8, 1.25, 10):
            n = int(round(N.afm.shape[0] * N.nominal["a"] / b * s))
            from scipy.ndimage import zoom
            t = hp(gaussian_filter(zoom(N.afm, n / N.afm.shape[0], order=1), 1.0), 25)
            r0 = 0
            if strip is not None:  # template = calibration strip rows only
                r0, r1 = int(strip[0] * n / N.afm.shape[0]), int(np.ceil(strip[1] * n / N.afm.shape[0]))
                t = t[r0:r1]
            for sg in (1, -1):
                m = match_template(f, sg * t)
                i = np.unravel_index(np.argmax(m), m.shape)
                out.append(dict(scale=float(s), sign=sg, ncc=float(m.max()), ty=float((i[0] - r0) * b),
                                tx=float(i[1] * b), n=n))
        out.sort(key=lambda d: -d["ncc"])
        res[label] = out[:5]
    se_best, cu_best = res["SE"][0], res["EDS_Cu_inverted"][0]
    agree_um = float(np.hypot(se_best["ty"] - cu_best["ty"], se_best["tx"] - cu_best["tx"]) * N.sem_px_um)
    a = N.nominal["a"] * se_best["scale"]
    T0 = dict(a=a, ty=se_best["ty"], tx=se_best["tx"])
    # refine on full-res grid: masked search with edge features around the template hit
    fixed = edge(N.se, 2.0)
    moving = strip_edge(N.afm, 1.0, strip)
    bref, rows = masked_search(fixed, moving, T0, np.linspace(0.96, 1.04, 5), min_overlap=0.8)
    T = bref[0] if bref else T0
    # The '60 um' AFM file: does it behave like a 20 um field?
    a60 = N.extra["afm60_labelled"]
    c60 = float(np.corrcoef(a60.ravel(), N.afm.ravel())[0, 1])
    rep.update(
        template_hits=res, se_vs_eds_agreement_um=agree_um,
        nominal_ncc=_score(fixed, moving, N.nominal),
        refined=dict(T, ncc=bref[1] if bref else float("nan"), searched_from="global template match"),
        shift_vs_nominal_um=_shift_um(N, N.nominal, T), scale_vs_nominal=T["a"] / N.nominal["a"],
        afm60_file_corr_with_afm20=c60,
        afm60_note=("file labelled 60 um correlates with the 20 um nested scan and matches SE/EDS only "
                    "at ~20 um field size; treated as mislabelled duplicate, 20 um file used as truth"),
        method="template matching vs SE and vs inverted Cu EDS (two independent channels), edge-NCC refine",
    )
    return T, rep


def register_eds(N):
    """Translation (+ saved scale) correction for EDS maps vs SE. Returns (T, report)."""
    if not N.eds or N.eds_nominal is None:
        return None, None
    T0 = N.eds_nominal
    key = "Cu"
    e = N.eds[key]
    # SE resampled to EDS grid positions (anti-aliased)
    shape = e.shape
    se_on_e = sample_at(N.se, T0, shape, prefilter_sigma=T0["a"] / 2)
    sign = -1 if N.name == "wire" else 1  # wire: Cu matrix dark in SE
    if N.name == "brass":  # inclusion is Cu- and Zn-poor: use total signal
        e = N.eds["Cu"] + N.eds["Zn"] * (N.eds["Cu"].std() / N.eds["Zn"].std())
    f = hp(gaussian_filter(fill(e), 1.0), 15)
    m = hp(se_on_e, 15) * sign
    valid = np.isfinite(se_on_e)
    sh = phase_cross_correlation(np.where(valid, m, 0), f, reference_mask=valid, moving_mask=np.ones_like(valid),
                                 overlap_ratio=0.5)
    sh = np.asarray(sh[0] if isinstance(sh, tuple) else sh, float)
    # moving(EDS) shifted by sh matches reference: EDS px p <-> SEM a*(p+sh)+t0.
    # The sign convention is verified empirically: keep whichever sign raises NCC.
    best = None
    for sg in (1, -1):
        T = dict(a=T0["a"], ty=T0["ty"] + sg * sh[0] * T0["a"], tx=T0["tx"] + sg * sh[1] * T0["a"])
        r = ncc(hp(sample_at(N.se, T, shape, prefilter_sigma=T0["a"] / 2), 15) * sign, f)
        if best is None or r > best[1]:
            best = (T, r)
    T = best[0]
    rep = dict(nominal_ncc=ncc(m, f), refined_ncc=best[1],
               shift_eds_px=sh.tolist(), shift_um=float(np.hypot(*sh) * T0["a"] * N.sem_px_um))
    return T, rep
