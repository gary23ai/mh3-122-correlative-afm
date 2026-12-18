"""Loaders for the FusionScope hackathon exports (open-format TIFF/JSON only).

Each loader returns a `Native` record that keeps every modality on its OWN
native grid plus the *nominal* (saved-coordinate) transform that maps AFM pixels
into the cheap SEM/BSD grid:

    sem_xy = a * afm_xy + (tx, ty)        (isotropic scale a, rotation 0 deg)

Nothing is silently re-aligned here; `register.py` estimates the correction.
Never executes or unpickles dataset content (.npy loaded with allow_pickle=False).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile


def _default_root():
    if os.environ.get("MH122_DATA"):
        return Path(os.environ["MH122_DATA"])
    if Path("/content/data/1.22/extracted").exists():
        return Path("/content/data/1.22/extracted")
    return Path(r"data/1.22/extracted")


DEFAULT_ROOT = _default_root()

BRASS = "FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass"
POLY = "FusionScope_Hackathon_Polymer_Dataset_20261202/FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer"
WIRE = "FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths/Wire_Dataset/data/Superconducting_Wire/AFM_SEM_EDS"


# BSD quadrant geometry: the exported NE/NW/SE/SW names carry no geometry in the metadata.
# src/orientation.py tests the 8 square symmetries; 'rot270' was chosen on BRASS ONLY (Fourier-height
# r vs AFM 0.62 vs -0.49 for the raw labels) and is applied unchanged to the polymer fields.
QUAD_ORIENT = os.environ.get("MH122_QUAD_ORIENT", "rot270")
_POS = {"NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1)}
_G = {"identity": ((1, 0), (0, 1)), "rot90": ((0, -1), (1, 0)), "rot180": ((-1, 0), (0, -1)), "rot270": ((0, 1), (-1, 0)),
      "flip_x": ((-1, 0), (0, 1)), "flip_y": ((1, 0), (0, -1)), "transpose": ((0, 1), (1, 0)), "antitranspose": ((0, -1), (-1, 0))}


def orient_quadrants(q, name=None):
    """Reassign [NE, NW, SE, SW] so the signal stored under label L is treated as coming from g(pos(L))."""
    g = _G[name or QUAD_ORIENT]
    names = ["NE", "NW", "SE", "SW"]
    inv = {v: k for k, v in _POS.items()}
    out = [None] * 4
    for i, L in enumerate(names):
        x, y = _POS[L]
        out[names.index(inv[(g[0][0] * x + g[0][1] * y, g[1][0] * x + g[1][1] * y)])] = q[i]
    return out


@dataclass
class Native:
    name: str
    sem_px_um: float
    se: np.ndarray  # SE image on cheap grid
    quadrants: list | None  # [NE, NW, SE, SW] on cheap grid (None for wire)
    afm: np.ndarray  # leveled AFM height (um), native AFM grid
    afm_px_um: float
    nominal: dict  # dict(a, ty, tx): AFM px -> SEM px
    eds: dict = field(default_factory=dict)  # element -> map on its own grid
    eds_nominal: dict | None = None  # dict(a, ty, tx): EDS px -> SEM px
    mech: dict = field(default_factory=dict)  # FIRE maps on AFM grid
    afm_trace: np.ndarray | None = None  # trace channel (artifact check)
    extra: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


def tif(p):
    return tifffile.imread(str(p)).astype("f8")


def js(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def plane_level(h):
    """Best-fit plane removal then per-line median (standard AFM leveling)."""
    h = h.astype("f8").copy()
    m = np.isfinite(h)
    yy, xx = np.mgrid[: h.shape[0], : h.shape[1]]
    A = np.c_[xx[m], yy[m], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(A, h[m], rcond=None)
    h -= c[0] * xx + c[1] * yy + c[2]
    h -= np.nanmedian(h, axis=1, keepdims=True)
    return h


# --------------------------------------------------------------------- brass
def load_brass(root=None):
    d = Path(root or DEFAULT_ROOT) / BRASS
    s = d / "SEM_BSD_AFM"
    q = orient_quadrants([tif(s / f"bsd_{k}.tif") for k in ("NE", "NW", "SE", "SW")])
    ra = js(d / "metadata/registration_assessment.json")
    afm_f, sem_f = ra["afm_frame"], ra["sem_frame"]
    sem_px = (sem_f["xEnd"] - sem_f["xStart"]) / 999
    sem_py = (sem_f["yEnd"] - sem_f["yStart"]) / 999
    afm_px = (afm_f["xEnd"] - afm_f["xStart"]) / 499
    a = afm_px / sem_px
    nominal = dict(a=a, ty=(afm_f["yStart"] - sem_f["yStart"]) / sem_py,
                   tx=(afm_f["xStart"] - sem_f["xStart"]) / sem_px)
    vt = js(d / "metadata/cross_modal_registration.json")["afm_to_sem"]
    av = vt["native_pixel_scale_ratio_sem_per_afm_x"]
    vendor = dict(a=av, tx=vt["anchor_sem_xy_pixels"][0] - av * vt["anchor_afm_xy_pixels"][0],
                  ty=vt["anchor_sem_xy_pixels"][1] - av * vt["anchor_afm_xy_pixels"][1])
    # EDS: 90x90 over 40x40 um; nominal from saved extents
    em = js(d / "metadata/cross_modal_registration.json")["eds6_to_sem5"]
    ex, ey = em["eds_map_extent_um"]["x"], em["eds_map_extent_um"]["y"]
    e_px = (ex[1] - ex[0]) / 90
    eds_nom = dict(a=e_px / sem_px, tx=(ex[0] + e_px / 2 - sem_f["xStart"]) / sem_px,
                   ty=(ey[0] + e_px / 2 - sem_f["yStart"]) / sem_py)
    return Native(
        name="brass", sem_px_um=sem_px, se=tif(s / "sem_secondary_electron.tif"), quadrants=q,
        afm=plane_level(tif(s / "afm_height_retrace_processed.tif")), afm_px_um=afm_px,
        afm_trace=plane_level(tif(s / "afm_height_trace_processed.tif")),
        nominal=nominal,
        eds={"Cu": tif(d / "EDS/eds_Cu_element_map.tif"), "Zn": tif(d / "EDS/eds_Zn_element_map.tif")},
        eds_nominal=eds_nom,
        extra=dict(vendor=vendor,
                   vendor_sfs_height=tif(s / "height_shape_from_shading_processed.tif"),
                   vendor_composition=tif(s / "composition_processed.tif")),
        notes=dict(afm="processed retrace, plane+line leveled",
                   eds="stored Cu/Zn map intensity (not concentration), 90x90 / 40 um"),
    )


# ------------------------------------------------------------------- polymer
def load_polymer(root=None, area="fine"):
    d = Path(root or DEFAULT_ROOT) / POLY / f"{area}_area" / "SEM_BSD_AFM"
    sfx = "" if area == "fine" else "_broad"
    q = orient_quadrants([tif(d / f"bsd_{k}{sfx}.tif") for k in ("ne", "nw", "se", "sw")])
    se = tif(d / ("sem_se_7p5kV.tif" if area == "fine" else "sem_se_broad.tif"))
    mask = tif(d / ("afm_nominal_overlap_mask.tif" if area == "fine"
                    else "broad_area_afm_nominal_overlap_mask.tif")) > 0
    i, j = np.nonzero(mask)
    if area == "fine":
        h, ht = tif(d / "afm_topography_retrace_processed.tif"), tif(d / "afm_topography_trace_processed.tif")
        sem_um = 40.0
    else:
        h, ht = tif(d / "afm_topography_retrace.tif"), tif(d / "afm_topography_trace.tif")
        sem_um = 34.0594
    a = (j.max() - j.min()) / 499
    mech = {}
    if (d / "fire_stiffness_retrace.tif").exists():
        mech = dict(stiffness=tif(d / "fire_stiffness_retrace.tif"),
                    adhesion=tif(d / "fire_adhesion_retrace.tif"))
    return Native(
        name="polymer" if area == "fine" else "polymer_broad",
        sem_px_um=sem_um / 1000, se=se, quadrants=q,
        afm=plane_level(h), afm_px_um=21.9888 / 500, afm_trace=plane_level(ht),
        nominal=dict(a=a, ty=float(i.min()), tx=float(j.min())), mech=mech,
        notes=dict(afm="nominal saved-coordinate box; regionIsCorrelated=false",
                   eds="polymer EDS is noise-dominated (C/H not mapped) and is not used"),
    )


# ---------------------------------------------------------------------- wire
def load_wire(root=None):
    """Nb3Sn wire. Cheap grid = SE 60 um at 2000 px (30 nm, 2x binned from 4000).

    AFM: the file labelled 60 um correlates r=0.89 with the 20 um file and only
    matches the SE/EDS at a ~20 um field size (see register.py), so the 20 um
    nested scan is used as the AFM truth with its saved 20 um field size.
    """
    d = Path(root or DEFAULT_ROOT) / WIRE
    se4k = tif(d / "se_60um_4000px.tif")
    se = se4k.reshape(2000, 2, 2000, 2).mean((1, 3))
    sem_px = 60.0 / 2000
    j20 = js(d / "afm_topography_retrace_20um_500px.json")
    j60 = js(d / "se_60um_4000px.json")
    tx = (j20["region_origin_x_um"] - j60["region_origin_x_um"]) / sem_px
    ty = (j20["region_origin_y_um"] - j60["region_origin_y_um"]) / sem_px
    eds = {el: tif(d / f"eds_{el}_60um_1000px.tif") for el in ("Cu", "Nb", "Sn", "Ta")}
    return Native(
        name="wire", sem_px_um=sem_px, se=se, quadrants=None,
        afm=plane_level(tif(d / "afm_topography_retrace_20um_500px.tif")), afm_px_um=20.0 / 500,
        nominal=dict(a=(20.0 / 500) / sem_px, ty=ty, tx=tx),
        eds=eds, eds_nominal=dict(a=2.0, ty=0.5, tx=0.5),
        extra=dict(afm60_labelled=plane_level(tif(d / "afm_topography_retrace_60um_500px.tif")),
                   se_native=se4k),
        notes=dict(afm="20 um nested AFM (Auto-Saved Scan (2)); 60 um file is suspect",
                   eds="normalised stored EDS intensity 0..1"),
    )


LOADERS = dict(brass=load_brass, polymer=load_polymer, wire=load_wire,
               polymer_broad=lambda root=None: load_polymer(root, "broad"))
