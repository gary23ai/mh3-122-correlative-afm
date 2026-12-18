"""Cheap-only, self-calibrating registration inside the blind replay (no AFM calibration scan).

The policy starts from the placement a user actually has: the vendor transform (brass) or the nominal stage
metadata (others), which are 2.6-19.6 um off. It ranks tiles with the physics BSD ranker (wire: SE spread)
computed under its CURRENT placement estimate. After each paid AFM tile, it re-registers using ONLY the paid
tiles: the edge map |grad AFM| of each revealed tile (computed inside that tile, borders trimmed) is template-
matched against |grad SE| in a window around its predicted position. The per-tile NCC maps are summed over all
paid tiles and over a scale grid, and the placement is updated when the joint peak is significant (robust
z >= Z0, Z0 frozen a priori). The remaining tiles are then re-ranked under the new placement.

Nothing unpaid is used: no full-AFM registration, no strip, no BSD in registration. Scoring (3 of the true top-5)
happens after the episode, on the same universe of tiles as the headline (oracle-eligible tiles).

    python src/selfreg.py [--fields ...] [--procs 4]   -> results/selfreg.json, selfreg.md, fig_selfreg.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from skimage.feature import match_template

from features import bsd_gradients, detrend_tile, fourier_integrate, spread, stack_on_afm, tile_table, tiles
from fsio import LOADERS
from register import _shift_um, edge, fill, register_afm, sample_at

OUT = Path(__file__).resolve().parents[1] / "results"
FIELDS = ["brass", "polymer", "polymer_broad", "wire"]
Z0 = 6.0  # significance gate for accepting a re-registration (fixed before running; not tuned)
# Split-half consistency gate (rule written down and committed BEFORE it was run on any field, 2026-12-16 17:45 EST):
#   paid tiles are assigned alternately (purchase order 1,3,5,.. vs 2,4,6,..) to two halves, each with its own summed
#   NCC surface. The full-surface argmax T* is accepted only if (a) at least SPLIT_NMIN tiles are paid and (b) the
#   argmax of EACH half-surface (over all scales) lies within SPLIT_TOL_UM of T* (field-centre displacement).
#   No z threshold. Parameters fixed a priori, applied unchanged to all four fields.
SPLIT_NMIN = 4
SPLIT_TOL_UM = 1.0
GATE = "z"  # set by --gate {z, split}
SUF = ""
SCALES = np.linspace(0.94, 1.10, 9)
RADIUS_UM = {"brass": 8.0, "polymer": 8.0, "polymer_broad": 8.0, "wire": 25.0}  # search radius around start


def cheap_map(N):
    if N.quadrants is not None:
        gx, gy, _ = bsd_gradients(N.quadrants)
        return fourier_integrate(gx, gy, 25), "baseline_hfft_spread"
    return fill(N.se), "baseline_se_spread"


class Env:
    def __init__(self, name):
        self.name = name
        N = self.N = LOADERS[name]()
        self.T_oracle, _ = register_afm(N)
        self.T0 = N.extra.get("vendor", N.nominal)
        S, X = stack_on_afm(N, self.T_oracle)
        rows = tile_table(S, X)
        self.el = np.array([i for i, r in enumerate(rows) if r["support"] > 0.9 and r["afm_valid"] > 0.9])
        self.truth = np.array([rows[i]["truth_relief"] for i in self.el])
        self.top5 = set(np.argsort(-self.truth)[:5].tolist())
        self.tl = tiles(N.afm.shape)
        M, self.key = cheap_map(N)
        self.Mf = gaussian_filter(M, max(self.T0["a"] / 2, 0.5))  # anti-alias once
        wire = name == "wire"
        self.fixed = edge(N.se, 2.0) if wire else edge(N.se, max(0.08 / N.sem_px_um, 1.0))
        self.sig_afm = 1.0 if wire else max(0.08 / N.afm_px_um, 1.0)
        self.R = int(round(RADIUS_UM[name] / N.sem_px_um))
        self.P = self.R + 200
        self.fpad = np.pad(self.fixed, self.P, mode="constant", constant_values=float(np.median(self.fixed)))

    def scores(self, T):
        m = sample_at(self.Mf, T, self.N.afm.shape)
        s = np.array([spread(m[self.tl[i][2]]) for i in self.el])
        return np.where(np.isfinite(s), s, -np.inf)

    def scaled_T(self, s):
        hn, wn = self.N.afm.shape
        T0 = self.T0
        a = T0["a"] * s
        cy, cx = T0["ty"] + T0["a"] * (hn - 1) / 2, T0["tx"] + T0["a"] * (wn - 1) / 2
        return dict(a=a, ty=cy - a * (hn - 1) / 2, tx=cx - a * (wn - 1) / 2)

    def tile_maps(self, j):
        """NCC map (over shifts within +-R SEM px of the start placement) for paid tile j, per scale."""
        sl = self.tl[self.el[j]][2]
        z = detrend_tile(self.N.afm[sl].astype("f8"))
        e = edge(z, self.sig_afm)
        pad = int(np.ceil(3 * self.sig_afm)) + 1
        e = e[pad:-pad, pad:-pad]
        r0, c0 = sl[0].start + pad, sl[1].start + pad
        out, w = [], e.size
        for s in SCALES:
            T = self.scaled_T(s)
            t = zoom(e, T["a"], order=1)
            y = int(round(T["a"] * r0 + T["ty"])) - self.R + self.P
            x = int(round(T["a"] * c0 + T["tx"])) - self.R + self.P
            win = self.fpad[y:y + 2 * self.R + t.shape[0], x:x + 2 * self.R + t.shape[1]]
            if y < 0 or x < 0 or win.shape != (2 * self.R + t.shape[0], 2 * self.R + t.shape[1]) or t.std() < 1e-12:
                out.append(None)
                continue
            out.append(match_template(win, t).astype("f4"))
        return out, w


def robust_z(m):
    v = m[::4, ::4].ravel()
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-9
    return float((m.max() - med) / mad)


def _argmax_T(env, acc, wsum):
    best = None
    for k, m in enumerate(acc):
        if m is None:
            continue
        mm = m / wsum[k]
        i = np.unravel_index(int(np.argmax(mm)), mm.shape)
        if best is None or mm[i] > best[0]:
            best = (float(mm[i]), k, i, mm)
    if best is None:
        return None, None
    peak, k, (dy, dx), mm = best
    Ts = env.scaled_T(SCALES[k])
    return dict(a=Ts["a"], ty=Ts["ty"] + dy - env.R, tx=Ts["tx"] + dx - env.R), dict(peak=peak, k=k, mm=mm)


def episode(env, K, gate=None, register=True, prior="physics", z0=Z0):
    """gate: 'z' (robust-z >= z0), 'split' (split-half consistency), 'none'/False (always accept); True -> 'z';
    None -> module GATE."""
    gate = GATE if gate is None else ("z" if gate is True else ("none" if gate is False else gate))
    T = dict(env.T0)
    acc_h = [[None] * len(SCALES), [None] * len(SCALES)]
    wsum_h = [[0.0] * len(SCALES), [0.0] * len(SCALES)]
    sc = env.scores(T)
    order, trace = [], []
    acc = [None] * len(SCALES)
    wsum = [0.0] * len(SCALES)
    for step in range(min(K, len(env.el))):
        s_ = sc.copy()
        s_[order] = -np.inf
        s_ = np.where(np.isneginf(s_) & ~np.isin(np.arange(len(s_)), order), -1e30, s_)
        j = int(np.argmax(s_))
        order.append(j)
        upd = None
        if register:
            maps, w = env.tile_maps(j)
            h = (len(order) - 1) % 2
            for k, m in enumerate(maps):
                if m is not None:
                    acc[k] = m * w if acc[k] is None else acc[k] + m * w
                    wsum[k] += w
                    if gate == "split":
                        acc_h[h][k] = m * w if acc_h[h][k] is None else acc_h[h][k] + m * w
                        wsum_h[h][k] += w
            if len(order) >= 2:
                best = None
                for k, m in enumerate(acc):
                    if m is None:
                        continue
                    mm = m / wsum[k]
                    i = np.unravel_index(int(np.argmax(mm)), mm.shape)
                    if best is None or mm[i] > best[0]:
                        best = (float(mm[i]), k, i, robust_z(mm))
                if best is not None:
                    peak, k, (dy, dx), zz = best
                    Ts = env.scaled_T(SCALES[k])
                    cand = dict(a=Ts["a"], ty=Ts["ty"] + dy - env.R, tx=Ts["tx"] + dx - env.R)
                    upd = dict(peak=peak, z=zz, scale=float(SCALES[k]))
                    if gate == "split":
                        ok = len(order) >= SPLIT_NMIN
                        dh = []
                        for hh in (0, 1):
                            Th, _ = _argmax_T(env, acc_h[hh], wsum_h[hh])
                            dh.append(_shift_um(env.N, Th, cand) if Th is not None else np.inf)
                        ok = ok and max(dh) <= SPLIT_TOL_UM
                        upd["half_dist_um"] = [float(d) for d in dh]
                    else:
                        ok = gate == "none" or zz >= z0
                    if ok:
                        if _shift_um(env.N, cand, T) > 0.05 or abs(cand["a"] - T["a"]) > 1e-6:
                            T = cand
                            sc = env.scores(T)
                        upd["accepted"] = True
        trace.append(dict(step=step + 1, hit=int(j in env.top5),
                          err_um=_shift_um(env.N, T, env.T_oracle), upd=upd))
    c, b3 = 0, None
    for k, j in enumerate(order, 1):
        c += j in env.top5
        if c >= 3 and b3 is None:
            b3 = k
    # full purchase-priority vector: paid tiles in purchase order, then the rest by final-placement score
    pri = np.argsort(np.argsort(-np.where(np.isfinite(sc), sc, -1e30))).astype(float) + len(order)
    pri[order] = np.arange(len(order))
    return dict(b3=b3, final_err_um=trace[-1]["err_um"], trace=trace, T_final=T, order=[int(j) for j in order],
                priority=(-pri).tolist())


def run_field(name):
    t0 = time.time()
    env = Env(name)
    M = len(env.el)
    out = dict(M=M, random_expected=3 * (M + 1) / 6, prior_key=env.key,
               start_err_um=_shift_um(env.N, env.T0, env.T_oracle), Z0=Z0, radius_um=RADIUS_UM[name])
    # reference arms (same code path): oracle placement, start placement without registration
    T_keep = env.T0
    env.T0 = env.T_oracle
    out["oracle_static"] = episode(env, M, register=False)["b3"]
    env.T0 = T_keep
    out["no_registration"] = episode(env, M, register=False)["b3"]
    for label, gate in (("selfreg_gated", None), ("selfreg_ungated", "none")):
        e = episode(env, min(M, 40), gate=gate)
        e["T_final"] = {k: float(v) for k, v in e["T_final"].items()}
        e.pop("priority", None)
        out[label] = e
    out["seconds"] = time.time() - t0
    print(name, json.dumps({k: (v["b3"], round(v["final_err_um"], 2)) if isinstance(v, dict) else v
                            for k, v in out.items()}, default=float), flush=True)
    return name, out


def run_perturbed(job):
    """Robustness: start from the oracle placement displaced by `mag_um` in a random direction and scaled by
    a random factor in [0.97, 1.03]; 6 starts per (field, magnitude). Same gate, same code path."""
    name, mag_um, nstart = job
    env = Env(name)
    rng = np.random.default_rng(int(mag_um * 100) + len(name))
    hn, wn = env.N.afm.shape
    out = []
    for k in range(nstart):
        th = rng.uniform(0, 2 * np.pi)
        s = rng.uniform(0.97, 1.03)
        To = env.T_oracle
        a = To["a"] * s
        cy, cx = To["ty"] + To["a"] * (hn - 1) / 2, To["tx"] + To["a"] * (wn - 1) / 2
        d = mag_um / env.N.sem_px_um
        env.T0 = dict(a=a, ty=cy - a * (hn - 1) / 2 + d * np.sin(th), tx=cx - a * (wn - 1) / 2 + d * np.cos(th))
        e0 = episode(env, len(env.el), register=False)["b3"]
        e = episode(env, min(len(env.el), 30))
        out.append(dict(start_err_um=_shift_um(env.N, env.T0, To), no_reg=e0, selfreg=e["b3"],
                        final_err_um=e["final_err_um"], err5=e["trace"][4]["err_um"]))
    print(name, mag_um, json.dumps(out, default=float), flush=True)
    return name, mag_um, out


def perturbed_main(a):
    mags = {"brass": [1, 3, 6], "polymer": [1, 3, 6], "polymer_broad": [1, 3, 6], "wire": [3, 10, 20]}
    jobs = [(f, m, 6) for f in a.fields for m in mags[f]]
    with Pool(min(a.procs, len(jobs))) as p:
        res = p.map(run_perturbed, jobs)
    R = {}
    md = ["## Self-registration robustness: random start placements (6 per row; random direction, scale x[0.97,1.03])\n",
          "| field | start offset (um) | random | no registration: median [min-max] | self-registration: median [min-max] | "
          "final error median (um) | starts with final error < 1 um |",
          "|---|---|---|---|---|---|---|"]
    for name, m, out in res:
        R.setdefault(name, {})[str(m)] = out
        f = lambda key: [o[key] if o[key] is not None else 999 for o in out]
        nr, sr = f("no_reg"), f("selfreg")
        fe = [o["final_err_um"] for o in out]
        md.append(f"| {name} | {m} | - | {np.median(nr):.0f} [{min(nr)}-{max(nr)}] | {np.median(sr):.0f} [{min(sr)}-{max(sr)}] | "
                  f"{np.median(fe):.2f} | {sum(e < 1 for e in fe)}/{len(fe)} |")
    (OUT / f"selfreg_robust{SUF}.json").write_text(json.dumps(R, indent=1, default=float))
    (OUT / f"selfreg_robust{SUF}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def run_sens(name):
    """Gate sensitivity (Z0 grid, vendor/nominal start) and a 2x2-block bootstrap of the Z0=6 episode's saving.
    The bootstrap holds the realised purchase order fixed (an approximation for an adaptive policy)."""
    env = Env(name)
    K = min(len(env.el), 40)
    out = dict(M=len(env.el), z0={})
    for z0 in ((3.0, 4.0, 6.0, 8.0, 10.0, 1e9) if GATE == "z" else (6.0,)):
        e = episode(env, K, z0=z0)
        out["z0"][str(z0)] = dict(b3=e["b3"], final_err_um=e["final_err_um"])
        if z0 == 6.0:
            score = np.array(e["priority"])
    rows = [env.tl[i] for i in env.el]
    blk = np.array([r // 2 * 5 + c // 2 for r, c, _ in rows])
    ub = np.unique(blk)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = np.concatenate([np.flatnonzero(blk == b) for b in rng.choice(ub, len(ub), replace=True)])
        t = env.truth[idx] + rng.normal(0, 1e-9, len(idx))
        sc = score[idx] + rng.normal(0, 1e-9, len(idx))
        top = set(np.argsort(-t)[:5])
        c, cost = 0, np.nan
        for k, i in enumerate(np.argsort(-sc), 1):
            c += i in top
            if c >= 3:
                cost = k
                break
        boots.append(1 - cost / (3 * (len(idx) + 1) / 6))
    boots = np.array(boots)
    out["bootstrap_saving"] = dict(ci95=[float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                                   p_pos=float(np.nanmean(boots > 0)))
    print(name, json.dumps(out, default=float), flush=True)
    return name, out


def sens_main(a):
    with Pool(min(a.procs, len(a.fields))) as p:
        res = dict(p.map(run_sens, a.fields))
    (OUT / f"selfreg_sens{SUF}.json").write_text(json.dumps(res, indent=1, default=float))
    zs = ["3.0", "4.0", "6.0", "8.0", "10.0", "1000000000.0"] if GATE == "z" else ["6.0"]
    md = ["## Self-registration: gate sensitivity and block-bootstrap CI (vendor/nominal start)\n",
          "AFM tiles to 3 of top-5 for each gate threshold Z0 (inf = never re-register). The CI holds the realised Z0=6 "
          "purchase order fixed and resamples 2x2-tile blocks (2000 replicates).\n",
          "| field | Z0=3 | 4 | 6 (used) | 8 | 10 | inf (no reg.) | saving 95% CI (Z0=6) | P(saving>0) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in a.fields:
        r = res[n]
        cells = " | ".join(str(r["z0"][z]["b3"]) for z in zs) if GATE == "z" else f"{r['z0']['6.0']['b3']} (split gate) | - | - | - | - | -"
        ci = r["bootstrap_saving"]["ci95"]
        md.append(f"| {n} | {cells} | [{100 * ci[0]:.0f}%, {100 * ci[1]:.0f}%] | {r['bootstrap_saving']['p_pos']:.3f} |")
    (OUT / f"selfreg_sens{SUF}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="*", default=FIELDS)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--gate", choices=["z", "split"], default="z")
    a = ap.parse_args()
    global GATE, SUF
    GATE = a.gate
    SUF = "" if GATE == "z" else "_" + GATE
    if a.perturb:
        return perturbed_main(a)
    if a.sens:
        return sens_main(a)
    with Pool(min(a.procs, len(a.fields))) as p:
        res = dict(p.map(run_field, a.fields))
    OUT.mkdir(exist_ok=True)
    (OUT / f"selfreg{SUF}.json").write_text(json.dumps(res, indent=1, default=float))
    md = ["## Cheap-only self-registration inside the blind replay (no AFM calibration scan)\n",
          f"Start = vendor (brass) / nominal stage placement. Re-register from paid tiles only (gate: "
          f"{'z >= ' + str(Z0) if GATE == 'z' else f'split-half consistency, n >= {SPLIT_NMIN}, tol {SPLIT_TOL_UM} um'}). "
          "AFM tiles to find 3 of the true top-5; random = exact expectation.\n",
          "| field | M | start error (um) | random | no registration | self-registration (gated) | error after 5 / 10 / final tiles (um) | ungated | oracle placement (headline) | saved vs random (self-reg) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in a.fields:
        r = res[n]
        g = r["selfreg_gated"]
        tr = g["trace"]
        e = lambda k: f"{tr[min(k, len(tr)) - 1]['err_um']:.1f}"
        sv = f"{100 * (1 - g['b3'] / r['random_expected']):.0f}%" if g["b3"] else "-"
        md.append(f"| {n} | {r['M']} | {r['start_err_um']:.1f} | {r['random_expected']:.1f} | {r['no_registration']} | "
                  f"{g['b3']} | {e(5)} / {e(10)} / {g['final_err_um']:.1f} | {r['selfreg_ungated']['b3']} | "
                  f"{r['oracle_static']} | {sv} |")
    (OUT / f"selfreg{SUF}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for n in a.fields:
            tr = res[n]["selfreg_gated"]["trace"]
            ax[0].plot([t["step"] for t in tr], [t["err_um"] for t in tr], label=n)
            ax[1].plot([t["step"] for t in tr], np.cumsum([t["hit"] for t in tr]), label=n)
        ax[0].set(xlabel="AFM tiles paid", ylabel="placement error vs full-AFM registration (um)", yscale="symlog")
        ax[1].set(xlabel="AFM tiles paid", ylabel="true top-5 tiles found")
        ax[1].axhline(3, color="k", lw=0.5)
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(OUT / f"fig_selfreg{SUF}.png", dpi=130)
    except Exception as ex:  # noqa: BLE001
        print("fig failed", ex)


if __name__ == "__main__":
    main()
