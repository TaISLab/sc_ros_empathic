#!/usr/bin/env python3
"""Summary figure of the manipulability-factor limitation (curated dataset/).

Run from the repo root: python3 docs/plot_manipulability_problem.py
"""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUBJECTS = ["S01", "S02", "S03"]
CONDS = ["A_standalone", "B_baseline_m2", "C_jointsafety_m3",
         "D_manip_m3", "E_extended_m4"]
COLOR = dict(zip(CONDS, ["#999999", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]))
STYLE = dict(zip(CONDS, ["-", "-", "--", "-.", ":"]))
NBINS = 72


def load(subj, cond, stressed=True):
    for f in sorted(glob.glob("dataset/%s/%s_%s_*.csv" % (subj, subj, cond))):
        with open(f[:-4] + ".params.json") as fh:
            path = json.load(fh)["path"]
        if (path["radius"] > 0.07) == stressed:
            d = pd.read_csv(f)
            return d[d.lap >= 1], path
    raise FileNotFoundError((subj, cond, stressed))


def per_lap(d, path, col):
    # progress in the direction actually travelled, so left-to-right is time
    s = 1.0 - d.s_near if path["direction"] == "reverse" else d.s_near
    k = (s * NBINS).astype(int).clip(0, NBINS - 1)
    m = d[col].groupby(k).mean()
    return (m.index + 0.5) / NBINS, m.values


fig, ax = plt.subplots(3, 3, figsize=(13, 9.5), sharey="row")
for j, subj in enumerate(SUBJECTS):
    de, pe = load(subj, "E_extended_m4")
    x, w = per_lap(de, pe, "w_qr")
    low = w < w.min() + 0.25 * (w.max() - w.min())
    for a in (ax[0, j], ax[1, j]):
        for xi in x[low]:
            a.axvspan(xi - 0.5 / NBINS, xi + 0.5 / NBINS, color="#d62728",
                      alpha=0.10, lw=0)
        a.set_xlim(0, 1)

    for cond in CONDS[1:]:
        d, p = load(subj, cond)
        ax[0, j].plot(*per_lap(d, p, "w_qr"), color=COLOR[cond],
                      ls=STYLE[cond], lw=2, label=cond[0])
    dn, pn = load(subj, "E_extended_m4", stressed=False)
    ax[0, j].plot(*per_lap(dn, pn, "w_qr"), color="k", lw=1, alpha=0.5,
                  label="E nominal")
    ax[0, j].set_title(subj, fontweight="bold")

    for cond in ("D_manip_m3", "E_extended_m4"):
        d, p = load(subj, cond)
        ax[1, j].plot(*per_lap(d, p, "manip_h"), color=COLOR[cond], lw=1.8,
                      label=cond[0])
    ax[1, j].set_ylim(0, 1.05)
    ax[1, j].set_xlabel("progreso en la vuelta (media de 6 vueltas)")

    mins = [load(subj, c)[0].w_qr.min() for c in CONDS]
    bars = ax[2, j].bar([c[0] for c in CONDS], mins,
                        color=[COLOR[c] for c in CONDS])
    ax[2, j].bar_label(bars, fmt="%.4f", fontsize=8)
    if load(subj, "A_standalone")[1]["center"] != pe["center"]:
        bars[0].set_hatch("///")
    ax[2, j].set_ylim(0, 0.095)
    ax[2, j].set_xlabel("condición")

ax[0, 0].set_ylabel("manipulabilidad $w(q_r)$")
ax[1, 0].set_ylabel("factor de manipulabilidad\n(candidato humano)")
ax[2, 0].set_ylabel("mínimo $w(q_r)$ alcanzado")
ax[0, 2].legend(fontsize=8, ncol=2, frameon=False)
ax[1, 2].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle(
    "Colocación stressed: la manipulabilidad del robot no cambia al activar el factor (D, E)",
    fontsize=13, fontweight="bold")
fig.text(0.5, 0.005,
         "Sombreado: tramo de menor manipulabilidad (cuarto inferior del rango, E).  "
         "A rayada: geometría distinta a B-E.  Un ensayo por condición y voluntario.",
         ha="center", fontsize=9)
for a, t in zip(ax[:, 0], ["1. Misma curva con o sin factor",
                           "2. El factor penaliza en tramos donde w está subiendo (por revisar)",
                           "3. Mismo mínimo en B, C, D y E"]):
    a.text(0.0, 1.02 if a is not ax[0, 0] else 1.12, t, transform=a.transAxes,
           fontsize=10, color="#444444")
fig.tight_layout(rect=[0, 0.02, 1, 0.97])
fig.savefig("docs/fig_manipulabilidad_problema.png", dpi=170)
fig.savefig("docs/fig_manipulabilidad_problema.pdf")
