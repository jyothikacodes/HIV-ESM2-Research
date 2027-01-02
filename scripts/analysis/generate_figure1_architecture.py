#!/usr/bin/env python3
"""
Generate Figure 1: EXP-401 architecture schematic.

A dataflow schematic that annotates every tensor shape, states the rarity-biased
cross-attention logit in full, and plots the saturation of the rarity prior --
the detail Section 4.3 and Supplementary S3 depend on, which the previous
four-panel figure did not show.

Every shape, equation, count and parameter total on the figure is taken from the
manuscript (Sections 4.2-4.6, 5.1) and from src/models/joint_multidrug.py. The
script reads no data and fits nothing; it is a drawing, and is deterministic.

The canvas is laid out at the final print size, so every point size written here
is the point size on the page.

Outputs
    figures/methodology/fig1_architecture_schematic.pdf   (vector, for submission)
    figures/methodology/fig1_architecture_schematic.png   (600 dpi, for Word)

Usage
    python scripts/analysis/generate_figure1_architecture.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parents[2]
OUTDIR = REPO / "figures" / "methodology"
STEM = "fig1_architecture_schematic"

# Categorical slots 1-5 of the validated default palette, taken in fixed order.
BLUE = "#257de0"     # frozen ESM-2 inputs
ORANGE = "#f47230"   # drug conditioning and readout
AQUA = "#00b894"     # shared encoder
YELLOW = "#f2a600"   # rarity prior
MAGENTA = "#ee7fac"  # objective
INK = "#191919"
INK2 = "#5a5a5a"
RULE = "#b4b4b4"

FS_TITLE = 7.2
FS_BODY = 6.2
FS_SHAPE = 6.0
FS_SMALL = 5.8

UNIT_IN = 0.063                      # inches per canvas unit
XMAX, YMIN, YMAX = 100.0, 2.5, 134.0
LX, LW = 4.5, 43.0                   # dataflow column
RX, RW = 52.5, 43.0                  # annotation column
LC, RC = LX + LW / 2, RX + RW / 2
LSX, RSX = LX + LW - 1.1, RX + RW - 1.1
BYPASS, QLANE = 2.0, 50.0

GAP = 1.8
TOP = 132.0


def tint(hex_color: str, alpha: float) -> tuple[float, float, float]:
    """Composite `hex_color` at `alpha` over white, so the PDF carries no alpha."""
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def box(ax, x, y, w, h, color, *, lw=0.8, dashed=False, fill=0.10, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
        linewidth=lw, edgecolor=color, facecolor=tint(color, fill),
        linestyle=(0, (2.5, 1.8)) if dashed else "solid", zorder=z))


def title(ax, x, y, s, *, fs=FS_TITLE, color=INK):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold", zorder=5)


def body(ax, x, y, s, *, fs=FS_BODY, color=INK2, style="normal", ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, style=style,
            zorder=5, linespacing=1.5)


def eq(ax, x, y, s, *, fs=6.4):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=INK, zorder=5)


def shape(ax, x, y, s, color):
    ax.text(x, y, s, ha="right", va="center", fontsize=FS_SHAPE, color=color,
            fontfamily="DejaVu Sans Mono", fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=color, linewidth=0.5))


def arrow(ax, x1, y1, x2, y2, *, color=INK2, lw=0.8, head=True, dashed=False, z=1):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>" if head else "-", mutation_scale=6,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
        linestyle=(0, (2.5, 1.8)) if dashed else "solid", zorder=z))


def main() -> None:
    fig = plt.figure(figsize=(XMAX * UNIT_IN, (YMAX - YMIN) * UNIT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.axis("off")

    cur = TOP

    def place(h):
        nonlocal cur
        y = cur - h
        cur = y
        return y

    def step(d=GAP, x=LC):
        nonlocal cur
        arrow(ax, x, cur, x, cur - d)
        cur -= d

    # ------------------------------------------------------------ 1  sequence
    h = 6.6; y = place(h)
    box(ax, LX, y, LW, h, BLUE)
    title(ax, LC, y + h - 1.7, "Amino-acid sequence")
    body(ax, LC, y + 2.5, "protease L = 99  \u00b7  reverse transcriptase L = 240\n"
                          "protease padded to 240 \u00b7 boolean residue mask M")
    shape(ax, LSX, y + h - 1.7, "240", BLUE)
    step()

    # -------------------------------------------------------- 2, 3  frozen ESM-2
    for lab, shp in (("esm2_t33_650M_UR50D, last layer, per residue", "E: 240 x 1280"),
                     ("subtype B consensus, same protein, same encoder",
                      "E_ref: 240 x 1280")):
        h = 6.6; y = place(h)
        box(ax, LX, y, LW, h, BLUE, dashed=True)
        ax.text(LX + 1.7, y + h - 1.7, "\u2744", ha="center", va="center",
                fontsize=7.0, color=BLUE, zorder=6)
        title(ax, LC, y + h - 1.7, "Frozen ESM-2")
        body(ax, LC, y + 2.9, lab, fs=FS_SMALL)
        shape(ax, LSX, y + 1.4, shp, BLUE)
        if "consensus" not in lab:
            step()
    body(ax, LC, cur - 1.5, "computed once per sequence \u00b7 no gradient reaches ESM-2",
         fs=FS_SMALL, style="italic")
    arrow(ax, LC, cur - 2.6, LC, cur - 3.4)
    cur -= 3.4

    # ------------------------------------------------------ 4  residue inputs
    h = 6.6; y = place(h)
    box(ax, LX, y, LW, h, BLUE)
    title(ax, LC, y + h - 1.7, "Residue-level inputs")
    body(ax, LC, y + 2.5, "\u0394E = E \u2212 E_ref  (deviation from consensus)\n"
                          "m mutation indicator \u00b7 r train-fold rarity weight")
    shape(ax, LSX, y + h - 1.7, "240 x 1280", BLUE)
    step()

    # -------------------------------------------------------- 5  input projection
    h = 8.8; y = place(h)
    box(ax, LX, y, LW, h, AQUA)
    title(ax, LC, y + h - 1.7, "Input projection")
    eq(ax, LC, y + 4.5, r"$h^{(0)}=W_{\mathrm{pat}}E+W_{\mathrm{diff}}\Delta E"
                        r"+W_{\mathrm{mut}}m+e_{\mathrm{gene}}+\mathrm{PE}$")
    body(ax, LC, y + 1.9, "three linear projections, summed with a learned gene\n"
                          "embedding and a sinusoidal position encoding \u00b7 LayerNorm",
         fs=FS_SMALL)
    shape(ax, LSX, y + h - 1.7, "240 x 256", AQUA)
    step()

    # ---------------------------------------------------------- 6  transformer
    h = 7.6; y = place(h)
    box(ax, LX, y, LW, h, AQUA)
    title(ax, LC, y + h - 1.7, "1 \u00d7 transformer block")
    body(ax, LC, y + 2.7, "4-head masked self-attention \u2192 GELU feed-forward\n"
                          "FFN width 512 \u00b7 dropout 0.15 \u00b7 post-LayerNorm")
    shape(ax, LSX, y + h - 1.7, "h: 240 x 256", AQUA)
    step()

    # ---------------------------------------------------------- 7  masked mean
    h = 5.8; y = place(h)
    box(ax, LX, y, LW, h, AQUA)
    title(ax, LC, y + h - 1.7, "Masked mean pooling")
    body(ax, LC, y + 1.6, "padding excluded by M", fs=FS_SMALL)
    shape(ax, LSX, y + 1.5, "h_global: 256", AQUA)
    y_mm = y
    step()

    # ------------------------------------------------------- 8  cross-attention
    h = 9.2; y = place(h)
    box(ax, LX, y, LW, h, YELLOW, lw=1.6)
    title(ax, LC, y + h - 1.8, "Rarity-biased cross-attention")
    body(ax, LC, y + 4.3, "the 18 drug queries attend over the 240 residue\n"
                          "states, with a rarity prior on the attention logits")
    shape(ax, LSX, y + 1.4, "a: 18 x 240", YELLOW)
    y_xa = y + h - 2.0
    step()

    # ------------------------------------------------------ 9  attended context
    h = 5.8; y = place(h)
    box(ax, LX, y, LW, h, ORANGE)
    title(ax, LC, y + h - 1.7, "Attended context")
    body(ax, LC, y + 1.6, "residual LayerNorm on q_d + z, then a GELU FFN", fs=FS_SMALL)
    shape(ax, LSX, y + h - 1.7, "z_d: 18 x 256", ORANGE)
    step()

    # --------------------------------------------------------- 10  gated fusion
    h = 10.8; y = place(h)
    box(ax, LX, y, LW, h, ORANGE)
    title(ax, LC, y + h - 1.7, "Gated fusion")
    eq(ax, LC, y + 6.8, r"$g_d=\sigma(\mathrm{MLP}[z_d,\,h_{\mathrm{global}},\,q_d])$")
    eq(ax, LC, y + 4.8, r"$u_d=g_d\odot z_d+(1-g_d)\odot h_{\mathrm{global}}$")
    body(ax, LC, y + 2.2, "MLP 768 \u2192 128 \u2192 256 \u00b7 falls back on the whole-sequence\n"
                          "summary when few residues can explain the phenotype",
         fs=FS_SMALL)
    shape(ax, LSX, y + h - 1.7, "u_d: 18 x 256", ORANGE)
    y_gf = y + h / 2
    step()

    # ---------------------------------------------------------------- 11  trunk
    h = 7.4; y = place(h)
    box(ax, LX, y, LW, h, MAGENTA)
    title(ax, LC, y + h - 1.7, "Shared readout trunk on [ u_d , q_d ]")
    body(ax, LC, y + 3.4, "Linear 512 \u2192 256 \u00b7 LayerNorm \u00b7 GELU", fs=FS_SMALL)
    shape(ax, LSX, y + 1.4, "18 x 256", MAGENTA)
    y_tr = y + h - 1.8
    step()

    # ---------------------------------------------------------------- 12  heads
    h = 5.4; y = place(h)
    wsub = (LW - 2.0) / 2
    for i, lab in enumerate(("resistance logit", "log\u2081\u2080 fold change")):
        x0 = LX + i * (wsub + 2.0)
        box(ax, x0, y, wsub, h, MAGENTA)
        title(ax, x0 + wsub / 2, y + h - 1.8, lab, fs=6.6)
        shape(ax, x0 + wsub - 1.0, y + 1.5, "18", MAGENTA)
    step()

    # ----------------------------------------------------------------- 13  loss
    h = 13.5; y = place(h)
    box(ax, LX, y, LW, h, MAGENTA)
    title(ax, LC, y + h - 1.8, "Masked multi-task objective")
    eq(ax, LC, y + h - 4.3, r"$\mathcal{L}=\mathrm{mean}_d\,\mathrm{BCE}(\hat{y}_d,y_d)$",
       fs=6.2)
    eq(ax, LC, y + h - 6.4, r"$+\;0.5\cdot\mathrm{mean}_d\,\mathrm{SmoothL1}_{\beta=0.5}"
                            r"(\hat{y}_d^{\,\log_{10}FC},\,\log_{10}\max(FC_d,0.01))$",
       fs=6.2)
    cw2 = 1.15
    x0 = LC - (18 * cw2) / 2
    for i, obs in enumerate([1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1]):
        ax.add_patch(Rectangle((x0 + i * cw2, y + 3.6), cw2 * 0.8, 1.4,
                               facecolor=tint(MAGENTA, 0.55) if obs else "white",
                               edgecolor=MAGENTA, linewidth=0.4, zorder=4))
    body(ax, LC, y + 1.6,
         "one panel's 18 drug slots \u00b7 filled = measured, open = not measured\n"
         "105,228 cells = 5,846 \u00d7 18; 28,164 observed, 77,064 zero-gradient",
         fs=5.4, style="italic")
    y_bottom = y

    # ------------------------------------------- h_global bypass to the gate
    arrow(ax, LX, y_mm + 2.9, BYPASS, y_mm + 2.9, color=AQUA, lw=0.8, head=False)
    arrow(ax, BYPASS, y_mm + 2.9, BYPASS, y_gf, color=AQUA, lw=0.8, head=False)
    arrow(ax, BYPASS, y_gf, LX, y_gf, color=AQUA, lw=0.8)
    ax.text(BYPASS - 1.0, (y_mm + y_gf) / 2, "h_global", rotation=90, ha="center",
            va="center", fontsize=FS_SMALL, color=AQUA, fontfamily="DejaVu Sans Mono")

    # ================================================ right column - drug queries
    y = 112.0; h = 20.0
    box(ax, RX, y, RW, h, ORANGE, fill=0.055)
    title(ax, RC, y + h - 2.0, "Drug conditioning", fs=7.6)
    eq(ax, RC, y + h - 4.8, r"$q_d=e_{\mathrm{drug}}(d)+e_{\mathrm{class}}(c(d))$", fs=6.8)
    body(ax, RC, y + h - 7.0, "3 class embeddings", fs=FS_SMALL, style="italic")
    cy, cx0, cwid = y + 7.6, RX + 2.6, (RW - 5.2) / 3
    centres = []
    for i, (lab, n) in enumerate((("PI", 8), ("NRTI", 6), ("NNRTI", 4))):
        xc = cx0 + i * cwid + cwid / 2
        centres.append((xc, n))
        box(ax, xc - cwid / 2 + 1.0, cy, cwid - 2.0, 3.0, ORANGE, lw=0.7, fill=0.20)
        title(ax, xc, cy + 1.5, f"{lab}  ({n})", fs=6.4)
    dy, dw = y + 2.8, (RW - 5.2) / 18
    for i in range(18):
        ax.add_patch(Rectangle((cx0 + i * dw + 0.1, dy), dw - 0.2, 2.0,
                               facecolor=tint(ORANGE, 0.42), edgecolor=ORANGE,
                               linewidth=0.4, zorder=4))
    k = 0
    for xc, n in centres:
        for _ in range(n):
            arrow(ax, xc, cy, cx0 + k * dw + dw / 2, dy + 2.0, color=ORANGE,
                  lw=0.4, head=False, z=3)
            k += 1
    body(ax, RC, y + 1.5, "18 drug queries", fs=FS_SMALL, style="italic")
    shape(ax, RX + 12.5, y + 1.6, "Q: 18 x 256", ORANGE)

    # query lane: down the gutter, into cross-attention and into the trunk
    arrow(ax, RX, y + 1.6, QLANE, y + 1.6, color=ORANGE, lw=0.9, head=False)
    arrow(ax, QLANE, y + 1.6, QLANE, y_tr, color=ORANGE, lw=0.9, head=False)
    arrow(ax, QLANE, y_xa, LX + LW, y_xa, color=ORANGE, lw=0.9)
    arrow(ax, QLANE, y_tr, LX + LW, y_tr, color=ORANGE, lw=0.9)
    ax.text(QLANE + 1.0, (y_xa + y_tr) / 2, "q_d", rotation=90, ha="center",
            va="center", fontsize=FS_SMALL, color=ORANGE,
            fontfamily="DejaVu Sans Mono")

    # ================================================ right column - rarity inset
    y = 66.0; h = 42.0
    box(ax, RX, y, RW, h, YELLOW, lw=1.6, fill=0.055)
    title(ax, RC, y + h - 2.2, "The rarity-biased attention logit", fs=7.6)
    eq(ax, RC, y + h - 5.6, r"$a(d,p)=\mathrm{softmax}_p\,[\;q_d\cdot k_p\,/\,\sqrt{256}$",
       fs=6.8)
    eq(ax, RC, y + h - 8.4,
       r"$+\;\gamma\,\log\,\mathrm{clip}(r_p,1,50)\cdot m_p\;+\;\mathrm{mask}_p\;]$",
       fs=6.8)
    for i, (lab, gloss, col) in enumerate((
            ("content", "query\u2013key similarity", AQUA),
            ("rarity prior", "up-weights uncommon residues", YELLOW),
            ("padding mask", "\u2212\u221e outside the sequence", INK2))):
        yy = y + h - 11.6 - i * 2.2
        ax.plot([RX + 2.4, RX + 4.0], [yy, yy], color=col, lw=1.8,
                solid_capstyle="round", zorder=5)
        ax.text(RX + 4.8, yy, f"{lab} \u2014 {gloss}", ha="left", va="center",
                fontsize=FS_SMALL, color=INK2, zorder=5)
    body(ax, RC, y + h - 20.6,
         "\u03b3 is a single learned scalar, initialised at 0.5;\n"
         "r is estimated on training sequences only.", fs=FS_SMALL)

    ia = fig.add_axes([(RX + 5.6) / XMAX, (y + 3.6 - YMIN) / (YMAX - YMIN),
                       (RW - 9.0) / XMAX, 13.0 / (YMAX - YMIN)])
    f = np.linspace(0.0, 0.25, 600)
    ia.plot(f * 100, np.log(np.clip(1.0 / (f + 1e-6), 1.0, 50.0)), color=YELLOW,
            lw=1.4, solid_capstyle="round", zorder=3)
    ia.axvspan(0, 2.0, color=tint(YELLOW, 0.18), lw=0, zorder=1)
    ia.axhline(math.log(50), color=RULE, lw=0.6, ls=(0, (2.5, 1.8)), zorder=2)
    ia.text(24.4, math.log(50) - 0.10, "ceiling  log 50 = 3.91", fontsize=5.2,
            color=INK2, va="top", ha="right")
    ia.text(3.2, 1.10, "f \u2264 2%: every substitution\nshares the ceiling",
            fontsize=5.2, color=INK2, va="bottom")
    ia.set_xlim(0, 25); ia.set_ylim(0.8, 4.4)
    ia.set_xlabel("training frequency f of the residue (%)", fontsize=5.4,
                  color=INK2, labelpad=1.2)
    ia.set_ylabel("log clip(r, 1, 50)", fontsize=5.4, color=INK2, labelpad=1.2)
    ia.tick_params(labelsize=5.0, colors=INK2, length=1.8, pad=1.0, width=0.5)
    for s in ("top", "right"):
        ia.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ia.spines[s].set_color(RULE); ia.spines[s].set_linewidth(0.5)
    ia.set_facecolor("white")

    arrow(ax, LX + LW, y_xa - 2.0, RX, y + 6.0, color=YELLOW, lw=1.0)

    # ================================================ right column - comparators
    y = y_bottom; h = 54.0
    box(ax, RX, y, RW, h, INK2, lw=0.7, fill=0.03)
    title(ax, RC, y + h - 2.4, "Matched comparators", fs=7.6)
    body(ax, RC, y + h - 5.0, "evaluated on the same folds, labels, seeds\n"
                              "and resampling units", fs=FS_SMALL, style="italic")
    rows = (
        ("EXP-401 joint  (this model)", "1,915,011",
         "shared encoder + drug queries + rarity cross-attention", YELLOW),
        ("Shared no-drug control", "1,260,068",
         "the same encoder and pooling, then 18 plain linear\n"
         "heads \u2014 no drug queries, no cross-attention", AQUA),
        ("M01 per-drug baseline", "1,558,788 \u00d7 18  =  28.06 M",
         "one separate network per drug; no parameter is\nshared across drugs", BLUE),
        ("EXP-402 variant  (supplementary)", "2,112,646",
         "4 rarity heads of width 64; \u03b3 becomes a vector\n"
         "initialised (0, 0.25, 0.5, 1.0); mean \u2016 max pooling", MAGENTA),
    )
    yy = y + h - 10.4
    for lab, params, note, col in rows:
        ax.plot([RX + 2.2, RX + 2.2], [yy - 5.2, yy + 1.2], color=col, lw=1.8,
                solid_capstyle="round", zorder=5)
        ax.text(RX + 3.6, yy + 0.7, lab, ha="left", va="center", fontsize=6.5,
                color=INK, fontweight="bold", zorder=5)
        ax.text(RX + 3.6, yy - 1.6, params, ha="left", va="center", fontsize=5.9,
                color=INK, fontfamily="DejaVu Sans Mono", zorder=5)
        ax.text(RX + 3.6, yy - 4.1, note, ha="left", va="center", fontsize=FS_SMALL,
                color=INK2, zorder=5, linespacing=1.45)
        yy -= 11.0
    body(ax, RC, y + 2.6, "the frozen ESM-2 650M backbone is not counted",
         fs=FS_SMALL, style="italic")

    fig.savefig(OUTDIR / f"{STEM}.pdf", format="pdf", facecolor="white")
    fig.savefig(OUTDIR / f"{STEM}.png", dpi=600, facecolor="white")
    plt.close(fig)
    for ext in ("pdf", "png"):
        p = OUTDIR / f"{STEM}.{ext}"
        print(f"wrote {p.relative_to(REPO)}  ({p.stat().st_size:,} bytes)")
    print(f"canvas {XMAX * UNIT_IN:.2f} x {(YMAX - YMIN) * UNIT_IN:.2f} in")


if __name__ == "__main__":
    main()
