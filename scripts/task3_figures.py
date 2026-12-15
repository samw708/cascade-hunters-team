"""Task 3 figures (Owner D). Writes PNGs to figures/task3/ (gitignored).

Plot 1  figures/task3/qmc_solver_strain_temp.png
  (a) pinned windows [start, reset] for k = 0, 1, 2: CT-QMC #2 (no strain, 11.6 K), IPT eps = 4..10
      at theta 1.04/1.06 (w0/w1 0.8, 11.6 K), CT-QMC #3 (0.15 % strain) and, if runs/ exists, the two
      6 K IPT sweeps next to their shipped 11.6 K cascades, with missing fillings and reset brackets.
  (b) qmc_baseline_check(): QMC #2 scored through the kit's Baseline against all 86 IPT cascades.

Every number comes from ch_team.realdata at run time; nothing is typed in by hand.
Run:  ./.venv/bin/python scripts/task3_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ch_team import realdata as rd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "task3"
THR = 4.0
NU_MAX = 3.0                       # intervals k = 0, 1, 2 only; k = 3 is censored on the IPT grid
RUNS_6K = (("th1.06_eps6_T6", "th1.06_xi10_eps6", "θ 1.06°, ε 6, w0/w1 0.8"),
           ("th1.06_w0.7_eps4_T6", "th1.06_w0.7_xi10_eps4", "θ 1.06°, ε 4, w0/w1 0.7"))
EXPECTED_NU = np.round(np.arange(0, 3.8001, 0.1), 2)

# validated palette (dataviz reference, light mode): categorical orange / aqua / violet pass all-pairs
# CVD and normal-vision checks; contrast < 3:1 for orange/aqua is relieved by direct row labels.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_QMC, C_IPT, C_STRAIN, C_6K = INK, "#f47230", "#00b894", "#6a4ce2"
W0W1_RAMP = {0.7: "#84b9f3", 0.8: "#257de0", 0.9: "#0f4a96"}    # sequential blue: w0/w1 is ordinal

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "figure.dpi": 110})


def _windows(nu, w, A):
    """Raw pinned windows (fragments kept) whose centre lies in nu < NU_MAX."""
    return [x for x in rd.pinned_windows(nu, w, A, thr=THR) if 0.5 * (x["start"] + x["reset"]) < NU_MAX]


def _reset_brackets(nu, w, A):
    """(last pinned nu, first unpinned nu) at every pinned -> unpinned step; the true reset lies inside."""
    sel = np.abs(w) <= 60
    pin = np.abs(w[sel][np.argmax(A[:, sel], axis=1)]) < THR
    return [(float(nu[i]), float(nu[i + 1])) for i in range(len(nu) - 1) if pin[i] and not pin[i + 1]]


def _rows():
    """Rows of panel (a), top to bottom: dict(label, windows, color, style, extra)."""
    rows = []
    nu, w, A = rd._load_qmc_file(rd.QMC_REF)
    pos = nu >= 0
    rows.append(dict(label="CT-QMC #2  ·  no strain, 11.6 K", wins=_windows(nu[pos], w, A[pos]),
                     color=C_QMC, group="qmc"))
    for e in rd.EPS_GRID:
        for t in rd.THETAS:
            rows.append(dict(label=f"IPT  ε = {e}" if t == rd.THETAS[0] else None, theta=t,
                             wins=_windows(*rd._ipt(f"th{t}_xi10_eps{e}")), color=C_IPT, group="ipt",
                             eps=e))
    nu, w, A = rd._load_qmc_file(rd.STRAIN_REF)
    pos = nu >= 0
    rows.append(dict(label="CT-QMC #3  ·  0.15 % strain, 11.6 K", wins=_windows(nu[pos], w, A[pos]),
                     color=C_STRAIN, group="strain"))

    have_runs = all((ROOT / "runs" / d).is_dir() for d, _, _ in RUNS_6K)
    if have_runs:
        from cascade_hunters._pseudoexp import TheoryCascade
        for d, shipped, desc in RUNS_6K:
            t11 = rd._ipt(shipped)
            t6 = TheoryCascade.load(str(ROOT / "runs" / d))
            A6 = t6.Af + t6.Ac
            missing = [float(x) for x in EXPECTED_NU if x not in set(np.round(t6.nu, 2)) and x < NU_MAX]
            rows.append(dict(label=f"IPT 11.6 K  ·  {desc}", wins=_windows(*t11), color=C_IPT, group="pair"))
            rows.append(dict(label=f"IPT 6 K  ·  {desc}", wins=_windows(t6.nu, t6.w, A6), color=C_6K,
                             group="6k", missing=missing,
                             brackets=[b for b in _reset_brackets(t6.nu, t6.w, A6) if b[0] < NU_MAX]))
    return rows, have_runs


def panel_a(ax, bias):
    rows, have_runs = _rows()
    # y positions: IPT theta pairs share one labelled slot; groups separated by a gap
    y, ys, labels, prev = 0.0, [], [], None
    for r in rows:
        if prev is not None:
            if r["group"] == "ipt" and r.get("theta") == rd.THETAS[1]:
                y += 0.36                                   # theta 1.06 just under theta 1.04
            else:
                y += 0.64 if prev["group"] == "ipt" and r["group"] == "ipt" else 1.0
                if r["group"] != prev["group"] and not (prev["group"] == "pair" and r["group"] == "6k"):
                    y += 0.55                               # gap between blocks; 11.6 K / 6 K pairs stay tight
        ys.append(y)
        if r["label"]:
            labels.append((y + (0.18 if r["group"] == "ipt" else 0.0), r["label"]))
        prev = r

    qmc_resets = [x["reset"] for x in rows[0]["wins"]]
    for k in (1, 2):
        ax.axvline(k, color=GRID, lw=0.8, zorder=0)
    for rs in qmc_resets:                               # QMC #2 resets as the reference
        ax.axvline(rs, color=INK, lw=0.6, ls=(0, (2, 2)), alpha=0.55, zorder=1)

    for r, yy in zip(rows, ys):
        lw = 3.2 if r["group"] == "ipt" else 5.0
        alpha = 0.55 if r.get("theta") == rd.THETAS[0] else 1.0
        for b in r.get("brackets", []):                 # 6 K reset brackets: true reset lies inside
            ax.add_patch(Rectangle((b[0], yy - 0.32), b[1] - b[0], 0.64, facecolor="none",
                                   edgecolor=C_6K, hatch="////", lw=0.0, alpha=0.45, zorder=1))
        for x in r["wins"]:
            ax.plot([x["start"], x["reset"]], [yy, yy], color=r["color"], lw=lw, alpha=alpha,
                    solid_capstyle="butt", zorder=3)
            ax.plot([x["reset"]] * 2, [yy - 0.3, yy + 0.3], color=r["color"], lw=1.2, alpha=alpha, zorder=3)
        for m in r.get("missing", []):
            ax.plot(m, yy, marker="x", ms=4.5, mew=1.1, color=INK2, zorder=4, ls="none")

    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    ax.tick_params(axis="y", length=0, labelsize=7.8)
    for tl, (_, lab) in zip(ax.get_yticklabels(), labels):
        tl.set_color(INK)
    ax.invert_yaxis()
    ax.set_xlim(0, NU_MAX)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_xlabel("filling ν")
    ax.spines["left"].set_visible(False)

    # per-interval bias annotations (IPT twins minus QMC #2, and strain minus no strain)
    sc = bias["strain_control"]
    top = ax.get_ylim()[1]
    for k in rd.INTERVALS:
        ax.text(k + 0.5, top - 0.35,
                f"k = {k}\nIPT−QMC  Δw {bias['delta_width'][k]:+.2f}, Δreset {bias['delta_reset'][k]:+.2f}\n"
                f"strain     Δw {sc['delta_width_strain'][k]:+.2f}, Δreset {sc['delta_reset_strain'][k]:+.2f}",
                ha="center", va="bottom", fontsize=6.8, color=INK2, linespacing=1.25)

    handles = [Line2D([], [], color=C_QMC, lw=4, label="CT-QMC #2 (reference)"),
               Line2D([], [], color=C_IPT, lw=3, alpha=0.55, label="IPT θ 1.04° (upper)"),
               Line2D([], [], color=C_IPT, lw=3, label="IPT θ 1.06° (lower)"),
               Line2D([], [], color=C_STRAIN, lw=4, label="CT-QMC #3, 0.15 % strain"),
               Line2D([], [], color=INK, lw=0.6, ls=(0, (2, 2)), label="QMC #2 resets")]
    if have_runs:
        handles += [Line2D([], [], color=C_6K, lw=4, label="IPT 6 K run"),
                    Line2D([], [], color=INK2, marker="x", ls="none", ms=4.5, label="non-converged ν"),
                    Patch(facecolor="none", edgecolor=C_6K, hatch="////", alpha=0.6, label="6 K reset bracket")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=4, fontsize=7,
              handlelength=2.2, columnspacing=1.4)
    ax.set_title("(a) Pinned windows (|ω| < 4 meV): IPT vs CT-QMC, strain and temperature",
                 loc="left", fontweight="bold", pad=42)
    if not have_runs:
        ax.text(0.0, -0.16, "6 K rows omitted: runs/ not found (gitignored solver output).",
                transform=ax.transAxes, fontsize=7, color=INK2)


def panel_b(ax, q):
    s = q["scores"]
    offs = {0.7: -0.22, 0.8: 0.0, 0.9: 0.22}
    true_eps = q["true_point"]["eps"]
    ax.axvspan(true_eps - 0.45, true_eps + 0.45, color="#f2f2f2", zorder=0, lw=0)
    ax.text(true_eps, 0.02, "true ε\n(QMC #2)", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=6.8, color=INK2)
    rng = np.random.default_rng(0)
    xpos = {}
    for wv, col in W0W1_RAMP.items():
        names = [n for n, v in s.items() if abs(v["w0w1"] - wv) < 1e-6]
        for n in names:                                  # remember each dot's jittered x for mark()
            xpos[n] = s[n]["eps"] + offs[wv] + rng.uniform(-0.05, 0.05)
        pts = [(xpos[n], s[n]["score"]) for n in names]
        x, yv = zip(*pts)
        ax.scatter(x, yv, s=22, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                   label=f"w0/w1 = {wv:g}  (n = {len(pts)})")

    def mark(name, text, xy_text, ha):
        """Ring a candidate and label it from a fixed spot in empty data space (no collisions)."""
        v = s[name]
        x0, y0 = xpos[name], v["score"]
        ax.scatter([x0], [y0], s=70, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)
        ax.annotate(text, (x0, y0), xytext=xy_text, fontsize=7, ha=ha, va="center", color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=4), zorder=5)

    b = q["best"]
    n = q["n_candidates"]
    bw = q["best_by_w0w1"]
    nm9 = bw[0.9]["cascade"]
    d89 = bw[0.8]["score"] - bw[0.9]["score"]
    mark(b["cascade"], f"best: θ {b['theta']:.2f}°, ε {b['eps']:g}, w0/w1 {b['w0w1']:g}  ·  "
                       f"r = {b['score']:.3f} (rank 1/{n})", (8.6, 0.703), "right")
    mark(nm9, f"best w0/w1 = 0.9: r = {bw[0.9]['score']:.3f}  (Δr vs 0.8 = {d89:.3f})", (8.6, 0.678), "right")
    for nm, yt in zip(rd.IPT_TWINS, (0.455, 0.425)):
        v = q["twin_ranks"][nm]
        mark(nm, f"true-ε twin θ {s[nm]['theta']:.2f}°: rank {v['rank']}/{n}, r = {v['score']:.3f}",
             (7.15, yt), "left")

    ax.set_xticks(list(rd.EPS_GRID))
    ax.set_xlim(min(rd.EPS_GRID) - 0.6, max(rd.EPS_GRID) + 0.6)
    ax.set_xlabel("ε of the IPT candidate (jittered by w0/w1)")
    ax.set_ylabel("Baseline correlation r with QMC #2")
    ax.set_ylim(top=0.715)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title(f"(b) A grid matcher reads QMC #2 as ε = {b['eps']:g}  ({n} IPT cascades, Baseline)",
                 loc="left", fontweight="bold")


def plot1():
    bias = rd.qmc_bias()
    q = rd.qmc_baseline_check()
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw=dict(width_ratios=[1.45, 1.0], wspace=0.22))
    panel_a(a, bias)
    panel_b(b, q)
    fig.text(0.01, -0.035,
             "θ ≈ 1.05°, w0/w1 = 0.8, 11.6 K, symmetric phase unless stated. Window edges halfway between pinned and "
             "unpinned points (IPT step 0.1, QMC step 0.025).\nΔ values: IPT twins θ 1.04/1.06° ε 6 minus QMC #2; "
             "QMC #3 minus QMC #2. (b): QMC A_tot rendered as the f channel through cascade_hunters.baseline.",
             fontsize=6.5, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "qmc_solver_strain_temp.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("wrote", plot1().relative_to(ROOT))
    sys.exit(0)
