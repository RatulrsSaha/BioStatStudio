"""Figures.

One `draw()` builds every chart from a FigureOptions object. The controls
panel edits that object, so what you see, what you export and what the SVG
contains can never drift apart.

Rule for multi-series charts: each selected column is a series, and the rows
are the categories. That keeps grouped bars, stacked bars, lines and areas
predictable from the sheet alone.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field, replace

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from scipy import stats

from . import significance

# Okabe-Ito: the standard colourblind-safe categorical set. It stays
# distinguishable under the common forms of colour blindness and in greyscale.
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]
TOL_BRIGHT = ["#4477AA", "#EE6677", "#228833", "#CCBB44",
              "#66CCEE", "#AA3377", "#BBBBBB", "#000000"]
TOL_MUTED = ["#332288", "#88CCEE", "#44AA99", "#117733",
             "#999933", "#DDCC77", "#CC6677", "#882255"]
WARM = ["#B23A48", "#D96C3F", "#E8A33D", "#F2D06B",
        "#8C2F39", "#C4623B", "#DD9A4E", "#F0C476"]
COOL = ["#1D3557", "#2A6F97", "#468FAF", "#61A5C2",
        "#89C2D9", "#A9D6E5", "#014F86", "#013A63"]
GREYS = ["#1A1A1A", "#4D4D4D", "#737373", "#969696",
         "#B0B0B0", "#C9C9C9", "#E0E0E0", "#F2F2F2"]

PALETTES = {
    "Okabe-Ito (colourblind safe)": OKABE_ITO,
    "Tol bright (colourblind safe)": TOL_BRIGHT,
    "Tol muted (colourblind safe)": TOL_MUTED,
    "Warm": WARM,
    "Cool": COOL,
    "Greyscale": GREYS,
}

# Sequential maps only. A rainbow scale invents boundaries that are not in the
# data and collapses in greyscale.
COLORMAPS = ["viridis", "cividis", "magma", "plasma", "Blues", "Reds",
             "Greens", "coolwarm", "RdBu_r"]

CHART_TYPES = [
    ("bar",            "Bar - vertical"),
    ("bar_h",          "Bar - horizontal"),
    ("bar_grouped",    "Bar - grouped"),
    ("bar_stacked",    "Bar - stacked"),
    ("box",            "Box plot"),
    ("violin",         "Violin plot"),
    ("column_scatter", "Column scatter"),
    ("histogram",      "Histogram"),
    ("pie",            "Pie"),
    ("donut",          "Donut"),
    ("line",           "Line"),
    ("area",           "Area"),
    ("xy",             "XY scatter with fit"),
    ("dose",           "Dose-response curve"),
    ("calibration",    "Calibration curve with unknown"),
]

# Standards, line, projection, result marker. Red is kept for the unknown.
CALIBRATION_COLORS = ["#1F4E9E", "#1A1A1A", "#D62728", "#D62728"]
NOTE_POS = {"auto": None, "upper left": (0.04, 0.96), "upper right": (0.62, 0.96),
            "lower left": (0.04, 0.30), "lower right": (0.62, 0.30)}
CHART_LABELS = dict(CHART_TYPES)

LEGEND_POS = {
    "best": "best", "upper right": "upper right", "upper left": "upper left",
    "lower left": "lower left", "lower right": "lower right",
    "outside right": "outside", "none": "none",
}


def blend(c1: str, c2: str, n: int) -> list[str]:
    """n colours fading from c1 to c2, for a graded series such as a dose range."""
    cmap = LinearSegmentedColormap.from_list("blend", [to_rgb(c1), to_rgb(c2)])
    if n <= 1:
        return [to_hex(cmap(0.5))]
    return [to_hex(cmap(i / (n - 1))) for i in range(n)]


def ramp(name: str, n: int) -> list[str]:
    """n colours sampled from a matplotlib colourmap."""
    import matplotlib.cm as cm
    cmap = cm.get_cmap(name) if hasattr(cm, "get_cmap") else None
    if cmap is None:
        import matplotlib
        cmap = matplotlib.colormaps[name]
    if n <= 1:
        return [to_hex(cmap(0.5))]
    return [to_hex(cmap(0.12 + 0.76 * i / (n - 1))) for i in range(n)]


@dataclass
class FigureOptions:
    kind: str = "bar"
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    colors: list[str] = field(default_factory=lambda: list(OKABE_ITO))
    labels: list[str] = field(default_factory=list)   # editable legend text
    error: str = "sem"                                # sem, sd, ci95, none
    show_points: bool = True        # a dot for every reading
    dot_color: str = "White"        # White, Black or Group colour
    error_column: str = ""          # sheet column used when error is "from column"
    show_values: bool = False
    point_size: float = 26.0
    bar_width: float = 0.62
    alpha: float = 1.0
    legend: bool = False
    legend_pos: str = "best"
    grid: bool = False
    despine: bool = True
    y_min: float | None = None
    y_max: float | None = None
    font_size: float = 11.0
    fit_line: bool = True
    ci_band: bool = True
    bins: int = 12
    pie_percent: bool = True
    line_marker: str = "o"
    line_width: float = 1.8
    style: str = "BioStat"          # or "Prism classic"
    annotation: str = ""            # free text placed inside the plot
    sig: str = "None"               # asterisks: None, vs control, or all pairs
    sig_data: str = "Normal, similar spread"
    sig_control: int = 0            # which group is the control
    sig_text: str = "Asterisks"     # or "P values"
    sig_brackets: bool = False      # brackets for "vs control" as well
    sig_ns: bool = False            # write "ns" where P is 0.05 or more
    sig_moves: dict = field(default_factory=dict)   # marks the user dragged, in points
    sig_key: bool = True            # explain the asterisks under the graph
    log_x: bool = False             # XY and line: plot (and fit) against log10 of X
    note: bool = True               # calibration: equation box inside the plot
    note_pos: tuple | None = None   # its top-left corner, in axes fractions
    legend_xy: tuple | None = None  # legend's lower-left corner after dragging


def _series_label(o: FigureOptions, i: int, fallback: str) -> str:
    if i < len(o.labels) and o.labels[i].strip():
        return o.labels[i]
    return fallback


def _place_legend(ax, o: FigureOptions):
    if not o.legend:
        return
    where = LEGEND_POS.get(o.legend_pos, "best")
    if o.kind == "calibration" and where not in ("none", "outside"):
        _calibration_legend(ax, o, where)
        return
    if where == "none":
        return
    handles, labels = _legend_entries(ax) if o.kind in ("calibration", "xy") \
        else ax.get_legend_handles_labels()
    if not handles:
        return
    if where == "outside":
        ax.legend(handles, labels, frameon=False, fontsize=o.font_size - 1,
                  loc="upper left", bbox_to_anchor=(1.02, 1.0))
    else:
        leg = ax.legend(handles, labels, frameon=False, fontsize=o.font_size - 1, loc=where)
        if o.kind == "xy":
            leg.set_in_layout(False)            # a long equation must not squeeze the plot


PRISM_NOTE = """Prism classic: bold sans-serif axis titles, ticks pointing out,
axes meeting at a visible corner, filled square markers and SD error bars."""


def _apply_prism(ax, o: FigureOptions):
    """Make a figure look like Prism's default output.

    Supervisors who have read Prism figures for twenty years find anything
    else distracting, so this is a presentation choice, not a statistical one.
    """
    ax.tick_params(direction="out", width=1.4, length=6, labelsize=o.font_size)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.6)
        ax.spines[side].set_color("black")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(o.font_size + 2)
    ax.yaxis.label.set_fontsize(o.font_size + 2)
    ax.title.set_fontweight("bold")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def _style(ax, o: FigureOptions, fig=None):
    swap = o.kind == "bar_h"
    if fig is not None:
        fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    if o.title:
        ax.set_title(o.title, fontsize=o.font_size + 2)
    if swap:
        ax.set_xlabel(o.ylabel, fontsize=o.font_size)
        ax.set_ylabel(o.xlabel, fontsize=o.font_size)
    else:
        ax.set_xlabel(o.xlabel, fontsize=o.font_size)
        ax.set_ylabel(o.ylabel, fontsize=o.font_size)
    ax.tick_params(labelsize=o.font_size - 1)
    if o.despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if o.grid:
        (ax.xaxis if swap else ax.yaxis).grid(True, alpha=0.3, linewidth=0.7)
        ax.set_axisbelow(True)
    if o.y_min is not None or o.y_max is not None:
        if swap:
            ax.set_xlim(o.y_min, o.y_max)
        else:
            ax.set_ylim(o.y_min, o.y_max)


def _err(x: np.ndarray, how: str) -> float:
    n = len(x)
    if n < 2 or how in ("none", "from column"):
        return 0.0
    sd = float(x.std(ddof=1))
    if how == "sd":
        return sd
    sem = sd / np.sqrt(n)
    return sem if how == "sem" else float(stats.t.ppf(0.975, n - 1) * sem)


def _jitter(n: int, width: float, seed: int) -> np.ndarray:
    return (np.random.default_rng(seed).random(n) - 0.5) * width


def _annotate(ax, xs, ys, o: FigureOptions, horizontal=False):
    if not o.show_values:
        return
    for x, y in zip(xs, ys):
        if horizontal:
            ax.annotate(f"{y:.3g}", (y, x), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=o.font_size - 2)
        else:
            ax.annotate(f"{y:.3g}", (x, y), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=o.font_size - 2)


def _legend_entries(ax):
    """Legend entries, standards first (matplotlib lists error bars last)."""
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(handles)),
                   key=lambda i: not hasattr(handles[i], "has_yerr"))
    return [handles[i] for i in order], [labels[i] for i in order]


def _calibration_legend(ax, o: FigureOptions, where: str):
    handles, labels = _legend_entries(ax)
    if where == "best":
        # The equation sits top left of a rising line, so the legend takes
        # the empty triangle on the other side.
        where = "lower right" if getattr(ax, "_rising", True) else "lower left"
    kw = dict(loc=where)
    if o.legend_xy is not None:
        kw = dict(loc="lower left", bbox_to_anchor=o.legend_xy, borderaxespad=0)
    ax.legend(handles, labels, fontsize=o.font_size - 2, frameon=True, framealpha=0.9,
              edgecolor="none", facecolor="white", handlelength=2.2, **kw)


def calibration_labels(setup, res) -> list[str]:
    """Legend text, rebuilt from the numbers every time they change."""
    from .calibration import conc_text
    out = [f"{setup.analyte} standards", f"Linear regression (R² {res.r2_text})"]
    if res.show_projection:
        out += [f"{setup.sample_name} projection",
                f"Calculated concentration = {conc_text(res.conc)} {setup.unit}".rstrip()]
        name = "A(corrected)" if (res.blank is not None or setup.already_corrected) else "A(sample)"
        out += [f"{name} = {res.corrected:.3f}"]
    return out


def calibration_note(setup, res) -> str:
    """The box inside the plot: equation, R squared, and the sample's result."""
    from .calibration import conc_text
    lines = [res.equation, f"R² {res.r2_text}"]
    if res.conc is not None:
        name = "A(corrected)" if (res.blank is not None or setup.already_corrected) else "A(sample)"
        lines += [f"{name} = {res.corrected:.3f}",
                  f"Concentration = {conc_text(res.conc)} {setup.unit}".rstrip()]
    return "\n".join(lines)


def _draw_calibration(ax, o: FigureOptions, setup, res):
    cols = [o.colors[i % len(o.colors)] for i in range(4)]
    auto = calibration_labels(setup, res)
    lab = [_series_label(o, i, t) for i, t in enumerate(auto)]
    marker = "s" if o.style == "Prism classic" else "o"
    size = np.sqrt(o.point_size + 22)

    # Limits first: the projection lines have to end exactly on the axes.
    shown = [res.corrected] if res.show_projection else []
    err = np.array([0.0 if not np.isfinite(sd) else
                    {"sd": sd, "sem": sd / np.sqrt(n), "none": 0.0,
                     "from column": 0.0}.get(
                        o.error, stats.t.ppf(0.975, max(n - 1, 1)) * sd / np.sqrt(n))
                    for sd, n in zip(res.y_sd, res.y_n)])
    ys = np.concatenate([res.y_mean - err, res.y_mean + err, shown])
    xs = np.concatenate([res.x, [res.conc] if res.show_projection else []])
    span = float(xs.max() - min(xs.min(), 0.0))
    x_lo, x_hi = min(xs.min(), 0.0) - 0.025 * span, xs.max() + 0.05 * span
    y_lo = 0.0 if ys.min() >= 0 else ys.min() - 0.08 * (ys.max() - ys.min())
    y_hi = ys.max() + 0.10 * (ys.max() - y_lo)
    y_lo = y_lo if o.y_min is None else o.y_min
    y_hi = y_hi if o.y_max is None else o.y_max
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    u = res.used
    ax.errorbar(res.x[u], res.y_mean[u], yerr=err[u] if err[u].any() else None, fmt=marker,
                color=cols[0], markersize=size, markeredgecolor="black", markeredgewidth=0.6,
                ecolor="black", elinewidth=1.0, capsize=3, zorder=4, alpha=o.alpha, label=lab[0])
    if (~u).any():
        ax.plot(res.x[~u], res.y_mean[~u], marker, color="none", markersize=size,
                markeredgecolor=cols[0], markeredgewidth=1.2, zorder=4,
                label="Zero standard (not fitted)")
    ends = np.array([min(res.x[u].min(), res.conc if res.show_projection else np.inf),
                     max(res.x[u].max(), res.conc if res.show_projection else -np.inf)])
    ax.plot(ends, res.intercept + res.slope * ends, "-", color=cols[1],
            linewidth=o.line_width, zorder=3, label=lab[1])
    if res.show_projection:
        dash = dict(linestyle=(0, (5, 3)), linewidth=1.3, color=cols[2], zorder=2)
        ax.plot([x_lo, res.conc], [res.corrected] * 2, label=lab[2], **dash)
        ax.plot([res.conc] * 2, [y_lo, res.corrected], **dash)
        ax.plot([res.conc], [res.corrected], "s", markersize=size + 3,
                markerfacecolor="none", markeredgecolor=cols[3], markeredgewidth=1.8,
                linestyle="none", zorder=5, label=lab[3])
        ax.plot([], [], " ", label=lab[4])           # a text-only legend line
    ax._rising = res.slope >= 0
    if o.note:
        x, y = o.note_pos or ((0.04, 0.96) if ax._rising else (0.62, 0.96))
        ax.text(x, y, calibration_note(setup, res), transform=ax.transAxes, ha="left",
                va="top", fontsize=o.font_size, linespacing=1.45, zorder=6, gid="cal_note",
                fontweight="bold" if o.style == "Prism classic" else "normal",
                bbox=dict(boxstyle="square,pad=0.25", facecolor="white",
                          edgecolor="none", alpha=0.85))


def _publication_font(fig):
    """Arial where it is installed (journals ask for it), else a lookalike."""
    from matplotlib import font_manager
    from matplotlib.text import Text
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in have]
    for t in fig.findobj(Text):
        t.set_fontfamily(fam)


def line_label(x, y) -> str:
    """Equation and R squared of the straight line through x and y."""
    from .calibration import equation_text, r2_text
    r = stats.linregress(x, y)
    return f"{equation_text(r.slope, r.intercept)},  R² {r2_text(r.rvalue ** 2)}"


def log_x(x) -> np.ndarray:
    """log10, with zero and below left out: they have no logarithm."""
    x = np.asarray(x, float)
    return np.log10(np.where(x > 0, x, np.nan))


def _draw_xy(ax, groups, o: FigureOptions, cols, xy: dict):
    """X against one or more Y columns, each with its fitted line.

    Replicates become mean and error bar, while the line is fitted to every
    single reading, which is what Prism does.
    """
    nx, x = groups[0]
    if o.log_x:
        x = log_x(x)
    marker = "s" if o.style == "Prism classic" else "o"
    size = o.point_size + 14
    if xy.get("replicates") and len(groups) > 2:
        block = np.array([y for _, y in groups[1:]], float)
        readings = [y[np.isfinite(y)] for y in block.T]
        keep = np.array([len(v) > 0 and np.isfinite(xv) for v, xv in zip(readings, x)])
        mean = np.array([v.mean() for v, k in zip(readings, keep) if k])
        err = np.array([_err(v, o.error) for v, k in zip(readings, keep) if k])
        if o.show_points:
            for y in block:
                ax.scatter(x, y, s=size * 0.3, color=cols[0], alpha=0.35, linewidth=0, zorder=2)
        ax.errorbar(x[keep], mean, yerr=err if err.any() else None, fmt=marker, color=cols[0],
                    markersize=np.sqrt(size), markeredgecolor="black", markeredgewidth=0.7,
                    ecolor="black", elinewidth=1.1, capsize=3.5, zorder=3, alpha=o.alpha,
                    label=_series_label(o, 0, "mean"))
        fits = [(np.tile(x, len(block)), block.ravel(), 1, _series_label(o, 1, ""))]
    else:
        fits = []
        for i, (ny, y) in enumerate(groups[1:]):
            only = len(groups) == 2
            ax.scatter(x, y, s=size, color=cols[i], edgecolor="black", marker=marker,
                       linewidth=0.7, zorder=3, alpha=o.alpha, label=_series_label(o, i, ny))
            fits.append((x, y, 1 if only else i, _series_label(o, 1, "") if only else None))
    for fx, fy, c, label in fits:
        ok = np.isfinite(fx) & np.isfinite(fy)
        fx, fy = fx[ok], fy[ok]
        n = len(fx)
        if not o.fit_line or n < 3 or len(np.unique(fx)) < 2:
            continue
        r = stats.linregress(fx, fy)
        xs = np.linspace(fx.min(), fx.max(), 200)
        fit = r.intercept + r.slope * xs
        color = cols[c % len(cols)]
        ax.plot(xs, fit, color=color, linewidth=1.8, zorder=2,
                label=label or line_label(fx, fy))
        if o.ci_band:
            se = np.sqrt(((fy - (r.intercept + r.slope * fx)) ** 2).sum() / (n - 2))
            sxx = ((fx - fx.mean()) ** 2).sum()
            band = stats.t.ppf(0.975, n - 2) * se * np.sqrt(1 / n + (xs - fx.mean()) ** 2 / sxx)
            ax.fill_between(xs, fit - band, fit + band, color=color, alpha=0.15, zorder=1)
    if not o.xlabel:
        ax.set_xlabel(nx)
    if not o.ylabel:
        ax.set_ylabel(groups[1][0])


def fit_names(fig, o: FigureOptions):
    """Wrap the group names under the bars, and shrink them if they still touch."""
    for ax in fig.axes:
        names = getattr(ax, "_names", None)
        if not names:
            continue
        slot = ax.get_position().width * fig.get_size_inches()[0] * 72 / (len(names) + 0.3)
        bold = o.style == "Prism classic"
        em = 0.66 if bold else 0.57                 # average letter width / font size
        size = o.font_size - (0 if bold else 1)
        while True:
            room = max(4, int(slot / (em * size)))
            rows = [textwrap.wrap(n, room, break_long_words=False) or [""] for n in names]
            fits = max(len(r) for w in rows for r in w) <= room
            if fits or size <= 7:
                break
            size -= 0.5
        if not fits:                                # too narrow even so: slant them
            rows = [textwrap.wrap(n, 18) or [""] for n in names]
        ax.set_xticklabels(["\n".join(w) for w in rows], fontsize=size,
                           rotation=0 if fits else 50, ha="center" if fits else "right",
                           rotation_mode="default" if fits else "anchor",
                           fontweight="bold" if bold else "normal")


def draw(fig, groups, o: FigureOptions, extra: dict | None = None):
    """Draw `groups` (a list of (name, values)) into `fig`."""
    if o.style == "Prism classic" and o.line_marker == "o":
        o = replace(o, line_marker="s")
    fig.clear()
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111)
    names = [n for n, _ in groups]
    cols = [o.colors[i % len(o.colors)] for i in range(max(len(groups), 1))]
    k = len(groups)

    # ---- single-value-per-group charts -------------------------------
    if o.kind in ("bar", "bar_h", "box", "violin", "column_scatter"):
        pos = np.arange(k)
        means = [float(x.mean()) if len(x) else np.nan for _, x in groups]
        errs = [_err(x, o.error) for _, x in groups]
        labels = [_series_label(o, i, names[i]) for i in range(k)]

        if o.kind in ("bar", "bar_h"):
            horizontal = o.kind == "bar_h"
            draw_bar = ax.barh if horizontal else ax.bar
            kw = dict(color=cols, edgecolor="black", linewidth=0.8,
                      zorder=2, alpha=o.alpha)
            if horizontal:
                draw_bar(pos, means, height=o.bar_width, **kw)
            else:
                draw_bar(pos, means, width=o.bar_width, **kw)
            if o.error != "none":
                if horizontal:
                    ax.errorbar(means, pos, xerr=errs, fmt="none", ecolor="black",
                                elinewidth=1.1, capsize=4, zorder=3)
                else:
                    ax.errorbar(pos, means, yerr=errs, fmt="none", ecolor="black",
                                elinewidth=1.1, capsize=4, zorder=3)
            _annotate(ax, pos, means, o, horizontal)
        elif o.kind == "box":
            bp = ax.boxplot([x for _, x in groups], positions=pos,
                            widths=o.bar_width, patch_artist=True,
                            showfliers=not o.show_points,
                            vert=True)
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c)
                patch.set_alpha(0.75 * o.alpha)
                patch.set_edgecolor("black")
            for part in ("whiskers", "caps", "medians"):
                for ln in bp[part]:
                    ln.set_color("black")
        elif o.kind == "violin":
            vp = ax.violinplot([x for _, x in groups], positions=pos,
                               widths=o.bar_width, showmeans=False, showextrema=False)
            for body, c in zip(vp["bodies"], cols):
                body.set_facecolor(c)
                body.set_alpha(0.65 * o.alpha)
                body.set_edgecolor("black")
        else:                                            # column scatter
            for i, (_, x) in enumerate(groups):
                if not len(x):
                    continue
                ax.hlines(x.mean(), i - 0.26, i + 0.26, color="black",
                          linewidth=1.6, zorder=4)
                e = _err(x, o.error)
                if e:
                    ax.errorbar(i, x.mean(), yerr=e, fmt="none", ecolor="black",
                                elinewidth=1.1, capsize=4, zorder=4)

        if o.show_points:
            width = 0.16 if o.kind == "violin" else 0.22
            for i, (_, x) in enumerate(groups):
                if not len(x):
                    continue
                fill = {"White": "white", "Black": "black"}.get(o.dot_color, cols[i])
                jit = i + _jitter(len(x), width, i)
                across, along = (x, jit) if o.kind == "bar_h" else (jit, x)
                ax.scatter(across, along, s=o.point_size, facecolor=fill, edgecolor="black",
                           linewidth=0.8, zorder=5, gid="dots")

        if o.kind == "bar_h":
            ax.set_yticks(pos); ax.set_yticklabels(labels)
            ax.set_ylim(-0.65, k - 0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            ax.set_xticks(pos)
            ax.set_xticklabels(labels)
            ax._names = labels                      # wrapped to fit by fit_names()
            ax.set_xlim(-0.65, k - 0.35)

    # ---- series-by-category charts -----------------------------------
    elif o.kind in ("bar_grouped", "bar_stacked", "line", "area"):
        n_cat = max((len(x) for _, x in groups), default=0)
        cats = np.arange(n_cat)
        xy = (extra or {}).get("xy") or {}
        ticks = xy.get("labels") or [str(c + 1) for c in cats]
        numeric_x = xy.get("x") if o.kind in ("line", "area") else None
        if numeric_x is not None:                # a real number line, not rows
            cats = np.asarray(numeric_x, float)
            if o.log_x:
                cats = log_x(cats)
        errs = xy.get("err")                     # replicates already averaged
        errs = None if errs is None else np.nan_to_num(np.asarray(errs, float))
        padded = [np.concatenate([x, np.full(n_cat - len(x), np.nan)])
                  for _, x in groups]
        if o.kind == "bar_grouped":
            w = o.bar_width / max(k, 1)
            for i, y in enumerate(padded):
                ax.bar(cats + (i - (k - 1) / 2) * w, y, width=w * 0.92,
                       color=cols[i], edgecolor="black", linewidth=0.6,
                       alpha=o.alpha, label=_series_label(o, i, names[i]), zorder=2,
                       yerr=errs, capsize=4 if errs is not None else 0,
                       error_kw=dict(elinewidth=1.1))
        elif o.kind == "bar_stacked":
            bottom = np.zeros(n_cat)
            for i, y in enumerate(padded):
                yy = np.nan_to_num(y)
                ax.bar(cats, yy, width=o.bar_width, bottom=bottom, color=cols[i],
                       edgecolor="black", linewidth=0.6, alpha=o.alpha,
                       label=_series_label(o, i, names[i]), zorder=2)
                bottom = bottom + yy
        elif o.kind == "line":
            for i, y in enumerate(padded):
                ax.plot(cats, y, marker=o.line_marker, markersize=5,
                        linewidth=o.line_width, color=cols[i], alpha=o.alpha,
                        label=_series_label(o, i, names[i]))
                if errs is not None:
                    ax.errorbar(cats, y, yerr=errs, fmt="none", ecolor=cols[i],
                                elinewidth=1.1, capsize=4)
        else:                                            # area, stacked
            bottom = np.zeros(n_cat)
            for i, y in enumerate(padded):
                yy = np.nan_to_num(y)
                ax.fill_between(cats, bottom, bottom + yy, color=cols[i],
                                alpha=0.75 * o.alpha, linewidth=0,
                                label=_series_label(o, i, names[i]))
                ax.plot(cats, bottom + yy, color="white", linewidth=1.0)
                bottom = bottom + yy
        if numeric_x is None:
            crowded = sum(len(t) + 2 for t in ticks) > 34
            ax.set_xticks(cats)
            ax.set_xticklabels(ticks, rotation=30 if crowded else 0,
                               ha="right" if crowded else "center")
        if not o.xlabel:
            ax.set_xlabel("Row")
        if k > 1 and not o.legend and o.legend_pos != "none":
            # Several series on one axis are unreadable without a key.
            ax.legend(frameon=False, fontsize=o.font_size - 1)

    # ---- composition --------------------------------------------------
    elif o.kind in ("pie", "donut"):
        if k == 1:
            values = np.asarray(groups[0][1], dtype=float)
            slice_labels = [f"{i + 1}" for i in range(len(values))]
            slice_cols = ramp("viridis", len(values)) if len(values) > len(o.colors) \
                else [o.colors[i % len(o.colors)] for i in range(len(values))]
        else:
            values = np.array([float(x.mean()) if len(x) else 0.0 for _, x in groups])
            slice_labels = [_series_label(o, i, names[i]) for i in range(k)]
            slice_cols = cols
        values = np.where(np.isfinite(values), values, 0.0)
        if values.sum() <= 0:
            ax.text(0.5, 0.5, "Pie charts need positive values",
                    ha="center", va="center", transform=ax.transAxes)
        else:
            ax.pie(values, labels=(None if o.legend else slice_labels),
                   colors=slice_cols,
                   autopct=("%1.1f%%" if o.pie_percent else None),
                   startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.45 if o.kind == "donut" else 1.0,
                                   edgecolor="white", linewidth=1.2),
                   textprops=dict(fontsize=o.font_size - 1))
            ax.set_aspect("equal")
            if o.legend:
                ax.legend(ax.patches, slice_labels, frameon=False,
                          fontsize=o.font_size - 1,
                          loc="center left", bbox_to_anchor=(1.0, 0.5))

    # ---- distribution --------------------------------------------------
    elif o.kind == "histogram":
        for i, (_, x) in enumerate(groups):
            if len(x):
                ax.hist(x, bins=o.bins, color=cols[i], alpha=0.6 * o.alpha,
                        edgecolor="black", linewidth=0.7,
                        label=_series_label(o, i, names[i]))
        if not o.ylabel:
            ax.set_ylabel("Count")

    # ---- relationships ---------------------------------------------------
    elif o.kind == "xy":
        _draw_xy(ax, groups, o, cols, (extra or {}).get("xy") or {})

    elif o.kind == "dose":
        fit = (extra or {}).get("fit")
        lx = (extra or {}).get("logx")
        y = (extra or {}).get("y")
        if lx is None:
            ax.text(0.5, 0.5, "Run Analyze > Dose-response first",
                    ha="center", va="center", transform=ax.transAxes)
        else:
            ax.scatter(lx, y, s=o.point_size + 16, color=cols[0], edgecolor="black",
                       linewidth=0.7, zorder=3, alpha=o.alpha,
                       label=_series_label(o, 0, "data"))
            if fit is not None:
                from .analyses import four_pl
                xs = np.linspace(lx.min() - 0.4, lx.max() + 0.4, 300)
                ax.plot(xs, four_pl(xs, *fit), color=cols[1 % len(cols)],
                        linewidth=1.9, zorder=2,
                        label=_series_label(o, 1, f"IC50 = {10 ** fit[2]:.3g}"))
                ax.axvline(fit[2], color="grey", linestyle=":", linewidth=1.0)
            lo, hi = int(np.floor(lx.min() - 0.4)), int(np.ceil(lx.max() + 0.4))
            ticks = list(range(lo, hi + 1))
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"$10^{{{t}}}$" for t in ticks])
            ax.set_xticks([t + np.log10(d) for t in ticks[:-1] for d in range(2, 10)],
                          minor=True)
            ax.tick_params(axis="x", which="minor", length=3)

    elif o.kind == "calibration":
        setup, res = (extra or {}).get("cal", (None, None))
        if res is None or not res.ok:
            ax.text(0.5, 0.5, res.problem if res else "Choose the standards first.",
                    ha="center", va="center", transform=ax.transAxes, wrap=True)
        else:
            _draw_calibration(ax, o, setup, res)

    if o.annotation:
        ax.text(0.97, 0.06, o.annotation, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=o.font_size,
                fontweight="bold" if o.style == "Prism classic" else "normal")
    _style(ax, o, fig)
    if o.style == "Prism classic":
        _apply_prism(ax, o)             # after _style, which would undo it
    if o.kind in ("pie", "donut"):
        ax.set_xlabel(""); ax.set_ylabel("")
        for sp in ax.spines.values():
            sp.set_visible(False)
    if o.sig != "None" and o.kind in significance.GRAPHS:
        tops = []
        for _, x in groups:
            m = float(x.mean())
            t = m + _err(x, o.error) if o.kind in ("bar", "column_scatter") else float(x.max())
            tops.append(max(t, float(x.max())) if o.show_points or o.kind == "column_scatter"
                        else t)
        try:
            significance.draw(ax, fig, [(_series_label(o, i, n), x)
                                        for i, (n, x) in enumerate(groups)], o, tops)
        except ValueError:
            pass                                # the panel says what is missing
    _place_legend(ax, o)
    if o.kind == "calibration":
        _publication_font(fig)
    try:
        fig.tight_layout()
        fit_names(fig, o)               # needs the final width, and changes the height
        fig.tight_layout()
    except Exception:
        pass
    return ax


# ---------------------------------------------------------------- SVG
def _svgcol(c: str) -> str:
    r, g, b = to_rgb(c)
    return f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"


def write_svg(fig, path: str) -> bool:
    """matplotlib writes real SVG, so just let it."""
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    return True
