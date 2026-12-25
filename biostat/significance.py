"""Asterisks for graphs: which pairs to compare, by which test, and the drawing.

The P values come from the same scipy and scikit-posthocs calls as the Analyze
menu, so a graph can never show more stars than its table.
"""
from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.transforms import ScaledTranslation
from scipy import stats

from .analyses import stars

# What the user picks -> how the data behave. The test follows from that.
KINDS = {"Normal, similar spread": "equal", "Normal, unequal spread": "unequal",
         "Not normal": "ranks"}
MODES = ["None", "Each group vs control", "All pairs"]
GRAPHS = ("bar", "box", "violin", "column_scatter")
# Non-breaking spaces, so a line never ends in the middle of "P < 0.0001".
KEY = ", ".join(f"{s}\u00a0P\u00a0<\u00a0{c}" for s, c in
                (("*", "0.05"), ("**", "0.01"), ("***", "0.001"), ("****", "0.0001")))


def compare(groups, mode: str, data: str, control: int = 0):
    """Returns ([(i, j, P), ...], name of the test). Raises ValueError."""
    arrays = [np.asarray(x, float) for _, x in groups]
    k = len(arrays)
    if k < 2:
        raise ValueError("Asterisks need at least two groups.")
    if min(len(x) for x in arrays) < 2:
        raise ValueError("Every group needs at least two values.")
    kind = KINDS.get(data, "equal")
    control = control if 0 <= control < k else 0
    if mode == "All pairs":
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    else:
        pairs = [(control, j) for j in range(k) if j != control]

    if k == 2:                                   # two groups: no correction needed
        a, b = arrays
        if kind == "ranks":
            p, name = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue, "Mann-Whitney test"
        else:
            p = stats.ttest_ind(a, b, equal_var=kind == "equal").pvalue
            name = "unpaired t test" if kind == "equal" else "Welch's t test"
        return [(*pairs[0], float(p))], name
    if kind == "ranks":
        import scikit_posthocs as sp
        table = sp.posthoc_dunn(arrays, p_adjust="holm").to_numpy()
        name = "Kruskal-Wallis with Dunn's test (Holm)"
    elif kind == "unequal":
        table, name = stats.tukey_hsd(*arrays, equal_var=False).pvalue, "Games-Howell test"
    elif mode == "All pairs":
        table, name = stats.tukey_hsd(*arrays).pvalue, "one-way ANOVA with Tukey's test"
    else:
        others = [j for j in range(k) if j != control]
        # Its P value is simulated; the fixed seed keeps the stars from changing.
        r = stats.dunnett(*[arrays[j] for j in others], control=arrays[control], random_state=0)
        return [(control, j, float(p)) for j, p in zip(others, r.pvalue)], \
            "one-way ANOVA with Dunnett's test"
    return [(i, j, float(table[i, j])) for i, j in pairs], name


def advice(groups, data: str) -> str:
    """A caution when the chosen kind of data does not match the numbers."""
    arrays = [np.asarray(x, float) for _, x in groups]
    if KINDS.get(data) != "equal" or min((len(x) for x in arrays), default=0) < 3:
        return ""
    if all(np.ptp(x) == 0 for x in arrays):
        return ""
    p = stats.levene(*arrays).pvalue
    return (f"The groups differ in spread (Levene P = {p:.3f}). 'Normal, unequal spread' "
            "is the safer choice.") if p < 0.05 else ""


def label(p: float, as_p: bool) -> str:
    if as_p:
        return "P < 0.0001" if p < 0.0001 else f"P = {p:.4f}"
    return stars(p).strip()


def draw(ax, fig, groups, o, tops):
    """Put stars or brackets above the groups. `tops` is each group's height."""
    pairs, test = compare(groups, o.sig, o.sig_data, o.sig_control)
    shown = [(i, j, p) for i, j, p in pairs if o.sig_ns or p < 0.05]
    lo, hi = ax.get_ylim()
    hi = max([hi if o.kind == "violin" else -np.inf, *tops])
    step = 0.085 * (hi - min(lo, min(tops)))
    size = o.font_size + (0 if o.sig_text == "P values" else 3)
    height = list(tops)
    if o.show_values and o.kind == "bar":
        height = [h + step * 0.7 for h in height]

    def moved(i, j, bracket):
        """Where the user dragged this mark, in points, so that zooming the
        view or changing the axis keeps it beside the same bar."""
        key = f"{o.sig}:{i}-{j}"
        dx, dy = o.sig_moves.get(key, (0.0, 0.0))
        shift = ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)
        return (key, bracket), ax.transData + shift

    def text(x, y, p, tag):
        t = ax.text(x, y, label(p, o.sig_text == "P values"), ha="center", va="bottom", zorder=7,
                    gid="sig", transform=tag[1],
                    fontsize=(o.font_size - 1 if p >= 0.05 or o.sig_text == "P values" else size))
        t._mark = tag[0]

    if o.sig != "All pairs" and not o.sig_brackets:
        for i, j, p in shown:
            text(j, height[j] + step * 0.15, p, moved(i, j, False))
            height[j] += step
    else:
        # Short brackets first, so longer ones pass over them.
        for i, j, p in sorted(shown, key=lambda t: (abs(t[1] - t[0]), min(t[:2]))):
            a, b = min(i, j), max(i, j)
            y = max(height[a:b + 1]) + step * 0.45
            tip = step * 0.18
            tag = moved(i, j, True)
            line, = ax.plot([a + 0.04, a + 0.04, b - 0.04, b - 0.04], [y - tip, y, y, y - tip],
                            color="black", linewidth=1.1, zorder=6, gid="sig", clip_on=False,
                            transform=tag[1])
            line._mark = tag[0]
            text((a + b) / 2, y - (step * 0.12 if o.sig_text != "P values" and p < 0.05 else 0),
                 p, tag)
            for c in range(a, b + 1):
                height[c] = y + step * 0.75
    if o.y_max is None:
        ax.set_ylim(top=max(max(height) + step * 0.4, ax.get_ylim()[1]))
    if o.sig_key:
        versus = "" if o.sig == "All pairs" else f"compared with {groups[o.sig_control][0]}"
        what = "" if o.sig_text == "P values" else KEY + (", ns not significant"
                                                         if o.sig_ns else "")
        note = " ".join(t for t in (what, versus, f"({test})") if t)
        note = note[0].upper() + note[1:]
        width = max(40, int(fig.get_size_inches()[0] * 13))
        fig.supxlabel(textwrap.fill(note, width), fontsize=o.font_size - 3)
