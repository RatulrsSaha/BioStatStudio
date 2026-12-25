"""Suggests which test to run, and says why.

This looks at the selected columns, checks the assumptions that decide
between tests, and writes a short plain-language recommendation. It never
runs the test itself: the choice stays with the person, who knows the
experimental design, which no software can see.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import stats

from .analyses import fmt_p

CONTROL_WORDS = ("control", "vehicle", "untreated", "normal", "negative", "ctrl")
# Whole words or units only: "nm" must not match a 765 nm wavelength and "ct"
# must not match "extract".
CONC_RE = re.compile(r"\bconc|\bmolar\b|[munµμp]g\s*/\s*m?l\b|\([munµμp]?m\)", re.I)
CT_RE = re.compile(r"\b(ct|cq)\b|cycle threshold", re.I)


def _looks_like_control(name: str) -> bool:
    low = name.lower()
    return any(w in low for w in CONTROL_WORDS)


def _looks_like_dose(name: str, vals: np.ndarray) -> bool:
    if CONC_RE.search(name):
        return True
    if len(vals) < 4 or np.any(vals <= 0):
        return False
    # Unnamed, but rising or falling steadily over two orders of magnitude.
    steps = np.diff(vals)
    steady = np.all(steps >= 0) or np.all(steps <= 0)
    return bool(steady and np.log10(vals.max() / vals.min()) >= 2.0)


def _normality(groups):
    """Shapiro-Wilk per group. Returns (per-group p values, smallest, usable)."""
    ps = []
    for _, x in groups:
        if len(x) >= 3:
            try:
                ps.append(float(stats.shapiro(x).pvalue))
            except Exception:
                ps.append(float("nan"))
        else:
            ps.append(float("nan"))
    usable = [p for p in ps if np.isfinite(p)]
    return ps, (min(usable) if usable else float("nan")), bool(usable)


def _levene(groups):
    arrays = [x for _, x in groups if len(x) >= 2]
    if len(arrays) < 2:
        return float("nan")
    try:
        return float(stats.levene(*arrays, center="median").pvalue)
    except Exception:
        return float("nan")


def _section(title: str) -> str:
    return f"\n{title}\n"


def advise(groups, paired: bool | None = None, skipped: dict | None = None) -> str:
    """Build the recommendation report."""
    names = [n for n, _ in groups]
    k = len(groups)
    sizes = [len(x) for _, x in groups]
    out = "WHICH TEST SHOULD I USE?\n" + "=" * 64 + "\n"

    if k == 0:
        return out + "\nNothing is selected. Click a column header first.\n"

    # ---------------------------------------------------------- what I see
    out += _section("WHAT I SEE")
    out += f"  {k} column{'s' if k != 1 else ''} selected: {', '.join(names)}\n"
    if len(set(sizes)) == 1:
        out += f"  {sizes[0]} values in each.\n"
    else:
        out += "  " + ", ".join(f"{n}: {s}" for n, s in zip(names, sizes)) + "\n"
    if skipped:
        bad = {c: v for c, v in skipped.items() if v}
        if bad:
            out += ("  Skipped non-numeric or blank cells: "
                    + ", ".join(f"{c} ({v})" for c, v in bad.items()) + "\n")
            out += "  Check those are really missing: a stray entry quietly shrinks n.\n"

    tiny = [n for n, s in zip(names, sizes) if s < 3]
    if tiny:
        out += f"\n  {', '.join(tiny)} has fewer than 3 values.\n"
        out += "\nSUGGESTED\n  No test. Report the numbers themselves.\n"
        out += ("\nWHY\n  With fewer than three values nothing can be estimated about\n"
                "  the spread, so no test is meaningful.\n")
        return out

    ps, min_p, have_norm = _normality(groups)
    lev = _levene(groups)
    normal = have_norm and min_p >= 0.05
    equal_var = np.isfinite(lev) and lev >= 0.05
    small = min(sizes) < 6

    if have_norm:
        if normal:
            out += (f"  Shapiro-Wilk: every group is consistent with a normal\n"
                    f"    distribution (smallest P = {min_p:.3f}).\n")
        else:
            worst = names[int(np.nanargmin(ps))]
            out += (f"  Shapiro-Wilk: at least one group departs from normal\n"
                    f"    ({worst}, P = {min_p:.4f}).\n")
    if np.isfinite(lev):
        out += (f"  Levene: the groups have {'similar' if equal_var else 'DIFFERENT'} "
                f"spread (P = {lev:.3f}).\n")

    # ---------------------------------------------- special shapes first
    if k == 2:
        x0 = np.asarray(groups[0][1], float)
        if _looks_like_dose(names[0], x0):
            out += _section("SUGGESTED")
            out += "  Dose-response. Two ways, and they answer slightly different questions:\n"
            out += "    Analyze > Dose-response / IC50        (4PL curve)\n"
            out += "    Analyze > Assay > IC50 from linear regression\n"
            out += _section("WHY")
            out += (f"  {names[0]} looks like a concentration series, so this is a\n"
                    "  curve-fitting problem rather than a group comparison.\n"
                    "  The 4PL is the better model when your data flatten out at\n"
                    "  both ends. The log-linear fit is what most undergraduate\n"
                    "  protocols specify and is fine while the response is still\n"
                    "  climbing; it is wrong once the curve plateaus.\n")
            out += _section("THEN")
            out += ("  1. Check the fit has points either side of 50% response.\n"
                    "  2. Report the IC50 with its 95% confidence interval.\n"
                    "  3. Graph > Dose-response curve.\n")
            out += _not_sure(
                "If these two columns are not a concentration and a response,\n"
                "  but two treatment groups, ignore the above and use the\n"
                "  comparison tests instead.")
            return out

    if k == 4 and all(CT_RE.search(n) for n in names):
        out += _section("SUGGESTED")
        out += "  Analyze > qPCR relative expression\n"
        out += _section("WHY")
        out += ("  Four columns of Ct values is the layout for 2^-ddCt: target\n"
                "  and reference for the treated group, then the same pair for\n"
                "  the control.\n")
        out += _not_sure("Check the column order is target treated, reference\n"
                         "  treated, target control, reference control.")
        return out

    # ------------------------------------------------------- one column
    if k == 1:
        out += _section("SUGGESTED")
        out += "  Analyze > Descriptive statistics, then Normality (Shapiro-Wilk).\n"
        out += ("  To compare it with a known value: one-sample t test if normal,\n"
                "  Wilcoxon signed-rank if not.\n")
        out += _section("WHY")
        out += "  With one column there is nothing to compare it against yet.\n"
        out += _not_sure("If you meant to compare groups, select the other\n"
                         "  columns too with Ctrl+click.")
        return out

    # ------------------------------------------------------ two columns
    if k == 2:
        if paired is None:
            out += _section("FIRST, ONE QUESTION ONLY YOU CAN ANSWER")
            out += ("  Are these two columns independent groups (different animals,\n"
                    "  different samples), or paired (the same subject measured\n"
                    "  twice, such as before and after)?\n"
                    "  No software can tell these apart, and the answer changes the test.\n")
            out += _section("IF INDEPENDENT")
            out += "  " + _two_independent(groups, normal, equal_var, small)[0] + "\n"
            out += _section("IF PAIRED")
            out += "  " + _two_paired(groups)[0] + "\n"
            out += _not_sure("Pick the one that matches how you collected the data.")
            return out
        if paired:
            rec, why = _two_paired(groups)
        else:
            rec, why = _two_independent(groups, normal, equal_var, small)
        out += _section("SUGGESTED") + f"  {rec}\n"
        out += _section("WHY") + why
        out += _section("THEN")
        out += ("  1. Report the difference between means with its 95% CI, not\n"
                "     only the P value.\n"
                "  2. Graph > Column scatter or Bar with error bars.\n")
        out += _warnings(small, sizes, equal_var)
        out += _not_sure("If there are really more than two groups, select them\n"
                         "  all: running several two-group tests inflates the error rate.")
        return out

    # --------------------------------------------- three or more columns
    ctrl_idx = next((i for i, n in enumerate(names) if _looks_like_control(n)), None)
    if normal and equal_var:
        if ctrl_idx is not None:
            rec = f"One-way ANOVA, then Dunnett against {names[ctrl_idx]}."
            why = (f"  More than two groups rules out a t test. Normality and equal\n"
                   f"  spread both pass, so ordinary ANOVA fits. {names[ctrl_idx]} looks\n"
                   "  like your control, and Dunnett compares each treatment with the\n"
                   "  control only. That is your actual question, and it has more power\n"
                   "  than testing every possible pair.\n")
            menu = "Analyze > One-way ANOVA with Dunnett (vs first)"
            if ctrl_idx != 0:
                menu += (f"\n     Select {names[ctrl_idx]} FIRST, then Ctrl+click the rest,"
                         "\n     because Dunnett uses the first column as the control.")
        else:
            rec = "One-way ANOVA, then Tukey."
            why = ("  More than two groups rules out a t test. Normality and equal\n"
                   "  spread both pass, so ordinary ANOVA fits. No column looks like\n"
                   "  a control, so Tukey compares every pair.\n")
            menu = "Analyze > One-way ANOVA with Tukey"
    elif normal and not equal_var:
        rec = "Welch ANOVA, then Games-Howell."
        why = ("  The groups look normal but their spreads differ (Levene\n"
               f"  P = {lev:.4f}). Ordinary ANOVA assumes equal variance and becomes\n"
               "  unreliable without it, especially when the group sizes differ too.\n"
               "  Welch does not make that assumption, and Games-Howell is its\n"
               "  matching post-hoc.\n")
        menu = "Analyze > Welch ANOVA with Games-Howell"
    else:
        rec = "Kruskal-Wallis, then Dunn with Holm adjustment."
        why = ("  At least one group departs from normal, so the rank-based test\n"
               "  is the safer choice. It compares distributions rather than means.\n")
        menu = "Analyze > Kruskal-Wallis with Dunn"

    out += _section("SUGGESTED") + f"  {rec}\n"
    out += _section("WHY") + why
    out += _section("THEN")
    out += f"  1. Run it:  {menu}\n"
    out += ("  2. Report the F or H statistic, the P value, and each difference\n"
            "     with its 95% CI.\n"
            "  3. Graph > Bar with error bars, with individual points shown.\n"
            "  4. Copy the methods sentence from the Results pane.\n")
    out += _warnings(small, sizes, equal_var)
    out += _not_sure(
        "If these columns are repeated measurements on the SAME animals\n"
        "  rather than separate groups, every test above is the wrong one.\n"
        "  That needs repeated-measures ANOVA, which this app does not do yet.")
    return out


def _two_independent(groups, normal, equal_var, small):
    if not normal or small:
        reason = ("  " + ("At least one group departs from normal, so the rank-based\n"
                          "  test is safer.\n" if not normal else
                          "With fewer than six values per group the normality check has\n"
                          "  almost no power, so a normal-looking result means very little.\n"
                          "  The rank-based test does not rely on that assumption.\n"))
        if min(len(x) for _, x in groups) <= 3:
            reason += ("  Be aware: with 3 values per group Mann-Whitney can never give\n"
                       "  P below 0.10, whatever the data. Collect more replicates, or\n"
                       "  use Welch's t test and say you assumed normality.\n")
        return "Mann-Whitney test.", reason
    if equal_var:
        return ("Unpaired t test.",
                "  Two independent groups, both consistent with normal, similar\n"
                "  spread. That is exactly what the ordinary t test assumes.\n")
    return ("Unpaired t test with Welch's correction.",
            "  Two independent normal groups, but their spreads differ. Welch\n"
            "  does not assume equal variance and costs almost nothing when the\n"
            "  variances happen to match, so it is the safer default.\n")


def _two_paired(groups):
    a = np.asarray(groups[0][1], float)
    b = np.asarray(groups[1][1], float)
    if len(a) != len(b):
        return ("Not possible: a paired test needs the same number of values in "
                "both columns.",
                "  The columns have different lengths, so the values cannot be\n"
                "  matched up.\n")
    diffs = a - b
    try:
        p = float(stats.shapiro(diffs).pvalue) if len(diffs) >= 3 else float("nan")
    except Exception:
        p = float("nan")
    if np.isfinite(p) and p < 0.05:
        return ("Wilcoxon signed-rank test.",
                f"  For a paired test what matters is whether the DIFFERENCES are\n"
                f"  normal, not each column. Shapiro-Wilk on the differences gives\n"
                f"  P = {p:.4f}, so they are not, and the rank-based test is safer.\n")
    return ("Paired t test.",
            f"  For a paired test what matters is whether the DIFFERENCES are\n"
            f"  normal. Shapiro-Wilk on the differences gives P = "
            f"{'n/a' if not np.isfinite(p) else f'{p:.3f}'}, which is consistent\n"
            "  with normal, so the paired t test fits.\n")


def _warnings(small, sizes, equal_var) -> str:
    msgs = []
    if small:
        msgs.append(
            "  With fewer than six per group, Shapiro-Wilk has almost no power.\n"
            "  'Consistent with normal' at this size mostly means 'too few data\n"
            "  to tell'. Treat the parametric result with caution and look at the\n"
            "  individual points on your graph.")
    if len(set(sizes)) > 1 and not equal_var:
        msgs.append(
            "  Unequal group sizes AND unequal spread together are the case where\n"
            "  the ordinary t test and ANOVA go wrong fastest. Welch is not\n"
            "  optional here.")
    if len(sizes) > 20:
        msgs.append(
            "  That is a lot of groups. Every extra comparison raises the chance\n"
            "  of a false positive, which is what the adjusted P values correct\n"
            "  for; be sure you meant to compare them all.")
    if not msgs:
        return ""
    return _section("WORTH KNOWING") + "\n\n".join(msgs) + "\n"


def _not_sure(text: str) -> str:
    return _section("NOT SURE?") + "  " + text + "\n"
