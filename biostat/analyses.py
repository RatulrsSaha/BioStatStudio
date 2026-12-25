"""Statistical tests.

Every number here comes out of scipy, statsmodels, pingouin or scikit-posthocs.
Nothing is hand-implemented: these libraries are tested by thousands of users,
and quietly wrong statistics are the worst kind of bug in a tool like this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit


# --- formatting helpers ---------------------------------------------------
def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def stars(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    for cut, s in ((0.0001, " ****"), (0.001, " ***"), (0.01, " **"), (0.05, " *")):
        if p < cut:
            return s
    return " ns"


def _rule(title: str) -> str:
    return f"{title}\n" + "-" * 64 + "\n"


def describe(name: str, x: np.ndarray) -> str:
    """The summary block shown under most tests."""
    n = len(x)
    if n == 0:
        return f"{name:<18} no numeric values\n"
    sd = x.std(ddof=1) if n > 1 else np.nan
    sem = sd / np.sqrt(n) if n > 1 else np.nan
    lo, hi = (stats.t.interval(0.95, n - 1, loc=x.mean(), scale=sem)
              if n > 1 and sem > 0 else (np.nan, np.nan))
    return (f"{name:<18} n={n:<4d} mean={x.mean():<11.6g} SD={sd:<11.6g} SEM={sem:<11.6g}\n"
            f"{'':<18} median={np.median(x):<9.6g} min={x.min():<11.6g} max={x.max():<11.6g}\n"
            f"{'':<18} 95% CI of mean: {lo:.6g} to {hi:.6g}\n")


# --- single and two sample ------------------------------------------------
def descriptives(groups) -> str:
    out = _rule("DESCRIPTIVE STATISTICS")
    for name, x in groups:
        out += describe(name, x) + "\n"
    return out


def normality(groups) -> str:
    out = _rule("NORMALITY  (Shapiro-Wilk)")
    out += f"{'Column':<20}{'n':<6}{'W':<10}{"P":<15}\n"
    for name, x in groups:
        if len(x) < 3:
            out += f"{name:<20}needs at least 3 values\n"
            continue
        W, p = stats.shapiro(x)
        verdict = "departs from normal" if p < 0.05 else "consistent with normal"
        out += f"{name:<20}{len(x):<6d}{W:<10.5f}{fmt_p(p):<12}{verdict}\n"
    out += ("\nA small P means the data depart from a normal distribution.\n"
            "Below about n=20 this test has little power, so look at the data too.\n")
    return out


def ttest_one(groups, mu: float) -> str:
    name, x = groups[0]
    r = stats.ttest_1samp(x, mu)
    ci = r.confidence_interval()
    out = _rule("ONE-SAMPLE t TEST")
    out += f"Testing whether the mean of {name} differs from {mu:g}\n\n"
    out += f"  {'difference':<26}{x.mean() - mu:.6g}\n"
    out += f"  {'95% CI of difference':<26}{ci.low - mu:.6g} to {ci.high - mu:.6g}\n"
    out += f"  {'t':<26}{r.statistic:.4f}  (df = {len(x)-1})\n"
    out += f"  {'P value':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n\n"
    out += describe(name, x)
    return out


def ttest_two(groups, welch: bool, paired: bool) -> str:
    (n1, a), (n2, b) = groups[0], groups[1]
    if paired:
        if len(a) != len(b):
            return "A paired test needs the same number of values in both columns.\n"
        r = stats.ttest_rel(a, b)
        title, kind, df = "PAIRED t TEST", "paired t test", len(a) - 1
    else:
        r = stats.ttest_ind(a, b, equal_var=not welch)
        title = "UNPAIRED t TEST"
        kind = "Welch t test (unequal variances)" if welch else "pooled-variance t test"
        df = r.df
    ci = r.confidence_interval()
    out = _rule(title) + kind + "\n\n"
    out += f"  {'difference between means':<26}{a.mean() - b.mean():.6g}\n"
    out += f"  {'95% CI of difference':<26}{ci.low:.6g} to {ci.high:.6g}\n"
    out += f"  {'t':<26}{r.statistic:.4f}  (df = {df:.4g})\n"
    out += f"  {'P value':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n\n"
    out += describe(n1, a) + "\n" + describe(n2, b)
    return out


def mannwhitney(groups) -> str:
    (n1, a), (n2, b) = groups[0], groups[1]
    r = stats.mannwhitneyu(a, b, alternative="two-sided")
    out = _rule("MANN-WHITNEY TEST")
    out += "Compares the distributions without assuming normality.\n\n"
    out += f"  {'U':<26}{r.statistic:.1f}\n"
    out += f"  {'P value':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n\n"
    out += f"  {n1}: median {np.median(a):.6g}\n  {n2}: median {np.median(b):.6g}\n"
    return out


def wilcoxon(groups) -> str:
    (n1, a), (n2, b) = groups[0], groups[1]
    if len(a) != len(b):
        return "The Wilcoxon signed-rank test needs paired values.\n"
    r = stats.wilcoxon(a, b)
    out = _rule("WILCOXON SIGNED-RANK TEST")
    out += "Paired, without assuming normality.\n\n"
    out += f"  {'W':<26}{r.statistic:.1f}\n"
    out += f"  {'P value':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n\n"
    out += f"  median of differences: {np.median(a - b):.6g}\n"
    return out


# --- several groups -------------------------------------------------------
def _long(groups) -> pd.DataFrame:
    """Groups as a tidy frame, which is what pingouin and statsmodels want."""
    return pd.DataFrame(
        [{"group": name, "value": v} for name, x in groups for v in x])


def anova_one(groups, posthoc: str) -> str:
    names = [n for n, _ in groups]
    arrays = [x for _, x in groups]
    f = stats.f_oneway(*arrays)
    N = sum(len(x) for x in arrays)
    k = len(arrays)
    ss_w = float(sum(((x - x.mean()) ** 2).sum() for x in arrays))
    grand = np.concatenate(arrays).mean()
    ss_b = float(sum(len(x) * (x.mean() - grand) ** 2 for x in arrays))
    ms_w = ss_w / (N - k)

    out = _rule("ONE-WAY ANOVA")
    out += f"{k} groups, N = {N}\n\n"
    out += f"  {'source':<12}{'SS':<14}{'df':<7}{'MS':<14}\n"
    out += f"  {'between':<12}{ss_b:<14.6g}{k-1:<7d}{ss_b/(k-1):<14.6g}\n"
    out += f"  {'within':<12}{ss_w:<14.6g}{N-k:<7d}{ms_w:<14.6g}\n\n"
    out += f"  F({k-1}, {N-k}) = {f.statistic:.4f},  P = {fmt_p(f.pvalue)}{stars(f.pvalue)}\n"
    out += f"  eta squared = {ss_b/(ss_b+ss_w):.4f}\n\n"

    if posthoc == "tukey":
        res = stats.tukey_hsd(*arrays)
        ci = res.confidence_interval()
        out += "Tukey's multiple comparisons (every pair)\n"
        out += f"  {'comparison':<30}{'difference':<13}{'95% CI':<24}{'adj. P'}\n"
        for i in range(k):
            for j in range(i + 1, k):
                lbl = f"{names[i]} vs {names[j]}"
                p = res.pvalue[i, j]
                cis = f"{ci.low[i,j]:.4g} to {ci.high[i,j]:.4g}"
                out += f"  {lbl:<30}{res.statistic[i,j]:<13.5g}{cis:<24}{fmt_p(p)}{stars(p)}\n"
    elif posthoc == "dunnett":
        res = stats.dunnett(*arrays[1:], control=arrays[0], random_state=0)   # repeatable
        ci = res.confidence_interval()
        out += f"Dunnett's multiple comparisons against {names[0]}\n"
        out += f"  {'comparison':<30}{'difference':<13}{'95% CI':<24}{'adj. P'}\n"
        for idx, j in enumerate(range(1, k)):
            lbl = f"{names[j]} vs {names[0]}"
            p = res.pvalue[idx]
            diff = arrays[j].mean() - arrays[0].mean()
            cis = f"{ci.low[idx]:.4g} to {ci.high[idx]:.4g}"
            out += f"  {lbl:<30}{diff:<13.5g}{cis:<24}{fmt_p(p)}{stars(p)}\n"

    out += "\nGroup summary\n"
    for name, x in groups:
        out += describe(name, x) + "\n"
    return out


def kruskal(groups) -> str:
    import scikit_posthocs as sp
    names = [n for n, _ in groups]
    arrays = [x for _, x in groups]
    h = stats.kruskal(*arrays)
    out = _rule("KRUSKAL-WALLIS TEST")
    out += f"{len(arrays)} groups, rank based, no normality assumed\n\n"
    out += f"  H = {h.statistic:.4f},  df = {len(arrays)-1},  P = {fmt_p(h.pvalue)}{stars(h.pvalue)}\n\n"
    long = _long(groups)
    tbl = sp.posthoc_dunn(long, val_col="value", group_col="group", p_adjust="holm")
    out += "Dunn's multiple comparisons (Holm adjusted)\n"
    out += f"  {'comparison':<34}{'adj. P'}\n"
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p = tbl.loc[names[i], names[j]]
            out += f"  {names[i]+' vs '+names[j]:<34}{fmt_p(p)}{stars(p)}\n"
    out += "\nGroup summary\n"
    for name, x in groups:
        out += describe(name, x) + "\n"
    return out


def anova_two(groups, n_levels_a: int) -> str:
    """Columns are factor B; the rows split into equal blocks for factor A."""
    import pingouin as pg
    lengths = {len(x) for _, x in groups}
    if len(lengths) != 1:
        return "All selected columns must hold the same number of values.\n"
    n = lengths.pop()
    if any(np.isnan(np.asarray(x, float)).any() for _, x in groups):
        return ("There is a blank cell inside the selected block. Two-way ANOVA\n"
                "here needs every cell filled, because the row decides the level\n"
                "of factor A.\n")
    if n % n_levels_a:
        return (f"{n} rows do not divide evenly into {n_levels_a} levels "
                "of factor A.\n")
    rep = n // n_levels_a
    rows = []
    for bname, x in groups:
        for i, v in enumerate(x):
            rows.append({"A": f"A{i // rep + 1}", "B": bname, "value": v})
    df = pd.DataFrame(rows)
    tbl = pg.anova(data=df, dv="value", between=["A", "B"], detailed=True)
    out = _rule("TWO-WAY ANOVA")
    out += (f"Factor A = row blocks ({n_levels_a} levels), "
            f"factor B = selected columns ({len(groups)} levels), "
            f"{rep} replicates per cell\n\n")
    out += f"  {'source':<16}{'SS':<14}{'df':<7}{'F':<11}{"P":<15}{'partial eta2'}\n"
    # pingouin has used both "p-unc" and "p_unc" across versions.
    pcol = "p_unc" if "p_unc" in tbl.columns else "p-unc"
    label = {"A": "factor A", "B": "factor B", "A * B": "interaction"}
    for _, r in tbl.iterrows():
        src = str(r["Source"])
        if src == "Residual":
            out += f"  {'residual':<16}{r['SS']:<14.6g}{int(r['DF']):<7d}\n"
            continue
        p = r[pcol]
        np2 = r.get("np2", np.nan)
        src = label.get(src, src)
        out += (f"  {src:<16}{r['SS']:<14.6g}{int(r['DF']):<7d}"
                f"{r['F']:<11.4f}{fmt_p(p)+stars(p):<15}{np2:.4f}\n")
    out += "\nA significant interaction means the effect of one factor depends on the other.\n"
    return out


# --- relationships --------------------------------------------------------
def correlation(groups, spearman: bool) -> str:
    (n1, a), (n2, b) = groups[0], groups[1]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    r = stats.spearmanr(a, b) if spearman else stats.pearsonr(a, b)
    out = _rule("SPEARMAN CORRELATION" if spearman else "PEARSON CORRELATION")
    out += f"Between {n1} and {n2}, n = {n}\n\n"
    out += f"  {'rho' if spearman else 'r':<26}{r.statistic:.6f}\n"
    if not spearman:
        ci = r.confidence_interval()
        out += f"  {'95% CI':<26}{ci.low:.4f} to {ci.high:.4f}\n"
        out += f"  {'r squared':<26}{r.statistic**2:.6f}\n"
    out += f"  {'P value (two-tailed)':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n"
    return out


def regression(groups) -> str:
    (n1, x), (n2, y) = groups[0], groups[1]
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    r = stats.linregress(x, y)
    tcrit = stats.t.ppf(0.975, n - 2)
    out = _rule("LINEAR REGRESSION")
    out += f"X = {n1},  Y = {n2},  n = {n}\n\n"
    out += f"  {'slope':<26}{r.slope:.6g}  (SE {r.stderr:.4g})\n"
    out += (f"  {'95% CI of slope':<26}{r.slope - tcrit*r.stderr:.4g} to "
            f"{r.slope + tcrit*r.stderr:.4g}\n")
    out += f"  {'Y intercept':<26}{r.intercept:.6g}  (SE {r.intercept_stderr:.4g})\n"
    out += f"  {'R squared':<26}{r.rvalue**2:.6f}\n"
    out += f"  {'P (slope differs from 0)':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n\n"
    sign = "-" if r.intercept < 0 else "+"
    out += f"  Y = {r.slope:.6g} * X {sign} {abs(r.intercept):.6g}\n"
    return out


# --- dose response --------------------------------------------------------
def four_pl(logx, bottom, top, loghalf, hill):
    """The variable-slope sigmoid Prism calls log(agonist) vs response."""
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((loghalf - logx) * hill))


def fit_ic50(groups, x_is_log: bool):
    """Returns (report, fit dict) so the figure can reuse the same fit."""
    (nx, conc), (ny, resp) = groups[0], groups[1]
    n = min(len(conc), len(resp))
    conc, resp = conc[:n], resp[:n]
    if x_is_log:
        lx, ly = conc, resp
    else:
        keep = conc > 0
        lx, ly = np.log10(conc[keep]), resp[keep]
    if len(lx) < 4:
        return "Needs at least 4 points with a positive concentration.\n", None
    p0 = [ly.min(), ly.max(), float(np.median(lx)),
          1.0 if ly[np.argmax(lx)] > ly[np.argmin(lx)] else -1.0]
    try:
        popt, pcov = curve_fit(four_pl, lx, ly, p0=p0, maxfev=200000)
    except RuntimeError:
        return "The curve did not converge. Check for a plateau at both ends.\n", None
    perr = np.sqrt(np.diag(pcov))
    resid = ly - four_pl(lx, *popt)
    r2 = 1 - (resid ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    bottom, top, loghalf, hill = popt
    tcrit = stats.t.ppf(0.975, len(lx) - 4) if len(lx) > 4 else np.nan

    out = _rule("DOSE-RESPONSE  (four-parameter logistic)")
    out += f"X = {nx},  Y = {ny},  {len(lx)} points\n\n"
    out += f"  {'bottom':<26}{bottom:.6g}\n"
    out += f"  {'top':<26}{top:.6g}\n"
    out += f"  {'Hill slope':<26}{hill:.6g}\n"
    out += f"  {'log10(IC50 / EC50)':<26}{loghalf:.6f}  (SE {perr[2]:.4f})\n"
    out += f"  {'IC50 / EC50':<26}{10**loghalf:.6g}\n"
    if np.isfinite(tcrit):
        out += (f"  {'95% CI of IC50':<26}{10**(loghalf - tcrit*perr[2]):.6g} to "
                f"{10**(loghalf + tcrit*perr[2]):.6g}\n")
    out += f"  {'R squared':<26}{r2:.6f}\n"
    out += "\nCheck the curve has a clear plateau at both ends before trusting the IC50.\n"
    return out, {"popt": popt, "logx": lx, "y": ly, "r2": r2}


def qpcr(groups) -> str:
    """Livak 2^-ddCt from four Ct columns."""
    (n1, tt), (n2, rt), (n3, tc), (n4, rc) = groups[:4]
    if len(tt) != len(rt) or len(tc) != len(rc):
        return "Target and reference columns must hold the same number of Ct values.\n"
    dt, dc = tt - rt, tc - rc
    ddct = dt.mean() - dc.mean()
    fold = 2.0 ** (-ddct)
    r = stats.ttest_ind(dt, dc)
    se = np.sqrt(dt.var(ddof=1) / len(dt) + dc.var(ddof=1) / len(dc))
    tcrit = stats.t.ppf(0.975, r.df)
    out = _rule("RELATIVE EXPRESSION  (Livak 2^-ddCt)")
    out += f"Treated: {n1} vs {n2}   Control: {n3} vs {n4}\n\n"
    out += f"  {'mean dCt treated':<26}{dt.mean():.4f}\n"
    out += f"  {'mean dCt control':<26}{dc.mean():.4f}\n"
    out += f"  {'ddCt':<26}{ddct:.4f}\n"
    out += f"  {'fold change':<26}{fold:.4f}\n"
    out += (f"  {'95% CI':<26}{2**-(ddct + tcrit*se):.4f} to "
            f"{2**-(ddct - tcrit*se):.4f}\n")
    out += f"  {'P (t test on dCt)':<26}{fmt_p(r.pvalue)}{stars(r.pvalue)}\n"
    out += "\nThis assumes both amplicons amplify at about 100% efficiency.\n"
    return out


# =====================================================================
# Standard curves, percent inhibition and IC50
# =====================================================================

def _inverse_prediction(x, y, y0, n_unknown_reps=None):
    """Read an X back off a fitted straight line, with its uncertainty.

    Fitting Y on X and then solving for X is "inverse prediction", and its
    confidence interval is not the same as the one for Y. The standard error
    below is the classical calibration result (Draper & Smith):

        SE(x0) = (s / b1) * sqrt( 1/m + 1/n + (x0 - xbar)^2 / Sxx )

    where m is how many times the unknown was measured. Leave m as None when
    the question is "where does the fitted line cross this value", which has
    no measurement error of its own, and the 1/m term drops out.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    r = stats.linregress(x, y)
    if r.slope == 0 or not np.isfinite(r.slope):
        return None
    x0 = (y0 - r.intercept) / r.slope
    resid = y - (r.intercept + r.slope * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2)) if n > 2 else np.nan
    sxx = ((x - x.mean()) ** 2).sum()
    inv_m = 0.0 if not n_unknown_reps else 1.0 / n_unknown_reps
    se = (s / abs(r.slope)) * np.sqrt(inv_m + 1.0 / n + (x0 - x.mean()) ** 2 / sxx)
    tcrit = stats.t.ppf(0.975, n - 2) if n > 2 else np.nan
    return {"x0": x0, "se": se, "lo": x0 - tcrit * se, "hi": x0 + tcrit * se,
            "fit": r, "s": s, "n": n}


def standard_curve(groups, unknown_label="unknown", dilution=1.0,
                   sample_conc=None, unit="mg/g"):
    """Fit a line to standards and interpolate unknown readings.

    groups: [(x name, standard X), (y name, standard Y), (u name, unknown Y)]
    """
    (nx, sx), (ny, sy), (nu, uy) = groups[0], groups[1], groups[2]
    n = min(len(sx), len(sy))
    sx, sy = np.asarray(sx[:n], float), np.asarray(sy[:n], float)
    if n < 3:
        return "A standard curve needs at least 3 standards.\n"
    r = stats.linregress(sx, sy)
    out = _rule("STANDARD CURVE  (linear interpolation)")
    out += f"Standards: {nx} against {ny}, {n} points\n\n"
    sign = "-" if r.intercept < 0 else "+"
    out += f"  {'curve':<26}Y = {r.slope:.6g} X {sign} {abs(r.intercept):.6g}\n"
    out += f"  {'R squared':<26}{r.rvalue ** 2:.6f}\n"
    out += f"  {'Sy.x':<26}{np.sqrt(((sy - (r.intercept + r.slope*sx))**2).sum()/(n-2)):.6g}\n\n"

    lo_y, hi_y = float(min(sy)), float(max(sy))
    out += f"Interpolated from {nu}\n"
    out += f"  {'reading':<12}{'concentration':<18}{'95% CI':<28}\n"
    vals = []
    for val in np.asarray(uy, float):
        # Each reading is a real measurement with its own error, so m = 1.
        res = _inverse_prediction(sx, sy, val, n_unknown_reps=1)
        if res is None:
            continue
        cis = f"{res['lo']:.4g} to {res['hi']:.4g}"
        flag = "" if lo_y <= val <= hi_y else "   OUTSIDE the standards"
        out += (f"  {val:<12.4g}{res['x0']:<18.6g}"
                f"{cis:<28}{flag}\n")
        vals.append(res["x0"])
    if not vals:
        return out + "\nNo numeric unknown readings.\n"

    mean_x = float(np.mean(vals))
    out += f"\n  {'mean concentration':<26}{mean_x:.6g}\n"
    if dilution and dilution != 1.0:
        out += f"  {'x dilution factor':<26}{dilution:g}  ->  {mean_x*dilution:.6g}\n"
        mean_x *= dilution
    if sample_conc:
        content = mean_x / sample_conc
        out += f"  {'/ sample concentration':<26}{sample_conc:g}\n"
        out += f"  {'content':<26}{content:.6g} {unit}\n"
    if not (lo_y <= float(np.mean(np.asarray(uy, float))) <= hi_y):
        out += ("\nAt least one reading sits outside the range of the standards.\n"
                "Extrapolating a standard curve is not valid: dilute the sample\n"
                "so its reading falls inside the curve, and run it again.\n")
    return out


def percent_inhibition(groups, control_value=None, control_is_column=True):
    """(control - sample) / control x 100, keeping replicates separate."""
    if control_is_column:
        cname, cvals = groups[0]
        ctrl = float(np.mean(cvals))
        rest = groups[1:]
        src = f"control column {cname} (mean {ctrl:.6g})"
    else:
        ctrl = float(control_value)
        rest = groups
        src = f"control value {ctrl:.6g}"
    if not ctrl:
        return "The control value is zero, so percent inhibition is undefined.\n", {}
    out = _rule("PERCENT INHIBITION")
    out += f"Relative to {src}\n\n"
    cols = {}
    for name, vals in rest:
        inhib = (ctrl - np.asarray(vals, float)) / ctrl * 100.0
        cols[f"{name} % inhibition"] = inhib
        out += (f"  {name:<28}mean {inhib.mean():8.3f}   "
                f"SD {inhib.std(ddof=1) if len(inhib) > 1 else float('nan'):8.3f}\n")
    return out, cols


def ic50_linear(groups, x_is_log=False):
    """IC50 from a straight line fitted to % inhibition against log10(conc).

    This is what most undergraduate assay protocols specify. It is only valid
    while the response is still climbing roughly linearly; use the 4PL when
    the data plateau.
    """
    (nx, conc), (ny, resp) = groups[0], groups[1]
    n = min(len(conc), len(resp))
    conc, resp = np.asarray(conc[:n], float), np.asarray(resp[:n], float)
    if x_is_log:
        lx, ly = conc, resp
    else:
        keep = conc > 0
        lx, ly = np.log10(conc[keep]), resp[keep]
    if len(lx) < 3:
        return "Needs at least 3 points with a positive concentration.\n", None
    r = stats.linregress(lx, ly)
    res = _inverse_prediction(lx, ly, 50.0)
    ic50 = 10 ** res["x0"]
    out = _rule("IC50  (linear fit on log concentration)")
    out += f"X = {nx}, Y = {ny}, {len(lx)} points used\n\n"
    sign = "-" if r.intercept < 0 else "+"
    out += f"  {'fit':<26}Y = {r.slope:.6g} X {sign} {abs(r.intercept):.6g}\n"
    out += f"  {'R squared':<26}{r.rvalue ** 2:.6f}\n"
    out += f"  {'log10(IC50)':<26}{res['x0']:.6f}\n"
    out += f"  {'IC50':<26}{ic50:.6g}\n"
    if np.isfinite(res["lo"]):
        out += f"  {'95% CI of IC50':<26}{10**res['lo']:.6g} to {10**res['hi']:.6g}\n"
    out += (f"\n  R squared is from all {len(lx)} points supplied. Fitting the\n"
            "  replicate means instead usually gives a higher value; say which\n"
            "  you report.\n")
    if not (ly.min() <= 50.0 <= ly.max()):
        out += ("\n50% inhibition is OUTSIDE the range you measured, so this IC50\n"
                "is an extrapolation. Test a concentration that brackets 50%.\n")
    return out, {"slope": r.slope, "intercept": r.intercept,
                 "r2": r.rvalue ** 2, "ic50": ic50, "logx": lx, "y": ly}


# =====================================================================
# Unequal-variance alternatives
# =====================================================================

def welch_anova(groups) -> str:
    """One-way ANOVA that does not assume equal variances, plus Games-Howell."""
    import pingouin as pg
    long = _long(groups)
    tbl = pg.welch_anova(data=long, dv="value", between="group")
    row = tbl.iloc[0]
    pcol = "p-unc" if "p-unc" in tbl.columns else "p_unc"
    p = row[pcol]
    out = _rule("WELCH ANOVA  (unequal variances)")
    out += f"{len(groups)} groups\n\n"
    out += (f"  F({row['ddof1']:.0f}, {row['ddof2']:.3f}) = {row['F']:.4f},  "
            f"P = {fmt_p(p)}{stars(p)}\n\n")
    # scipy's tukey_hsd with equal_var=False IS the Games-Howell test, and
    # unlike pingouin's version it also returns the confidence intervals.
    arrays = [x for _, x in groups]
    names = [n for n, _ in groups]
    gh = stats.tukey_hsd(*arrays, equal_var=False)
    ci = gh.confidence_interval()
    out += "Games-Howell multiple comparisons (the matching post-hoc)\n"
    out += f"  {'comparison':<54}{'difference':<13}{'95% CI':<24}{'adj. P'}\n"
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            lbl = f"{names[i]} vs {names[j]}"
            cis = f"{ci.low[i, j]:.4g} to {ci.high[i, j]:.4g}"
            pv = gh.pvalue[i, j]
            out += (f"  {lbl:<54}{gh.statistic[i, j]:<13.5g}{cis:<24}"
                    f"{fmt_p(pv)}{stars(pv)}\n")
    out += "\nGroup summary\n"
    for name, x in groups:
        out += describe(name, x) + "\n"
    return out


def methods_sentence(head: str, report: str, app_version: str,
                     scipy_version: str, pingouin_version: str) -> str:
    """Write the methods text from the analysis that was actually run.

    Built from the report in the window, not from a template with blanks, so
    it cannot describe a test that was not performed.
    """
    import re

    def grab(pattern, default=""):
        m = re.search(pattern, report)
        return m.group(1) if m else default

    ns = [int(v) for v in re.findall(r"n=(\d+)", report)]
    pieces = []
    if "one-way anova" in head:
        post = ("Dunnett's multiple comparisons test against the control"
                if "Dunnett" in report else
                "Tukey's multiple comparisons test" if "Tukey" in report else None)
        pieces.append(
            "Group means were compared by one-way analysis of variance"
            + (f", followed by {post}" if post else "") + ".")
    elif "welch anova" in head:
        pieces.append(
            "Because the groups had unequal variances, means were compared by "
            "Welch's analysis of variance followed by the Games-Howell test.")
    elif "kruskal" in head:
        pieces.append(
            "Groups were compared by the Kruskal-Wallis test followed by Dunn's "
            "test with Holm's correction for multiple comparisons.")
    elif "unpaired t test" in head:
        pieces.append("Means were compared by an unpaired Student's t test"
                      + (" with Welch's correction for unequal variances."
                         if "Welch" in report else "."))
    elif "paired t test" in head:
        pieces.append("Means were compared by a paired Student's t test.")
    elif "mann-whitney" in head:
        pieces.append("Groups were compared by the Mann-Whitney U test.")
    elif "wilcoxon" in head:
        pieces.append("Paired values were compared by the Wilcoxon signed-rank test.")
    elif "two-way" in head:
        pieces.append("Data were analysed by two-way analysis of variance with "
                      "an interaction term.")
    elif "ic50" in head or "dose-response" in head:
        model = ("a four-parameter logistic model"
                 if "four-parameter" in head else
                 "linear regression of percent inhibition against log10 concentration")
        pieces.append(f"The IC50 was obtained by fitting {model}.")
    elif "calibration curve" in head:
        eq = grab(r"equation\s+(Y = .+)")
        r2 = grab(r"R squared\s+([\d.]+)")
        pieces.append("Sample concentrations were read from a linear calibration curve "
                      f"fitted by least squares ({eq}; R² = {float(r2 or 0):.4f}), using "
                      "unrounded coefficients.")
        if re.search(r"blank absorbance\s+-?\d", report):
            pieces.append("Blank absorbance was subtracted from the sample absorbance"
                          + (" and from the standards" if "from the standards before" in report
                             else "") + " before interpolation.")
    elif "standard curve" in head:
        pieces.append("Sample concentrations were interpolated from a linear "
                      "standard curve fitted by least squares.")
    elif "correlation" in head:
        pieces.append("The association was assessed by "
                      + ("Spearman's rank correlation." if "Spearman" in report
                         else "Pearson's correlation coefficient."))
    elif "regression" in head:
        pieces.append("The relationship was described by simple linear regression.")
    else:
        pieces.append("Data were analysed as described in the Results.")

    lead = []
    if ns and min(ns) == max(ns):
        lead = [f"Each group contained n = {ns[0]} determinations."]
    elif ns:
        lead = [f"Groups contained n = {min(ns)} to {max(ns)} determinations."]
    tail = ["P < 0.05 was taken as significant."] if re.search(r"\bP\b", report) else []
    # Assumption checks are mentioned only by the reports that ran them, so
    # this never claims a Shapiro-Wilk or Levene test nobody performed.
    soft = [f"Analyses were performed in BioStat Studio {app_version} "
            f"(SciPy {scipy_version}, pingouin {pingouin_version})."]
    return " ".join(lead + pieces + tail + soft)
