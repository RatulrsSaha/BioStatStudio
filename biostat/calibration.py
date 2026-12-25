"""Calibration curves: the arithmetic, with no window and no drawing.

    A(corrected)  = A(sample) - A(blank)
    concentration = (A(corrected) - intercept) / slope

Everything here keeps full precision. Rounding happens only when a number is
turned into text, so the concentration never inherits a rounded slope. (It
matters: 0.0055 instead of 0.0055312 moves an answer by about half a percent.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .datamodel import _to_float

# "Gallic acid (µg/mL)" -> name, unit
_NAME_UNIT = re.compile(r"^\s*(.*?)\s*[\(\[]\s*([^()\[\]]+?)\s*[\)\]]\s*$")
_CONC = re.compile(r"\bconc|[munµμp]?g\s*/\s*m?l\b|\bppm\b|\([munµμp]?m\)", re.I)
_ABS = re.compile(r"\babs|\bod\b|absorb|\b\d{3}\s*nm(?![a-z])", re.I)
_WAVE = re.compile(r"(?<!\d)(\d{3,4})\s*nm(?![a-z])", re.I)   # also "765 nm_1"
_BLANKED = re.compile(r"- blank\b|blank[- ]?(corrected|subtracted)|\bcorrected\b", re.I)
_BLANK_ROW = re.compile(r"\bblank\b", re.I)


def looks_blank_corrected(name: str) -> bool:
    """True for a column whose name says the blank has already been taken off."""
    return bool(_BLANKED.search(name))


@dataclass
class Setup:
    """What the user chose. The numbers themselves are read from the sheet."""
    x_col: str = ""
    y_cols: list = field(default_factory=list)
    analyte: str = "Standard"
    unit: str = "µg/mL"
    wavelength: str = ""            # nm, as text; may be empty
    fit_on: str = "means"           # "means" of replicates, or "all" readings
    skip_zero: bool = False         # leave the zero standard out of the fit
    sample_name: str = "Unknown sample"
    sample_abs: float | None = None
    sample_n: int = 1               # replicate readings behind sample_abs
    blank_abs: float | None = None
    already_corrected: bool = False     # blank is off already: do not subtract
    correct_standards: bool = False     # take the same blank off the standards

    @property
    def x_label(self) -> str:
        return f"{self.analyte} concentration ({self.unit})" if self.unit \
            else f"{self.analyte} concentration"

    @property
    def y_label(self) -> str:
        return f"Absorbance at {self.wavelength} nm" if self.wavelength else "Absorbance"


@dataclass
class Result:
    ok: bool
    problem: str = ""
    x: np.ndarray = None            # one entry per standard level (sheet row)
    y_mean: np.ndarray = None
    y_sd: np.ndarray = None         # NaN where there was a single reading
    y_n: np.ndarray = None
    used: np.ndarray = None         # False for standards left out of the fit
    slope: float = np.nan
    intercept: float = np.nan
    r2: float = np.nan
    syx: float = np.nan
    n_fit: int = 0
    raw: float | None = None
    blank: float | None = None      # what was actually subtracted, else None
    corrected: float | None = None
    conc: float | None = None
    ci: tuple | None = None
    warnings: list = field(default_factory=list)

    @property
    def equation(self) -> str:
        return equation_text(self.slope, self.intercept)

    @property
    def r2_text(self) -> str:
        return r2_text(self.r2)

    @property
    def show_projection(self) -> bool:
        """Only draw the projection where it would mean something."""
        return (self.conc is not None and np.isfinite(self.conc) and self.conc >= 0
                and self.conc <= 1.5 * float(np.max(self.x)))


# ------------------------------------------------------------ number to text
def _plain(v: float, sig: int) -> str:
    """`sig` significant figures without scientific notation when readable."""
    if v == 0:
        return "0"
    if not np.isfinite(v):
        return "n/a"
    exp = int(np.floor(np.log10(abs(v))))
    if exp < -5 or exp > 6:
        return f"{v:.{sig - 1}e}"
    return f"{v:.{max(0, sig - 1 - exp)}f}"


def equation_text(slope: float, intercept: float) -> str:
    # Four decimals suit absorbances. A slope smaller than that gets enough
    # decimals to keep four significant figures (0.005531, not 0.0055).
    sign = "-" if intercept < 0 else "+"
    icpt = f"{abs(intercept):.4f}" if abs(intercept) >= 0.001 or intercept == 0 \
        else _plain(abs(intercept), 3)
    return f"Y = {_plain(slope, 4)}X {sign} {icpt}"


def r2_text(r2: float) -> str:
    # Never print a perfect 1.0000 for a fit that is not perfect.
    return "> 0.9999" if 0.99995 <= r2 < 1 - 1e-12 else f"= {r2:.4f}"


def conc_text(v: float) -> str:
    return f"{v:.2f}" if abs(v) >= 1 else _plain(v, 4)


# ------------------------------------------------------- reading the sheet
def _label_column(frame):
    """The first mostly-text column, which usually names the rows."""
    for c in frame.columns:
        cells = [str(v).strip() for v in frame[c] if str(v).strip()]
        if cells and sum(_to_float(v) is None for v in cells) >= 0.6 * len(cells):
            return c
    return None


def guess_setup(frame, selected=None) -> Setup | None:
    """Work out which columns are the standards; None if it is not clear.

    With columns selected, the first is X and the rest are replicates of Y.
    """
    cols = [str(c) for c in frame.columns]
    if selected and len(selected) >= 2:
        x_col, y_cols = selected[0], list(selected[1:])
    else:
        numeric = [c for c in cols if sum(_to_float(v) is not None for v in frame[c]) >= 3]
        xs = [c for c in numeric if _CONC.search(c) and not _ABS.search(c)]
        if not xs:
            return None
        x_col = xs[0]
        y_cols = [c for c in numeric if c != x_col and _ABS.search(c)]
        if not y_cols:
            return None
        # Do not average raw columns together with their own corrected copies.
        plain = [c for c in y_cols if not looks_blank_corrected(c)]
        y_cols = plain or y_cols
    s = Setup(x_col=x_col, y_cols=y_cols)
    m = _NAME_UNIT.match(x_col)
    if m and m.group(1):
        s.analyte, s.unit = m.group(1), m.group(2)
    else:
        s.analyte, s.unit = x_col, ""
    s.analyte = re.sub(r"\s*\b(conc\w*\.?)\s*$", "", s.analyte, flags=re.I) or "Standard"
    w = _WAVE.search(" ".join(y_cols))
    s.wavelength = w.group(1) if w else ""
    s.already_corrected = all(looks_blank_corrected(c) for c in y_cols)
    return s


def sheet_samples(frame, s: Setup) -> list[dict]:
    """Rows with readings but no concentration: these are the unknowns.

    Rows named "blank" are flagged so they can be offered as the blank
    instead of being mistaken for a sample.
    """
    if s.x_col not in frame.columns or any(c not in frame.columns for c in s.y_cols):
        return []
    labels = _label_column(frame)
    out = []
    for r in range(len(frame)):
        if _to_float(frame[s.x_col].iat[r]) is not None:
            continue
        vals = [_to_float(frame[c].iat[r]) for c in s.y_cols]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        name = str(frame[labels].iat[r]).strip() if labels else ""
        out.append({"row": r, "name": name or f"Row {r + 1}",
                    "mean": float(np.mean(vals)), "n": len(vals),
                    "is_blank": bool(_BLANK_ROW.search(name))})
    return out


# ------------------------------------------------------------- calculation
def compute(frame, s: Setup) -> Result:
    """Fit the standards in `frame` and read the sample off the line."""
    missing = [c for c in [s.x_col, *s.y_cols] if c not in frame.columns]
    if missing or not s.y_cols:
        return Result(False, "Choose the columns that hold the standards."
                      + (f" Not in the sheet: {', '.join(missing)}." if missing else ""))

    # Correction is applied before anything else, and at most once.
    subtract = s.blank_abs if (s.blank_abs is not None and not s.already_corrected) else None
    off_standards = subtract if (subtract is not None and s.correct_standards) else 0.0

    x, mean, sd, count, px, py = [], [], [], [], [], []
    for r in range(len(frame)):                      # row by row, so X keeps its Y
        xv = _to_float(frame[s.x_col].iat[r])
        ys = [_to_float(frame[c].iat[r]) for c in s.y_cols]
        ys = [v - off_standards for v in ys if v is not None]
        if xv is None or not ys:
            continue
        x.append(xv); mean.append(np.mean(ys)); count.append(len(ys))
        sd.append(np.std(ys, ddof=1) if len(ys) > 1 else np.nan)
        px += [xv] * len(ys); py += ys
    x, mean, sd, count = (np.array(v, float) for v in (x, mean, sd, count))
    px, py = np.array(px, float), np.array(py, float)
    used = ~((x == 0) & s.skip_zero)
    fx, fy = (x[used], mean[used]) if s.fit_on == "means" else \
        (px[~((px == 0) & s.skip_zero)], py[~((px == 0) & s.skip_zero)])
    if len(np.unique(fx)) < 3:
        return Result(False, "A calibration line needs at least 3 different "
                             "standard concentrations with readings.")

    fit = stats.linregress(fx, fy)
    n = len(fx)
    resid = fy - (fit.intercept + fit.slope * fx)
    syx = float(np.sqrt((resid ** 2).sum() / (n - 2)))
    res = Result(True, x=x, y_mean=mean, y_sd=sd, y_n=count, used=used,
                 slope=float(fit.slope), intercept=float(fit.intercept),
                 r2=float(fit.rvalue ** 2), syx=syx, n_fit=n)
    warn = res.warnings
    if fit.slope == 0:
        return Result(False, "The standards do not change with concentration, "
                             "so nothing can be read off this line.")
    if fit.slope < 0:
        warn.append("The line slopes downwards: absorbance falls as concentration rises. "
                    "Check that the columns are the right way round.")
    if res.r2 < 0.99:
        warn.append(f"R² is {res.r2:.4f}. Many assay protocols ask for 0.99 or better.")
    if s.sample_abs is None:
        return res

    res.raw = float(s.sample_abs)
    res.blank = subtract
    res.corrected = res.raw - (subtract or 0.0)
    res.conc = (res.corrected - res.intercept) / res.slope       # unrounded

    # Classical inverse-prediction interval. A mean of m readings compared
    # with standards that are themselves means counts as one observation.
    m = 1 if s.fit_on == "means" else max(1, s.sample_n)
    if n > 2:
        sxx = ((fx - fx.mean()) ** 2).sum()
        se = syx / abs(res.slope) * np.sqrt(1 / m + 1 / n + (res.conc - fx.mean()) ** 2 / sxx)
        t = stats.t.ppf(0.975, n - 2)
        res.ci = (res.conc - t * se, res.conc + t * se)

    lo, hi = float(mean[used].min()), float(mean[used].max())
    if res.conc < 0:
        warn.append(f"The concentration is negative ({conc_text(res.conc)} {s.unit}), which is "
                    "impossible. The corrected absorbance is below the line's intercept "
                    f"({res.intercept:.4f}).")
    if not lo <= res.corrected <= hi:
        side = "above" if res.corrected > hi else "below"
        advice = ("Dilute the sample and read it again." if side == "above"
                  else "Use a more concentrated sample.")
        warn.append(f"Corrected absorbance {res.corrected:.3f} is {side} the standards "
                    f"({lo:.3f} to {hi:.3f}), so this is an extrapolation. {advice}")
    if subtract is not None:
        _double_correction(res, s, subtract, warn)
    return res


def _double_correction(res: Result, s: Setup, blank: float, warn: list):
    """Warn when the line already contains the blank being subtracted.

    Standards read without subtracting the reagent blank carry it in the
    intercept. (A - intercept) then removes it once, and taking it off the
    sample as well removes it twice.
    """
    if any(looks_blank_corrected(c) for c in s.y_cols):
        warn.append("The column name says the blank was already subtracted. Tick "
                    "'Already blank-corrected' unless this is a different blank.")
        return
    if s.correct_standards or blank <= 0:
        return
    zero = res.y_mean[res.x == 0]
    near = [res.intercept] + [float(z) for z in zero]
    if any(v > 0 and abs(blank - v) <= 0.25 * v for v in near):
        warn.append(
            f"Possible double correction. The standards still contain about "
            f"{res.intercept:.3f} of background (the intercept), and the equation already "
            f"removes it. If {blank:g} is that same reagent blank, tick 'Subtract it from the "
            "standards too'. If it is the extract's own colour, ignore this.")


# ------------------------------------------------------------------ report
def report(s: Setup, r: Result) -> str:
    rule = "CALIBRATION CURVE  (linear regression)\n" + "-" * 64 + "\n"
    if not r.ok:
        return rule + r.problem + "\n"
    row = lambda k, v: f"  {k:<30}{v}\n"
    out = rule
    out += f"{s.analyte} standards, {int(r.used.sum())} levels fitted"
    out += (" (replicate means)" if s.fit_on == "means" else f" ({r.n_fit} single readings)")
    out += ", zero standard left out\n\n" if s.skip_zero and (~r.used).any() else "\n\n"
    out += row("equation", r.equation)
    out += row("R squared", f"{r.r2:.6f}")
    out += row("slope (used unrounded)", f"{r.slope:.10g}")
    out += row("intercept (used unrounded)", f"{r.intercept:.10g}")
    out += row("Sy.x", f"{r.syx:.6g}")
    out += f"\n  {'conc.':<12}{'mean abs.':<12}{'SD':<12}{'n':<4}\n"
    for xv, yv, sv, nv, u in zip(r.x, r.y_mean, r.y_sd, r.y_n, r.used):
        sds = f"{sv:.4f}" if np.isfinite(sv) else "-"
        out += f"  {xv:<12g}{yv:<12.4f}{sds:<12}{int(nv):<4}{'' if u else 'not fitted'}\n"
    if r.conc is not None:
        reps = f"  (mean of {s.sample_n} readings)" if s.sample_n > 1 else ""
        if r.blank is not None:
            blank = f"{r.blank:.4f}"
        else:
            blank = "not subtracted" + (" (data already blank-corrected)"
                                        if s.already_corrected else "")
        out += f"\n{s.sample_name}\n"
        out += row("raw absorbance", f"{r.raw:.4f}{reps}")
        out += row("blank absorbance", blank)
        out += row("A(corrected)", f"{r.corrected:.4f}")
        out += row("concentration", f"{conc_text(r.conc)} {s.unit}  ({s.analyte} equivalent)")
        if r.ci:
            out += row("95% CI", f"{conc_text(r.ci[0])} to {conc_text(r.ci[1])} {s.unit}")
        out += (f"\n  ({r.corrected:.6g} - {r.intercept:.6g}) / {r.slope:.6g}"
                f" = {r.conc:.6g}\n")
    if r.blank is not None and s.correct_standards:
        out += "\nThe same blank was subtracted from the standards before fitting.\n"
    for w in r.warnings:
        out += f"\nWARNING: {w}\n"
    return out
