"""Turning raw assay readings into something you can analyse.

Everything here returns NEW columns. Raw data is never overwritten, because
a plate reading you have lost is gone for good and a mistake in a transform
is only noticed much later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _nums(series) -> np.ndarray:
    """A column as floats, with blanks and text as NaN (positions kept)."""
    from .datamodel import _to_float        # same rules as the sheet itself
    vals = [_to_float(v) for v in series]
    return np.array([np.nan if v is None else v for v in vals], dtype=float)


def _stats_block(block: np.ndarray, wanted: list[str]) -> dict[str, np.ndarray]:
    """mean / SD / SEM / %CV / n down `block`'s second axis.

    A sample with no readings at all, or only one, is left as a blank rather
    than reported as zero. numpy warns about those rows, so the warnings are
    silenced here instead of leaving noise in the console.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        n = np.sum(~np.isnan(block), axis=1).astype(float)
        mean = np.nanmean(block, axis=1)
        sd = np.nanstd(block, axis=1, ddof=1)
    sem = np.where(n > 1, sd / np.sqrt(np.maximum(n, 1)), np.nan)
    cv = np.where(mean != 0, sd / np.abs(mean) * 100.0, np.nan)
    table = {"mean": mean, "SD": sd, "SEM": sem, "%CV": cv, "n": n}
    return {k: table[k] for k in wanted if k in table}


def average_across_columns(frame: pd.DataFrame, columns: list[str], every: int,
                           wanted: list[str]) -> dict[str, np.ndarray]:
    """Every `every` adjacent columns are one sample.

    Nine columns with every=3 gives three samples. This is the layout you get
    when a plate reader writes each replicate as its own column.
    """
    out: dict[str, np.ndarray] = {}
    for start in range(0, len(columns), every):
        chunk = columns[start:start + every]
        if not chunk:
            continue
        block = np.column_stack([_nums(frame[c]) for c in chunk])
        label = chunk[0] if len(chunk) == 1 else f"{chunk[0]}..{chunk[-1]}"
        for key, vals in _stats_block(block, wanted).items():
            out[f"{label} {key}"] = vals
    return out


def average_down_rows(frame: pd.DataFrame, columns: list[str], every: int,
                      wanted: list[str]) -> dict[str, np.ndarray]:
    """Every `every` consecutive rows in each column are one sample."""
    out: dict[str, np.ndarray] = {}
    for col in columns:
        vals = _nums(frame[col])
        groups = int(np.ceil(len(vals) / every))
        block = np.full((groups, every), np.nan)
        for g in range(groups):
            piece = vals[g * every:(g + 1) * every]
            block[g, :len(piece)] = piece
        # Drop trailing groups that are entirely empty.
        keep = ~np.all(np.isnan(block), axis=1)
        block = block[keep]
        for key, v in _stats_block(block, wanted).items():
            out[f"{col} {key}"] = v
    return out


def average_by_label(frame: pd.DataFrame, label_col: str, columns: list[str],
                     wanted: list[str]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Rows sharing a label in `label_col` are one sample."""
    labels = [str(v).strip() for v in frame[label_col]]
    order: list[str] = []
    for lab in labels:
        if lab and lab not in order:
            order.append(lab)
    out: dict[str, np.ndarray] = {}
    for col in columns:
        vals = _nums(frame[col])
        rows = []
        for lab in order:
            idx = [i for i, l in enumerate(labels) if l == lab]
            rows.append([vals[i] for i in idx])
        width = max((len(r) for r in rows), default=0)
        block = np.full((len(order), max(width, 1)), np.nan)
        for i, r in enumerate(rows):
            block[i, :len(r)] = r
        for key, v in _stats_block(block, wanted).items():
            out[f"{col} {key}"] = v
    return out, order


def subtract_blank(frame: pd.DataFrame, columns: list[str],
                   blank_col: str | None, blank_value: float | None
                   ) -> dict[str, np.ndarray]:
    """Take the blank off each reading."""
    blank = (float(np.nanmean(_nums(frame[blank_col])))
             if blank_col else float(blank_value))
    return {f"{c} - blank": _nums(frame[c]) - blank for c in columns}


def normalise_to_control(frame: pd.DataFrame, columns: list[str],
                         control_col: str | None, control_value: float | None,
                         as_inhibition: bool) -> dict[str, np.ndarray]:
    """Percent of control, or percent inhibition relative to it.

    This is how DPPH scavenging and cell-viability results are reported.
    """
    ctrl = (float(np.nanmean(_nums(frame[control_col])))
            if control_col else float(control_value))
    out: dict[str, np.ndarray] = {}
    if not ctrl:
        return out
    for c in columns:
        vals = _nums(frame[c])
        if as_inhibition:
            out[f"{c} % inhibition"] = (ctrl - vals) / ctrl * 100.0
        else:
            out[f"{c} % of control"] = vals / ctrl * 100.0
    return out


def percent_inhibition(frame: pd.DataFrame, columns: list[str], control,
                       blank: float = 0.0, control_row: int | None = None,
                       mean_sd: bool = False) -> dict[str, np.ndarray]:
    """(control - sample) / control x 100, for every reading.

    control      one number, or {column: number} so that each replicate is
                 compared with its own control
    blank        taken off the control and the samples alike
    control_row  the sheet row holding the control, left empty in the output
    mean_sd      also give the mean and SD across the replicate columns
    """
    out: dict[str, np.ndarray] = {}
    for c in columns:
        ctrl = (control[c] if isinstance(control, dict) else control) - blank
        if not np.isfinite(ctrl) or ctrl == 0:
            raise ValueError("The control is zero or empty after the blank is removed.")
        pct = (ctrl - (_nums(frame[c]) - blank)) / ctrl * 100.0
        if control_row is not None:
            pct[control_row] = np.nan
        out[f"{c} % inhibition"] = pct
    if mean_sd and len(columns) > 1:
        block = np.array(list(out.values()))
        n = np.isfinite(block).sum(axis=0)
        with np.errstate(all="ignore"):
            total = np.nansum(block, axis=0)
            mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
            ss = np.nansum((block - mean) ** 2, axis=0)
            sd = np.where(n > 1, np.sqrt(ss / np.maximum(n - 1, 1)), np.nan)
        out["Mean % inhibition"], out["SD of % inhibition"] = mean, sd
    return out


TRANSFORMS = {
    "log10(Y)": (np.log10, "log10"),
    "ln(Y)": (np.log, "ln"),
    "sqrt(Y)": (np.sqrt, "sqrt"),
    "Y squared": (lambda v: v ** 2, "squared"),
    "1 / Y": (lambda v: 1.0 / v, "reciprocal"),
    "Y x 100": (lambda v: v * 100.0, "x100"),
}


def transform(frame: pd.DataFrame, columns: list[str], name: str
              ) -> dict[str, np.ndarray]:
    fn, suffix = TRANSFORMS[name]
    out = {}
    for c in columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = fn(_nums(frame[c]))
        out[f"{c} {suffix}"] = np.where(np.isfinite(vals), vals, np.nan)
    return out
