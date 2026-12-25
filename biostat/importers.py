"""Reading data files.

Supports CSV, TSV, plain text, Excel, JSON and both Prism formats.

On Prism: since Prism 5 the .pzfx format is XML. The newer .prism project
file is a zip archive whose data tables are plain CSV, so it can be read as
well. Only the old binary .pzf resists; re-save those from Prism as PZFX.
"""
from __future__ import annotations

import csv
import json
import os
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

PRISM_NS = "http://graphpad.com/prism/Prism.htm"


# --------------------------------------------------------------- Prism
def _tag(el) -> str:
    """Local tag name, with any XML namespace stripped off."""
    return el.tag.rsplit("}", 1)[-1]


def _kids(el, name: str):
    return [c for c in el if _tag(c) == name]


def _title(el, default: str = "") -> str:
    t = _kids(el, "Title")
    if not t:
        return default
    # A title can hold formatting tags, so gather all the text inside it.
    return "".join(t[0].itertext()).strip() or default


def _subcolumn_values(sub) -> list:
    """One subcolumn as a list, keeping row positions.

    A <d> marked Excluded is a point the user switched off in Prism: it keeps
    its row but becomes missing. An empty <d> is simply a blank cell.
    """
    out = []
    for d in _kids(sub, "d"):
        if d.attrib.get("Excluded") in ("1", "true", "True"):
            out.append(np.nan)
            continue
        text = (d.text or "").strip()
        if not text:
            out.append(np.nan)
            continue
        try:
            out.append(float(text))
        except ValueError:
            out.append(text)            # keep text cells rather than dropping
    return out


def _suffixes(yformat: str, n: int) -> list[str]:
    """Prism stores replicates, or mean/SD/N, as subcolumns of one column."""
    fmt = (yformat or "").lower()
    if n <= 1:
        return [""]
    if fmt in ("sen", "mean-sem-n", "seplusminusn"):
        base = ["Mean", "SEM", "N"]
    elif fmt in ("sdn", "mean-sd-n"):
        base = ["Mean", "SD", "N"]
    elif fmt in ("upper-lower-limits", "low-high"):
        base = ["Mean", "Lower", "Upper"]
    else:
        base = [str(i + 1) for i in range(n)]
    base = (base * ((n // len(base)) + 1))[:n]
    return [f"_{s}" for s in base]


def _parse_prism_table(table) -> pd.DataFrame:
    cols: dict[str, list] = {}

    def add(name: str, values: list):
        base = name or "Column"
        key, n = base, 2
        while key in cols:
            key = f"{base} {n}"
            n += 1
        cols[key] = values

    for rt in _kids(table, "RowTitlesColumn"):
        for sub in _kids(rt, "Subcolumn"):
            vals = _subcolumn_values(sub)
            if vals:
                add(_title(rt, "Row titles"), vals)

    xfmt = table.attrib.get("XFormat", "")
    for xc in _kids(table, "XColumn") + _kids(table, "XAdvancedColumn"):
        subs = _kids(xc, "Subcolumn")
        sfx = _suffixes(xfmt, len(subs))
        for i, sub in enumerate(subs):
            add(_title(xc, "X") + sfx[i], _subcolumn_values(sub))

    yfmt = table.attrib.get("YFormat", "")
    for yc in _kids(table, "YColumn") + _kids(table, "YAdvancedColumn"):
        subs = _kids(yc, "Subcolumn")
        sfx = _suffixes(yfmt, len(subs))
        for i, sub in enumerate(subs):
            add(_title(yc, "Y") + sfx[i], _subcolumn_values(sub))

    if not cols:
        return pd.DataFrame()
    longest = max(len(v) for v in cols.values())
    for k, v in cols.items():
        cols[k] = v + [np.nan] * (longest - len(v))
    return pd.DataFrame(cols)


def read_prism(path: str) -> dict[str, pd.DataFrame]:
    """Every data table in a .pzfx file, keyed by its title."""
    root = ET.parse(path).getroot()
    if _tag(root) != "GraphPadPrismFile":
        raise ValueError("This is not a Prism .pzfx file.")
    tables: dict[str, pd.DataFrame] = {}
    for i, table in enumerate(e for e in root.iter() if _tag(e) == "Table"):
        frame = _parse_prism_table(table)
        if frame.empty:
            continue
        name = _title(table, f"Table {i + 1}")
        while name in tables:
            name += " (2)"
        tables[name] = frame
    if not tables:
        raise ValueError("No data tables were found in that Prism file.")
    return tables


# ------------------------------------------------- Prism .prism (zip)
def _zread_json(z: zipfile.ZipFile, name: str):
    try:
        with z.open(name) as fh:
            return json.load(fh)
    except KeyError:
        return None


def read_prism_project(path: str) -> dict[str, pd.DataFrame]:
    """Data tables from a .prism project file.

    The archive holds, for each sheet, a sheet.json naming the table and its
    data sets, and a data.csv with the raw values and no header row. The
    column headings live in separate files under data/sets, so the titles are
    joined back on by position here.
    """
    out: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        doc = _zread_json(z, "document.json")
        if doc is None:
            raise ValueError("This does not look like a Prism .prism file.")
        sheet_ids = (doc.get("sheets") or {}).get("data") or []

        def set_title(uid, fallback):
            js = _zread_json(z, f"data/sets/{uid}.json") if uid else None
            return (js or {}).get("title") or fallback

        for sid in sheet_ids:
            sheet = _zread_json(z, f"data/sheets/{sid}/sheet.json")
            if not sheet:
                continue
            table = sheet.get("table") or {}
            tid = table.get("uid")
            csv_name = f"data/tables/{tid}/data.csv"
            if not tid or csv_name not in names:
                continue
            with z.open(csv_name) as fh:
                rows = list(csv.reader(
                    (line.decode("utf-8", "replace") for line in fh)))
            rows = [r for r in rows if any(c.strip() for c in r)]
            if not rows:
                continue
            width = max(len(r) for r in rows)

            # Rebuild the column headings in the order the CSV stores them:
            # row titles, then X, then each Y data set split into replicates.
            headings: list[str] = []
            if table.get("rowTitlesDataSet"):
                headings.append(set_title(table["rowTitlesDataSet"], "Row"))
            if table.get("xDataSet"):
                headings.append(set_title(table["xDataSet"], "X"))
            reps = int(table.get("replicatesCount") or 1)
            for uid in (table.get("dataSets") or []):
                base = set_title(uid, "Y")
                if reps > 1:
                    headings += [f"{base}_{i + 1}" for i in range(reps)]
                else:
                    headings.append(base)
            while len(headings) < width:
                headings.append(f"Column {len(headings) + 1}")
            headings = headings[:width]

            padded = [r + [""] * (width - len(r)) for r in rows]
            frame = pd.DataFrame(padded, columns=_unique(headings), dtype=object)
            title = sheet.get("title") or f"Sheet {len(out) + 1}"
            if str(table.get("format", "")).lower() == "view":
                title += "  (results)"      # Prism recomputes these, not raw data
            while title in out:
                title += " (2)"
            out[title] = frame
    if not out:
        raise ValueError("No data tables were found in that Prism project.")
    return out


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n} {seen[n]}")
        else:
            seen[n] = 1
            out.append(n)
    return out


# ---------------------------------------------------------------- JSON
def read_json_table(path: str) -> pd.DataFrame:
    """A list of records, a dict of columns, or anything pandas can flatten."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        # A dict of equal-length lists is a table; anything else gets flattened.
        vals = list(data.values())
        if vals and all(isinstance(v, list) for v in vals):
            longest = max(len(v) for v in vals)
            if all(len(v) == longest for v in vals):
                return pd.DataFrame(data)
            return pd.DataFrame({k: pd.Series(v) for k, v in data.items()})
        for v in data.values():                       # a table nested one level down
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v)
        return pd.json_normalize(data)
    raise ValueError("That JSON file does not contain a table.")


# -------------------------------------------------------------- generic
FILE_FILTER = (
    "All supported (*.csv *.tsv *.txt *.xlsx *.xlsm *.xls *.json *.pzfx *.prism);;"
    "CSV and text (*.csv *.tsv *.txt);;"
    "Excel (*.xlsx *.xlsm *.xls);;"
    "JSON (*.json);;"
    "Prism (*.pzfx *.prism);;"
    "All files (*)"
)


def read_any(path: str) -> dict[str, pd.DataFrame]:
    """Read any supported file. Returns {sheet or table name: DataFrame}."""
    low = path.lower()
    if low.endswith(".pzfx"):
        return read_prism(path)
    if low.endswith(".pzf"):
        raise ValueError(
            "Old-style binary .pzf files cannot be read.\n\n"
            "Open it in Prism and use File > Save As, choosing the PZFX "
            "format, then import that.")
    if low.endswith(".prism"):
        return read_prism_project(path)
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        sheets = pd.read_excel(path, dtype=object, sheet_name=None)
        return {k: v for k, v in sheets.items() if not v.empty} or {"Sheet1": pd.DataFrame()}
    if low.endswith(".json"):
        return {"data": read_json_table(path)}
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(8192)
    if sample.count("\t") > sample.count(","):
        sep = "\t"
    elif sample.count(";") > sample.count(","):
        sep = ";"
    else:
        sep = ","
    return {"data": pd.read_csv(path, sep=sep, dtype=object, engine="python")}
