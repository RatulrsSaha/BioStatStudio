"""The data sheet: a pandas DataFrame of text cells, shown in a Qt table.

Why text and not numbers?  A research sheet is half-finished most of the time:
blank cells, a note typed in a corner, a value pasted as "12,4".  Storing text
and converting only when an analysis asks for numbers keeps all of that intact.
"""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
from PySide6.QtGui import QColor
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


def _to_float(text: str):
    """Convert one cell to a float, or None if it is not a number.

    Accepts a comma decimal separator, which is common in pasted data.
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    s = s.replace(",", ".") if s.count(",") == 1 and "." not in s else s
    try:
        value = float(s)
    except ValueError:
        return None
    # "nan" and "inf" parse as floats in Python but are not readings.
    return value if np.isfinite(value) else None


class SheetModel(QAbstractTableModel):
    """Qt's bridge to the DataFrame.

    Qt asks this object what to display; it never touches the DataFrame itself.
    That separation is what lets the Python console work on the same frame.
    """

    def __init__(self, rows: int = 120, cols: int = 12):
        super().__init__()
        self.before_edit = None
        self.roles = {}                 # column name -> "X" or "Y", for display
        self.df = pd.DataFrame(
            [["" for _ in range(cols)] for _ in range(rows)],
            columns=[f"Column {chr(65 + i)}" for i in range(cols)],
            dtype=object,
        )

    # --- the four methods Qt requires -------------------------------------
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role in (Qt.DisplayRole, Qt.EditRole):
            return str(self.df.iat[index.row(), index.column()])
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.BackgroundRole and self.roles:
            tint = {"X": "#E8F1FB", "Y": "#FDF1E3"}.get(
                self.roles.get(self.df.columns[index.column()]))
            return QColor(tint) if tint else None
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid():
            return False
        if str(value) == str(self.df.iat[index.row(), index.column()]):
            return True
        if self.before_edit:
            self.before_edit()          # lets the window save an undo step
        self.df.iat[index.row(), index.column()] = str(value)
        self.dataChanged.emit(index, index, [Qt.DisplayRole])
        return True

    # --- headers ----------------------------------------------------------
    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role not in (Qt.DisplayRole, Qt.EditRole):
            return None
        if orientation == Qt.Horizontal:
            name = str(self.df.columns[section])
            if role == Qt.DisplayRole and name in self.roles:
                return f"{self.roles[name]}:  {name}"
            return name
        return str(section + 1)

    def setHeaderData(self, section, orientation, value, role=Qt.EditRole):
        if orientation != Qt.Horizontal or role != Qt.EditRole:
            return False
        cols = list(self.df.columns)
        name = str(value).strip() or cols[section]
        # Qt and pandas both dislike duplicate column names, so make it unique.
        if name in cols and cols[section] != name:
            n = 2
            while f"{name} {n}" in cols:
                n += 1
            name = f"{name} {n}"
        cols[section] = name
        self.df.columns = cols
        self.headerDataChanged.emit(Qt.Horizontal, section, section)
        return True

    def flags(self, index):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    # --- things the rest of the app needs ---------------------------------
    def numeric(self, col: int | str) -> np.ndarray:
        """The numeric values of one column, with blanks and text dropped."""
        series = self.df.iloc[:, col] if isinstance(col, int) else self.df[col]
        vals = [_to_float(v) for v in series]
        return np.array([v for v in vals if v is not None], dtype=float)

    def numeric_rows(self, col: int | str) -> np.ndarray:
        """One column as numbers with every row kept; blanks become NaN.

        Use this whenever row 3 of one column belongs with row 3 of another
        (X with Y, before with after). `numeric()` closes up the gaps, which
        is right for a group mean and wrong for anything paired by row.
        """
        series = self.df.iloc[:, col] if isinstance(col, int) else self.df[col]
        vals = [_to_float(v) for v in series]
        return np.array([np.nan if v is None else v for v in vals], dtype=float)

    def name(self, col: int) -> str:
        return str(self.df.columns[col])

    def numeric_frame(self) -> pd.DataFrame:
        """The whole sheet as numbers, for the Python console."""
        out = {}
        for c in self.df.columns:
            vals = [_to_float(v) for v in self.df[c]]
            out[c] = pd.Series([np.nan if v is None else v for v in vals])
        return pd.DataFrame(out).dropna(how="all")

    def ensure_size(self, rows: int, cols: int):
        """Grow the sheet so a paste or import fits."""
        if cols > len(self.df.columns):
            for i in range(len(self.df.columns), cols):
                self.df[f"Column {chr(65 + i)}" if i < 26 else f"Column {i+1}"] = ""
        if rows > len(self.df):
            extra = pd.DataFrame(
                [["" for _ in self.df.columns] for _ in range(rows - len(self.df))],
                columns=self.df.columns, dtype=object,
            )
            self.df = pd.concat([self.df, extra], ignore_index=True)

    def paste(self, text: str, row0: int, col0: int):
        """Paste a block copied from Excel (tab separated) or a CSV."""
        lines = [ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            return
        sep = "\t" if "\t" in lines[0] else ("," if "," in lines[0] else "\t")
        block = [ln.split(sep) for ln in lines]
        # A header row is text where the rest of the column is numbers.
        header = None
        if len(block) > 1 and all(_to_float(v) is None and v.strip() for v in block[0]):
            if any(_to_float(v) is not None for v in block[1]):
                header, block = block[0], block[1:]
        self.beginResetModel()
        self.ensure_size(row0 + len(block), col0 + max(len(r) for r in block))
        for r, cells in enumerate(block):
            for c, val in enumerate(cells):
                self.df.iat[row0 + r, col0 + c] = val.strip()
        if header:
            cols = list(self.df.columns)
            for c, val in enumerate(header):
                if val.strip() and col0 + c < len(cols):
                    cols[col0 + c] = val.strip()
            self.df.columns = cols
        self.endResetModel()

    def load_frame(self, frame: pd.DataFrame):
        """Replace the sheet with an imported table."""
        self.beginResetModel()
        text = frame.astype(object).where(frame.notna(), "")
        text = text.map(lambda v: "" if v == "" else str(v))
        pad_rows = max(0, 120 - len(text))
        if pad_rows:
            text = pd.concat(
                [text, pd.DataFrame([["" ] * len(text.columns)] * pad_rows,
                                    columns=text.columns, dtype=object)],
                ignore_index=True)
        self.df = text.reset_index(drop=True)
        self.endResetModel()

    def to_text(self, cols: list[int], sep: str = "\t") -> str:
        """Copy the selected columns out, keeping the header row."""
        names = [self.name(c) for c in cols]
        lines = [sep.join(names)]
        for r in range(len(self.df)):
            row = [str(self.df.iat[r, c]) for c in cols]
            if any(v.strip() for v in row):
                lines.append(sep.join(row))
        return "\n".join(lines)


def read_any(path: str) -> pd.DataFrame:
    """Read csv, tsv, txt or xlsx into a DataFrame of text."""
    low = path.lower()
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path, dtype=object)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(8192)
    sep = "\t" if sample.count("\t") > sample.count(",") else ","
    return pd.read_csv(path, sep=sep, dtype=object, engine="python")


# ---------------------------------------------------------------------
# Editing the sheet
# ---------------------------------------------------------------------
# These live on SheetModel but are written here to keep the Qt plumbing
# above readable. Each one tells the view what is about to change, so the
# table redraws correctly instead of going out of step with the frame.

def _unique_name(cols, base):
    if base not in cols:
        return base
    n = 2
    while f"{base} {n}" in cols:
        n += 1
    return f"{base} {n}"


def _col_letter(i: int) -> str:
    return f"Column {chr(65 + i)}" if i < 26 else f"Column {i + 1}"


def insert_column(self, at: int, name: str | None = None):
    at = max(0, min(at, len(self.df.columns)))
    self.beginInsertColumns(QModelIndex(), at, at)
    cols = list(self.df.columns)
    new = _unique_name(cols, name or _col_letter(len(cols)))
    self.df.insert(at, new, ["" for _ in range(len(self.df))])
    self.endInsertColumns()


def delete_column(self, at: int):
    if not (0 <= at < len(self.df.columns)) or len(self.df.columns) <= 1:
        return
    self.beginRemoveColumns(QModelIndex(), at, at)
    self.df = self.df.drop(columns=[self.df.columns[at]])
    self.endRemoveColumns()


def duplicate_column(self, at: int):
    if not (0 <= at < len(self.df.columns)):
        return
    self.beginInsertColumns(QModelIndex(), at + 1, at + 1)
    src = self.df.columns[at]
    new = _unique_name(list(self.df.columns), f"{src} copy")
    self.df.insert(at + 1, new, self.df.iloc[:, at].values)
    self.endInsertColumns()


def move_column(self, at: int, offset: int):
    target = at + offset
    if not (0 <= at < len(self.df.columns)) or not (0 <= target < len(self.df.columns)):
        return
    self.beginResetModel()
    cols = list(self.df.columns)
    cols.insert(target, cols.pop(at))
    self.df = self.df[cols]
    self.endResetModel()


def insert_row(self, at: int, count: int = 1):
    at = max(0, min(at, len(self.df)))
    self.beginInsertRows(QModelIndex(), at, at + count - 1)
    blank = pd.DataFrame([["" for _ in self.df.columns] for _ in range(count)],
                         columns=self.df.columns, dtype=object)
    self.df = pd.concat([self.df.iloc[:at], blank, self.df.iloc[at:]],
                        ignore_index=True)
    self.endInsertRows()


def delete_row(self, at: int, count: int = 1):
    if not (0 <= at < len(self.df)):
        return
    count = min(count, len(self.df) - at)
    self.beginRemoveRows(QModelIndex(), at, at + count - 1)
    self.df = self.df.drop(self.df.index[at:at + count]).reset_index(drop=True)
    self.endRemoveRows()


def clear_column(self, at: int):
    if 0 <= at < len(self.df.columns):
        self.df.iloc[:, at] = ""
        self.layoutChanged.emit()


def clear_row(self, at: int):
    if 0 <= at < len(self.df):
        self.df.iloc[at, :] = ""
        self.layoutChanged.emit()


def add_columns(self, mapping, after: int | None = None):
    """Append named arrays as new columns. Used by every transform."""
    self.beginResetModel()
    pos = len(self.df.columns) if after is None else after + 1
    for name, values in mapping.items():
        col = _unique_name(list(self.df.columns), name)
        vals = ["" if v is None or (isinstance(v, float) and np.isnan(v))
                else (f"{v:.6g}" if isinstance(v, (int, float, np.floating)) else str(v))
                for v in list(values)]
        if len(vals) < len(self.df):
            vals += [""] * (len(self.df) - len(vals))
        elif len(vals) > len(self.df):
            extra = pd.DataFrame(
                [["" for _ in self.df.columns] for _ in range(len(vals) - len(self.df))],
                columns=self.df.columns, dtype=object)
            self.df = pd.concat([self.df, extra], ignore_index=True)
        self.df.insert(min(pos, len(self.df.columns)), col, vals[:len(self.df)])
        pos += 1
    self.endResetModel()


def snapshot(self):
    return self.df.copy(deep=True)


def restore(self, frame):
    self.beginResetModel()
    self.df = frame
    self.endResetModel()


for _fn in (insert_column, delete_column, duplicate_column, move_column,
            insert_row, delete_row, clear_column, clear_row, add_columns,
            snapshot, restore):
    setattr(SheetModel, _fn.__name__, _fn)
