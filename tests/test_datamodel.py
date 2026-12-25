"""The sheet must survive the messy things people paste into it."""
import numpy as np
import pandas as pd

from biostat.datamodel import SheetModel, _to_float


def test_number_parsing():
    assert _to_float("12.5") == 12.5
    assert _to_float("12,5") == 12.5          # comma decimal
    assert _to_float("  7 ") == 7.0
    assert _to_float("") is None
    assert _to_float("n/a") is None


def test_paste_detects_a_header_row():
    m = SheetModel(20, 4)
    m.paste("Control\tTreated\n1.0\t2.0\n3.0\t4.0", 0, 0)
    assert list(m.df.columns)[:2] == ["Control", "Treated"]
    assert list(m.numeric(0)) == [1.0, 3.0]


def test_paste_without_a_header():
    m = SheetModel(20, 4)
    m.paste("1.0\t2.0\n3.0\t4.0", 0, 0)
    assert list(m.numeric(0)) == [1.0, 3.0]
    assert list(m.df.columns)[0] == "Column A"


def test_blank_cells_are_skipped_not_zeroed():
    m = SheetModel(20, 2)
    for r, v in enumerate(["1", "", "3"]):
        m.df.iat[r, 0] = v
    assert list(m.numeric(0)) == [1.0, 3.0]


def test_paste_grows_the_sheet():
    m = SheetModel(5, 2)
    block = "\n".join("\t".join(str(r * 3 + c) for c in range(4)) for r in range(30))
    m.paste(block, 0, 0)
    assert len(m.df) >= 30 and len(m.df.columns) >= 4


def test_duplicate_column_names_are_made_unique():
    from PySide6.QtCore import Qt
    m = SheetModel(5, 3)
    m.setHeaderData(1, Qt.Horizontal, "Dose")
    m.setHeaderData(2, Qt.Horizontal, "Dose")
    assert len(set(m.df.columns)) == len(m.df.columns)
