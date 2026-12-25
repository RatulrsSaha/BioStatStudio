"""Small dialogs for the Data menu.

Each one gathers settings and returns a plain dict, so the window code stays
free of Qt layout details and the behaviour can be tested without a screen.
"""
from __future__ import annotations

import re

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem,
                               QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from .datamodel import _to_float
from .transforms import percent_inhibition


def _buttons(dlg: QDialog) -> QDialogButtonBox:
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    return box


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #555; font-size: 11px;")
    return lab


class ReplicateDialog(QDialog):
    """How are the replicates arranged, and what should be calculated?"""

    def __init__(self, columns: list[str], selected: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Average replicates")
        self.setMinimumWidth(430)
        lay = QVBoxLayout(self)

        lay.addWidget(QLabel(f"<b>Using {len(selected)} selected column(s)</b>"))
        lay.addWidget(_note("New columns are added. Your raw data is not touched."))

        box = QGroupBox("How are the replicates arranged?")
        bl = QVBoxLayout(box)
        self.r_cols = QRadioButton("Replicates are side by side in columns")
        self.r_rows = QRadioButton("Replicates are stacked down the rows")
        self.r_label = QRadioButton("Rows that share a label are one sample")
        self.r_cols.setChecked(True)
        self.group = QButtonGroup(self)
        for b in (self.r_cols, self.r_rows, self.r_label):
            self.group.addButton(b)
            bl.addWidget(b)
        lay.addWidget(box)

        form = QFormLayout()
        self.sp_every = QSpinBox()
        self.sp_every.setRange(2, 50)
        self.sp_every.setValue(3)
        form.addRow("Replicates per sample", self.sp_every)
        self.cb_label = QComboBox()
        self.cb_label.addItems(columns)
        self.cb_label.setEnabled(False)
        form.addRow("Label column", self.cb_label)
        lay.addLayout(form)
        self.r_label.toggled.connect(self.cb_label.setEnabled)
        self.r_label.toggled.connect(lambda on: self.sp_every.setEnabled(not on))

        out = QGroupBox("Calculate")
        ol = QHBoxLayout(out)
        self.checks = {}
        for name, default in (("mean", True), ("SD", True), ("SEM", False),
                              ("%CV", False), ("n", False)):
            cb = QCheckBox(name)
            cb.setChecked(default)
            self.checks[name] = cb
            ol.addWidget(cb)
        lay.addWidget(out)
        lay.addWidget(_note(
            "%CV is the SD as a percentage of the mean. Above about 15% between "
            "technical replicates usually means a pipetting problem."))
        lay.addWidget(_buttons(self))

    def values(self) -> dict:
        if self.r_cols.isChecked():
            how = "columns"
        elif self.r_rows.isChecked():
            how = "rows"
        else:
            how = "label"
        return {"how": how, "every": self.sp_every.value(),
                "label_col": self.cb_label.currentText(),
                "wanted": [k for k, cb in self.checks.items() if cb.isChecked()]}


class ControlDialog(QDialog):
    """Blank subtraction, or expressing results against a control."""

    def __init__(self, columns: list[str], mode: str, parent=None):
        super().__init__(parent)
        self.mode = mode
        is_blank = mode == "blank"
        self.setWindowTitle("Subtract blank" if is_blank else "Normalise to control")
        self.setMinimumWidth(420)
        lay = QVBoxLayout(self)
        lay.addWidget(_note("New columns are added. Your raw data is not touched."))

        box = QGroupBox("Blank" if is_blank else "Control")
        bl = QVBoxLayout(box)
        self.r_col = QRadioButton("Use the mean of this column")
        self.r_val = QRadioButton("Use this value")
        self.r_col.setChecked(True)
        self.cb_col = QComboBox()
        self.cb_col.addItems(columns)
        self.sp_val = QDoubleSpinBox()
        self.sp_val.setDecimals(6)
        self.sp_val.setRange(-1e9, 1e9)
        self.sp_val.setEnabled(False)
        self.r_val.toggled.connect(self.sp_val.setEnabled)
        self.r_val.toggled.connect(lambda on: self.cb_col.setEnabled(not on))
        bl.addWidget(self.r_col)
        bl.addWidget(self.cb_col)
        bl.addWidget(self.r_val)
        bl.addWidget(self.sp_val)
        lay.addWidget(box)

        if not is_blank:
            self.cb_inhib = QCheckBox("As percent inhibition, not percent of control")
            self.cb_inhib.setChecked(True)
            lay.addWidget(self.cb_inhib)
            lay.addWidget(_note(
                "Percent inhibition is (control - sample) / control x 100, which is "
                "how DPPH scavenging is reported. Percent of control is the same "
                "number subtracted from 100, used for cell viability."))
        lay.addWidget(_buttons(self))

    def values(self) -> dict:
        use_col = self.r_col.isChecked()
        return {"column": self.cb_col.currentText() if use_col else None,
                "value": None if use_col else self.sp_val.value(),
                "inhibition": getattr(self, "cb_inhib", None) is not None
                              and self.cb_inhib.isChecked()}


class TransformDialog(QDialog):
    def __init__(self, names: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Transform")
        lay = QVBoxLayout(self)
        lay.addWidget(_note("New columns are added. Your raw data is not touched."))
        form = QFormLayout()
        self.cb = QComboBox()
        self.cb.addItems(names)
        form.addRow("Transform", self.cb)
        lay.addLayout(form)
        lay.addWidget(_note(
            "log10 is what a dose-response curve needs on its X axis. "
            "Values that cannot be transformed, such as log of zero, become blanks."))
        lay.addWidget(_buttons(self))

    def values(self) -> dict:
        return {"name": self.cb.currentText()}


class StandardCurveDialog(QDialog):
    """Interpolating an unknown from a straight standard curve."""

    def __init__(self, columns: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Interpolate from a standard curve")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.cb_x = QComboBox(); self.cb_x.addItems(columns)
        self.cb_y = QComboBox(); self.cb_y.addItems(columns)
        self.cb_u = QComboBox(); self.cb_u.addItems(columns)
        if len(columns) > 1:
            self.cb_y.setCurrentIndex(1)
        if len(columns) > 2:
            self.cb_u.setCurrentIndex(2)
        form.addRow("Standard concentrations (X)", self.cb_x)
        form.addRow("Standard readings (Y)", self.cb_y)
        form.addRow("Unknown readings", self.cb_u)

        self.sp_dil = QDoubleSpinBox()
        self.sp_dil.setDecimals(4); self.sp_dil.setRange(0.0001, 1e6)
        self.sp_dil.setValue(1.0)
        form.addRow("Dilution factor", self.sp_dil)

        self.sp_conc = QDoubleSpinBox()
        self.sp_conc.setDecimals(6); self.sp_conc.setRange(0.0, 1e6)
        self.sp_conc.setValue(0.0)
        form.addRow("Sample concentration", self.sp_conc)

        self.ed_unit = QLineEdit("mg/g")
        form.addRow("Report as", self.ed_unit)
        lay.addLayout(form)
        lay.addWidget(_note(
            "Leave the sample concentration at zero to stop after the interpolated "
            "concentration. Set it to report content per gram: for a 1 mg/mL extract "
            "enter 1 to get the result per gram."))
        lay.addWidget(_buttons(self))

    def values(self) -> dict:
        return {"x": self.cb_x.currentText(), "y": self.cb_y.currentText(),
                "unknown": self.cb_u.currentText(),
                "dilution": self.sp_dil.value(),
                "sample_conc": self.sp_conc.value() or None,
                "unit": self.ed_unit.text()}


_CONTROL = re.compile(r"control|negative|\bneg\b|\bctrl\b|vehicle", re.I)


class InhibitionDialog(QDialog):
    """Percent inhibition from raw readings, with a preview as you choose."""

    def __init__(self, frame, columns: list[str], ticked: list[str], parent=None):
        super().__init__(parent)
        self.frame = frame
        self.setWindowTitle("Percent inhibition")
        self.setMinimumWidth(500)
        lay = QVBoxLayout(self)
        lay.addWidget(_note("% inhibition = (control \u2212 sample) / control \u00d7 100.  "
                            "New columns are added; your raw data is not touched."))

        lay.addWidget(QLabel("Samples (tick every replicate)"))
        self.ls = QListWidget()
        self.ls.setMaximumHeight(130)
        for c in columns:
            it = QListWidgetItem(c)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c in ticked else Qt.Unchecked)
            self.ls.addItem(it)
        lay.addWidget(self.ls)

        box = QGroupBox("Control (no inhibitor)")
        form = QFormLayout(box)
        self.r_val = QRadioButton("A reading I type")
        self.ed_val = QLineEdit(); self.ed_val.setPlaceholderText("e.g. 1.000")
        self.r_row = QRadioButton("A row of the sheet")
        self.cb_row = QComboBox()
        self.r_col = QRadioButton("Mean of a column")
        self.cb_col = QComboBox(); self.cb_col.addItems(columns)
        for r, w in ((self.r_val, self.ed_val), (self.r_row, self.cb_row),
                     (self.r_col, self.cb_col)):
            form.addRow(r, w)
            r.toggled.connect(w.setEnabled)
            w.setEnabled(False)
        self.ck_own = QCheckBox("Compare each replicate with its own control")
        self.ck_own.setToolTip("Off: every replicate uses the mean of the control row.")
        form.addRow(self.ck_own)
        self.r_row.toggled.connect(self.ck_own.setEnabled)
        self.ck_own.setEnabled(False)
        lay.addWidget(box)

        opts = QFormLayout()
        self.ed_blank = QLineEdit()
        self.ed_blank.setPlaceholderText("optional; taken off control and samples")
        opts.addRow("Blank reading", self.ed_blank)
        lay.addLayout(opts)
        self.ck_mean = QCheckBox("Also add the mean and SD of the replicates")
        self.ck_mean.setChecked(True)
        lay.addWidget(self.ck_mean)
        self.ck_y = QCheckBox("Use the new columns as Y, ready for a graph or IC50")
        self.ck_y.setChecked(True)
        lay.addWidget(self.ck_y)

        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("background: #F7F9FC; border: 1px solid #D5DCE6; padding: 6px;")
        lay.addWidget(self.preview)
        self.buttons = _buttons(self)
        lay.addWidget(self.buttons)

        self._fill_rows()
        control_cols = [c for c in columns if _CONTROL.search(c)]
        named_rows = [i for i in range(self.cb_row.count())
                      if _CONTROL.search(self.cb_row.itemText(i))]
        if control_cols:
            self.cb_col.setCurrentText(control_cols[0]); self.r_col.setChecked(True)
        elif named_rows:
            self.cb_row.setCurrentIndex(named_rows[0]); self.r_row.setChecked(True)
        else:
            self.r_val.setChecked(True)

        self.ls.itemChanged.connect(self.refresh)
        for w in (self.ed_val, self.ed_blank):
            w.textChanged.connect(self.refresh)
        for w in (self.cb_row, self.cb_col):
            w.currentIndexChanged.connect(self.refresh)
        for w in (self.r_val, self.r_row, self.r_col, self.ck_own):
            w.toggled.connect(self.refresh)
        self.refresh()

    def _fill_rows(self):
        text_col = next((c for c in self.frame.columns if any(
            str(v).strip() and _to_float(v) is None for v in self.frame[c])), None)
        for r in range(len(self.frame)):
            if any(_to_float(v) is not None for v in self.frame.iloc[r]):
                name = str(self.frame[text_col].iat[r]).strip() if text_col is not None else ""
                self.cb_row.addItem(f"Row {r + 1}" + (f": {name}" if name else ""), r)

    def samples(self) -> list[str]:
        return [self.ls.item(i).text() for i in range(self.ls.count())
                if self.ls.item(i).checkState() == Qt.Checked]

    def compute(self):
        """(new columns, sentence naming the control). Raises ValueError."""
        cols = self.samples()
        if not cols:
            raise ValueError("Tick at least one sample column.")
        blank = 0.0
        if self.ed_blank.text().strip():
            blank = _to_float(self.ed_blank.text())
            if blank is None:
                raise ValueError(f"'{self.ed_blank.text()}' is not a number for the blank.")
        row = None
        if self.r_val.isChecked():
            control = _to_float(self.ed_val.text())
            if control is None:
                raise ValueError("Type the control reading.")
            said = f"{control:g}"
        elif self.r_row.isChecked():
            row = self.cb_row.currentData()
            if row is None:
                raise ValueError("The sheet has no rows with numbers.")
            cells = {c: _to_float(self.frame[c].iat[row]) for c in cols}
            have = [v for v in cells.values() if v is not None]
            if not have or (self.ck_own.isChecked() and len(have) < len(cells)):
                raise ValueError("That control row has empty cells in the ticked columns.")
            mean = sum(have) / len(have)
            control = cells if self.ck_own.isChecked() else mean
            said = (f"{self.cb_row.currentText()}, each replicate against its own control"
                    if self.ck_own.isChecked() else f"{self.cb_row.currentText()}, mean {mean:.4g}")
        else:
            c = self.cb_col.currentText()
            have = [v for v in map(_to_float, self.frame[c]) if v is not None]
            if not have:
                raise ValueError(f"'{c}' has no numbers in it.")
            control = sum(have) / len(have)
            said = f"mean of '{c}' = {control:.4g} (n = {len(have)})"
        out = percent_inhibition(self.frame, cols, control, blank, row, self.ck_mean.isChecked())
        return out, said + (f"; blank {blank:g} subtracted" if blank else "")

    def refresh(self, *_):
        ok = self.buttons.button(QDialogButtonBox.Ok)
        try:
            out, said = self.compute()
        except ValueError as exc:
            self.preview.setText(str(exc))
            ok.setEnabled(False)
            return
        ok.setEnabled(True)
        n = len(self.samples())
        vals = [v for a in list(out.values())[:n] for v in a if np.isfinite(v)]
        first = list(out.values())[0]
        shown = [f"{v:.2f}" for v in first if np.isfinite(v)][:5]
        text = f"Control: {said}\nFirst column: {', '.join(shown)} %"
        if vals and min(vals) < 0:
            text += ("\nNote: some values are negative, meaning a reading above the control. "
                     "Check the control if you did not expect that.")
        self.preview.setText(text)
