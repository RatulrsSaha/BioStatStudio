"""The calibration panel beside the figure.

It holds the inputs (sample, blank) and shows the outputs (raw, blank,
corrected, concentration, warnings). It does no arithmetic: every change calls
calibration.compute() again, so the panel, the graph and the report always
show the same numbers.
"""
from __future__ import annotations

from dataclasses import asdict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)

from . import calibration as C
from .datamodel import _to_float
from .dialogs import _buttons, _note


class CalibrationPanel(QGroupBox):
    changed = Signal()              # any input changed: recompute and redraw
    columns_wanted = Signal()       # the "Change columns" button
    report_wanted = Signal()

    def __init__(self, parent=None):
        super().__init__("Calibration", parent)
        self.setup: C.Setup | None = None
        self._samples: list[dict] = []
        self._typed_name = "Unknown sample"
        lay = QVBoxLayout(self)

        self.lb_cols = _note("")
        lay.addWidget(self.lb_cols)
        btn = QPushButton("Change columns or units...")
        btn.clicked.connect(self.columns_wanted)
        lay.addWidget(btn)

        form = QFormLayout()
        self.cb_fit = QComboBox()
        self.cb_fit.addItem("Replicate means", "means")
        self.cb_fit.addItem("Every reading", "all")
        form.addRow("Fit to", self.cb_fit)
        self.ck_zero = QCheckBox("Leave out the zero standard")
        form.addRow(self.ck_zero)

        self.cb_sample = QComboBox()
        self.cb_sample.setToolTip("Rows with readings but no concentration are offered here")
        form.addRow("Sample", self.cb_sample)
        self.ed_name = QLineEdit()
        form.addRow("Sample name", self.ed_name)
        self.ed_abs = QLineEdit(); self.ed_abs.setPlaceholderText("e.g. 0.674")
        form.addRow("Sample absorbance", self.ed_abs)
        self.ed_blank = QLineEdit(); self.ed_blank.setPlaceholderText("empty = no correction")
        form.addRow("Blank absorbance", self.ed_blank)
        self.ck_done = QCheckBox("Already blank-corrected")
        self.ck_done.setToolTip("Tick if the instrument subtracted the blank itself.\n"
                                "The blank above is then ignored, never subtracted twice.")
        form.addRow(self.ck_done)
        self.ck_std = QCheckBox("Subtract it from the standards too")
        self.ck_std.setToolTip("Use this when the blank is the reagent blank and the\n"
                               "standards were read without subtracting it.")
        form.addRow(self.ck_std)
        lay.addLayout(form)

        self.lb_out = QLabel()
        self.lb_out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_out.setWordWrap(True)
        lay.addWidget(self.lb_out)
        self.lb_warn = QLabel()
        self.lb_warn.setWordWrap(True)
        self.lb_warn.setStyleSheet("background: #FFF4D6; color: #5C4300;"
                                   "border: 1px solid #E3C770; padding: 6px;")
        lay.addWidget(self.lb_warn)
        btn_rep = QPushButton("Write full report to Results")
        btn_rep.clicked.connect(self.report_wanted)
        lay.addWidget(btn_rep)

        self.cb_sample.currentIndexChanged.connect(self._sample_picked)
        for w in (self.ed_name, self.ed_abs, self.ed_blank):
            w.textEdited.connect(self._emit)
        for w in (self.ck_zero, self.ck_done, self.ck_std):
            w.toggled.connect(self._emit)
        self.cb_fit.currentIndexChanged.connect(self._emit)

    # ------------------------------------------------------------ loading
    def load(self, setup: C.Setup, frame):
        """Start from a fresh setup, choosing the sheet's first sample row."""
        self.setup = setup
        self.blockSignals(True)
        self.cb_fit.setCurrentIndex(max(0, self.cb_fit.findData(setup.fit_on)))
        self.ck_zero.setChecked(setup.skip_zero)
        self.ck_done.setChecked(setup.already_corrected)
        self.ck_std.setChecked(setup.correct_standards)
        self.ed_blank.setText("" if setup.blank_abs is None else f"{setup.blank_abs:g}")
        self._samples = []
        self.refresh_samples(frame, first=True)
        self.blockSignals(False)
        self.read()

    def state(self) -> dict:
        """The inputs, for the project file."""
        return {"setup": asdict(self.setup), "row": self.cb_sample.currentData(),
                "name": self.ed_name.text(), "abs": self.ed_abs.text(),
                "blank": self.ed_blank.text()}

    def restore(self, st: dict, frame):
        self.load(C.Setup(**st["setup"]), frame)
        self.blockSignals(True)
        i = self.cb_sample.findData(st["row"]) if st["row"] else self.cb_sample.count() - 1
        self.cb_sample.setCurrentIndex(i)
        self.ed_name.setText(st["name"])
        if not st["row"]:
            self.ed_abs.setText(st["abs"])
        self.ed_blank.setText(st["blank"])
        self.blockSignals(False)
        self.read()

    def refresh_samples(self, frame, first=False):
        """Re-read the sample rows after the sheet changed."""
        old = None if first else self.cb_sample.currentData()
        found = C.sheet_samples(frame, self.setup)
        blanks = [f for f in found if f["is_blank"]]
        self._samples = [f for f in found if not f["is_blank"]]
        self.ed_blank.setPlaceholderText(
            f"the sheet's blank row reads {blanks[0]['mean']:.4g}" if blanks
            else "empty = no correction")
        self.cb_sample.blockSignals(True)
        self.cb_sample.clear()
        for f in self._samples:
            tail = f" (mean of {f['n']})" if f["n"] > 1 else ""
            self.cb_sample.addItem(f["name"] + tail, f["name"])
        self.cb_sample.addItem("Type it in", None)
        idx = 0 if first else self.cb_sample.findData(old) if old is not None else \
            self.cb_sample.count() - 1
        if idx < 0:                              # that row has gone from the sheet
            idx = self.cb_sample.count() - 1
            self.ed_abs.clear()
        self.cb_sample.setCurrentIndex(idx)
        self.cb_sample.blockSignals(False)
        self._show_sample(keep_name=not first)

    def _show_sample(self, keep_name=False):
        """Mirror the chosen row into the boxes; typing is off for sheet rows."""
        i = self.cb_sample.currentIndex()
        from_sheet = 0 <= i < len(self._samples)
        self.ed_abs.setReadOnly(from_sheet)
        self.ed_abs.setStyleSheet("background: #EFEFF2;" if from_sheet else "")
        if from_sheet:
            self.ed_abs.setText(f"{self._samples[i]['mean']:.4f}")
        if not keep_name:
            self.ed_name.setText(self._samples[i]["name"] if from_sheet else self._typed_name)

    def _sample_picked(self, *_):
        self._show_sample()
        self._emit()

    def _emit(self, *_):
        self.read()
        self.changed.emit()

    # ------------------------------------------------------------ reading
    def read(self):
        """Copy the widgets into the setup and return what could not be read."""
        s = self.setup
        if s is None:
            return []
        bad = []
        s.fit_on = self.cb_fit.currentData()
        s.skip_zero = self.ck_zero.isChecked()
        s.already_corrected = self.ck_done.isChecked()
        s.correct_standards = self.ck_std.isChecked()
        s.sample_name = self.ed_name.text().strip() or "Unknown sample"
        i = self.cb_sample.currentIndex()
        if 0 <= i < len(self._samples):          # the exact mean, not the 4 dp shown
            s.sample_abs, s.sample_n = self._samples[i]["mean"], self._samples[i]["n"]
        else:
            s.sample_abs, s.sample_n = _to_float(self.ed_abs.text()), 1
            if s.sample_abs is None and self.ed_abs.text().strip():
                bad.append(f"'{self.ed_abs.text()}' is not a number for the sample absorbance.")
        s.blank_abs = _to_float(self.ed_blank.text())
        if s.blank_abs is None and self.ed_blank.text().strip():
            bad.append(f"'{self.ed_blank.text()}' is not a number, so no blank was subtracted.")
        self.ed_blank.setEnabled(not s.already_corrected)
        self.ck_std.setEnabled(not s.already_corrected and s.blank_abs is not None)
        self.lb_cols.setText(f"X: {s.x_col}\nY: {', '.join(s.y_cols)}")
        return bad

    # ------------------------------------------------------------ showing
    def show_result(self, r: C.Result):
        s, bad = self.setup, self.read()
        if not r.ok:
            self.lb_out.setText("")
            bad.append(r.problem)
        else:
            rows = [("Equation", r.equation), ("R²", r.r2_text.replace("= ", ""))]
            if r.conc is not None:
                blank = (f"{r.blank:.4f}" if r.blank is not None else
                         "already subtracted" if s.already_corrected else "not subtracted")
                rows += [("Raw absorbance", f"{r.raw:.4f}"), ("Blank", blank),
                         ("Corrected", f"{r.corrected:.4f}"),
                         ("Concentration", f"{C.conc_text(r.conc)} {s.unit}")]
                if r.ci:
                    rows.append(("95% CI", f"{C.conc_text(r.ci[0])} to {C.conc_text(r.ci[1])}"))
            self.lb_out.setText("<table cellspacing='3'>" + "".join(
                f"<tr><td style='color:#555'>{k}&nbsp;&nbsp;</td><td><b>"
                f"{v.replace('>', '&gt;')}</b></td></tr>" for k, v in rows) + "</table>")
        notes = bad + list(r.warnings)
        self.lb_warn.setText("\n\n".join(notes))
        self.lb_warn.setVisible(bool(notes))


class CalibrationDialog(QDialog):
    """Which columns are the standards, and what they are called."""

    def __init__(self, columns: list[str], setup: C.Setup | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration curve columns")
        self.setMinimumWidth(440)
        s = setup or C.Setup(analyte="")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.cb_x = QComboBox(); self.cb_x.addItems(columns)
        if s.x_col in columns:
            self.cb_x.setCurrentText(s.x_col)
        form.addRow("Standard concentrations (X)", self.cb_x)
        self.ls_y = QListWidget()
        for c in columns:
            it = QListWidgetItem(c)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c in s.y_cols else Qt.Unchecked)
            self.ls_y.addItem(it)
        self.ls_y.setMaximumHeight(150)
        form.addRow("Absorbance (tick every replicate)", self.ls_y)
        self.ed_analyte = QLineEdit(s.analyte); self.ed_analyte.setPlaceholderText("Gallic acid")
        form.addRow("Standard compound", self.ed_analyte)
        self.ed_unit = QLineEdit(s.unit)
        form.addRow("Concentration unit", self.ed_unit)
        self.ed_wave = QLineEdit(s.wavelength); self.ed_wave.setPlaceholderText("765")
        form.addRow("Wavelength (nm)", self.ed_wave)
        lay.addLayout(form)
        lay.addWidget(_note("Put the unknown on its own row with the concentration left "
                            "empty and it is found automatically, or type its absorbance "
                            "in the panel."))
        lay.addWidget(_buttons(self))

    def apply_to(self, setup: C.Setup | None) -> C.Setup:
        s = setup or C.Setup()
        s.x_col = self.cb_x.currentText()
        s.y_cols = [self.ls_y.item(i).text() for i in range(self.ls_y.count())
                    if self.ls_y.item(i).checkState() == Qt.Checked
                    and self.ls_y.item(i).text() != s.x_col]
        s.analyte = self.ed_analyte.text().strip() or "Standard"
        s.unit = self.ed_unit.text().strip()
        s.wavelength = self.ed_wave.text().strip().lower().removesuffix("nm").strip()
        return s
