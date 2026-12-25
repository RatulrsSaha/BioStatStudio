"""X and Y columns, and percent inhibition, on the real DPPH readings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QItemSelectionModel as S
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from scipy import stats

from biostat import app as APP
from biostat import dialogs as D
from biostat import figures as F
from biostat import transforms as T

# Invented readings against a control of exactly 1.000, so the percentages
# below are what the formula must return.
CONC = [1000, 500, 250, 125, 62.5, 31.25, 15.63, 7.81]
CONTROL = 1.0
RAW = [[.220, .320, .440, .560, .670, .760, .830, .880],
       [.240, .300, .460, .540, .690, .740, .850, .860],
       [.200, .340, .420, .580, .650, .780, .810, .900]]
PERCENT = [[78., 68., 56., 44., 33., 24., 17., 12.],
           [76., 70., 54., 46., 31., 26., 15., 14.],
           [80., 66., 58., 42., 35., 22., 19., 10.]]
YS = [f"Absorbance 517 nm_{i}" for i in (1, 2, 3)]


def dpph(control_row=False):
    d = {"Row": [f"{c} ug/ml" for c in CONC], "Conc (ug/ml)": [str(c) for c in CONC]}
    d.update({n: [str(v) for v in r] for n, r in zip(YS, RAW)})
    f = pd.DataFrame(d, dtype=object)
    if control_row:
        f.loc[len(f)] = ["Control", "", "1.000", "1.000", "1.000"]
    return f


@pytest.fixture
def page(monkeypatch):
    QApplication.instance() or QApplication([])
    w = APP.MainWindow(); w.resize(1366, 720); w.show()
    w.page.model.load_frame(dpph())
    w.boxes = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: w.boxes.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a: (w.boxes.append(a[2]), QMessageBox.No)[1])
    yield w.page
    w.hide(); w.deleteLater()


def inhibition(page, monkeypatch, control="1.0", **ticks):
    def run(dlg):
        if control is not None:
            dlg.r_val.setChecked(True); dlg.ed_val.setText(control)
        for k, v in ticks.items():
            getattr(dlg, k).setChecked(v)
        return True
    monkeypatch.setattr(D.InhibitionDialog, "exec", run)
    page.do_inhibition()


# ------------------------------------------------------------- arithmetic
def test_matches_the_percent_inhibition_formula():
    out = T.percent_inhibition(dpph(), YS, CONTROL, mean_sd=True)
    for name, want in zip(YS, PERCENT):
        assert out[f"{name} % inhibition"] == pytest.approx(want, abs=0.01)
    assert out["Mean % inhibition"] == pytest.approx(np.mean(PERCENT, 0), abs=0.01)
    assert out["SD of % inhibition"] == pytest.approx(np.std(PERCENT, 0, ddof=1), abs=0.01)


def test_blank_comes_off_both_and_own_controls_are_used():
    f = pd.DataFrame({"a": ["0.5", "1.0"], "b": ["0.5", "2.0"]}, dtype=object)
    out = T.percent_inhibition(f, ["a", "b"], {"a": 1.0, "b": 2.0}, blank=0.1, control_row=1)
    assert out["a % inhibition"][0] == pytest.approx((0.9 - 0.4) / 0.9 * 100)
    assert out["b % inhibition"][0] == pytest.approx((1.9 - 0.4) / 1.9 * 100)
    assert np.isnan(out["a % inhibition"][1])
    with pytest.raises(ValueError):
        T.percent_inhibition(f, ["a"], 0.1, blank=0.1)


def test_control_row_is_found_by_name():
    QApplication.instance() or QApplication([])
    dlg = D.InhibitionDialog(dpph(True), ["Conc (ug/ml)", *YS], YS)
    assert dlg.r_row.isChecked() and dlg.cb_row.currentText() == "Row 9: Control"
    out, said = dlg.compute()
    assert out[f"{YS[0]} % inhibition"][0] == pytest.approx(PERCENT[0][0], abs=0.01)
    assert np.isnan(out[f"{YS[0]} % inhibition"][8])
    dlg.r_val.setChecked(True)
    assert not dlg.buttons.button(D.QDialogButtonBox.Ok).isEnabled()    # nothing typed


# ----------------------------------------------------------------- window
def test_inhibition_then_graph_then_ic50(page, monkeypatch):
    inhibition(page, monkeypatch)
    assert page.x_col == "Conc (ug/ml)" and len(page.y_cols) == 3
    assert f"control   {CONTROL:g}" in page.results.toPlainText()
    page.do_ic50_linear(False)
    out = page.results.toPlainText()
    r = stats.linregress(np.tile(np.log10(CONC), 3), np.ravel(PERCENT))
    ic50 = float(next(l for l in out.splitlines() if l.startswith("  IC50")).split()[1])
    assert ic50 == pytest.approx(10 ** ((50 - r.intercept) / r.slope), rel=2e-3)
    assert "24 points used" in out and not page.main.boxes
    page.make_graph("xy")
    ax = page.fig.axes[0]
    assert ax.get_xlabel() == "log10 Conc (ug/ml)" and ax.get_ylabel() == "% Inhibition"
    # the legend carries the same line scipy fits to the stacked replicates
    x, y = np.tile(np.log10(CONC), 3), np.ravel(PERCENT)
    assert page._series_names[1] == F.line_label(x, y)
    line = ax.lines[-1] if len(ax.lines) == 1 else max(ax.lines, key=lambda l: len(l.get_xdata()))
    assert np.ptp(line.get_ydata()) / np.ptp(line.get_xdata()) == \
        pytest.approx(stats.linregress(x, y).slope, rel=1e-6)
    page.ck_logx.click()
    assert page.fig.axes[0].get_xlabel() == "Conc (ug/ml)"
    page.undo()
    assert not page.y_cols and page._all_names() == list(dpph().columns)


def test_raw_absorbance_is_caught_before_an_ic50(page):
    page.set_xy(x="Conc (ug/ml)", y=YS)
    page.do_ic50_linear(False)
    assert "raw absorbance" in page.main.boxes[0]


def test_a_column_is_never_both_and_roles_follow_renames(page):
    page.set_xy(x="Conc (ug/ml)", y=YS)
    page.set_xy(x=YS[0])
    assert page.y_cols == YS[1:]
    page.set_xy(y=YS)
    assert page.x_col == "" and page.y_cols == YS
    page.set_xy(x="Conc (ug/ml)"); page._rename(1, "Dose")
    assert page.x_col == "Dose"
    assert page.model.headerData(1, Qt.Horizontal) == "X:  Dose" and page.model.name(1) == "Dose"
    page._edit(page.model.delete_column, 2)
    assert page.y_cols == YS[1:] and page.btn_y.text() == "2 columns"


def test_replicates_are_pooled_and_separate_columns_are_not(page):
    from biostat import analyses as A
    page.set_xy(x="Conc (ug/ml)", y=YS)
    page.run_xy(A.regression)
    r = stats.linregress(np.tile(CONC, 3), np.ravel(RAW))
    assert f"{r.slope:.6g}" in page.results.toPlainText()
    assert "n = 24" in page.results.toPlainText()
    page.set_xy(mode="separate"); page.run_xy(A.regression)
    assert page.results.toPlainText().count("LINEAR REGRESSION") == 3
    page.make_graph("xy")
    assert len(page.fig.axes[0].collections) == 6 and len(page.fig.axes[0].lines) == 3


def test_line_uses_real_x_and_bars_use_its_labels(page):
    page.set_xy(x="Conc (ug/ml)", y=YS)
    page.make_graph("line")
    assert list(page.fig.axes[0].lines[0].get_xdata()) == sorted(CONC)
    page.make_graph("bar_grouped")
    ax = page.fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "7.81"
    assert ax.patches[0].get_height() == pytest.approx(np.mean([r[-1] for r in RAW]))
    page.set_xy(x="Row"); page.make_graph("bar_grouped")
    assert page.fig.axes[0].get_xticklabels()[0].get_text() == "1000 ug/ml"


def test_without_xy_the_selection_still_works(page):
    sm = page.table.selectionModel(); page._click_order = [1, 2]
    for c in (1, 2):
        sm.select(page.model.index(0, c), S.Select | S.Columns)
    page.make_graph("xy")
    r = stats.linregress(CONC, RAW[0])
    line = page.fig.axes[0].lines[0]
    assert (line.get_ydata()[-1] - line.get_ydata()[0]) / (max(CONC) - min(CONC)) == \
        pytest.approx(r.slope)


def test_xy_survives_a_project_save(page, tmp_path):
    page.set_xy(x="Conc (ug/ml)", y=YS, mode="replicates"); page.make_graph("line")
    win = page.main; win.path = str(tmp_path / "a.biostat"); win.save_project()
    w2 = APP.MainWindow(); w2.open_project(win.path)
    assert w2.page.x_col == page.x_col and w2.page.y_cols == YS and not w2.changed()
    assert w2.page._xy == page._xy and w2.page.fig.axes[0].containers
    w2.deleteLater()


def test_project_saved_by_050_still_opens(page, tmp_path):
    st = page.state()
    for k in ("x_col", "y_cols", "y_mode"):
        del st[k]
    del st["figure"]["xy"]
    assert page.main.add_page(st).y_cols == []
