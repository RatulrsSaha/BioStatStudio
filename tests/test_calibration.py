"""Calibration curve: arithmetic, warnings, live updates in the real window."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostat import analyses as A
from biostat import calibration as C

X, A1, A2, A3 = ("Catechin (µg/mL)", "Absorbance 540 nm_1", "Absorbance 540 nm_2",
                 "Absorbance 540 nm_3")


def standards():
    """Invented calibration data: three replicates, one cell left empty."""
    rows = [("Blank", "0", "0.302", "0.295", ""),
            ("Std 5", "5", "0.335", "0.328", "0.332"),
            ("Std 10", "10", "0.364", "0.357", "0.361"),
            ("Std 25", "25", "0.455", "0.447", "0.452"),
            ("Std 50", "50", "0.604", "0.596", "0.601"),
            ("Std 100", "100", "0.905", "0.896", "0.902"),
            ("Std 200", "200", "1.508", "1.494", "1.502"),
            ("Sample", "", "0.700", "0.660", "0.730")]
    return pd.DataFrame(rows, columns=["Row", X, A1, A2, A3], dtype=object)


def exact(slope=0.006, intercept=0.300):
    xs = [0, 25, 50, 100, 200]
    return pd.DataFrame({"Conc (µg/mL)": [str(x) for x in xs],
                         "Abs 540 nm": [repr(intercept + slope * x) for x in xs]}, dtype=object)


def test_columns_units_and_wavelength_are_found():
    s = C.guess_setup(standards())
    assert (s.x_col, s.y_cols, s.analyte, s.unit, s.wavelength) == \
        (X, [A1, A2, A3], "Catechin", "µg/mL", "540")
    assert s.x_label == "Catechin concentration (µg/mL)"
    assert s.y_label == "Absorbance at 540 nm"


def test_fit_without_the_zero_standard_matches_scipy():
    f = standards()
    s = C.guess_setup(f); s.skip_zero = True
    r = C.compute(f, s)
    means = f.loc[1:6, [A1, A2, A3]].astype(float).mean(axis=1)
    ref = stats.linregress([5, 10, 25, 50, 100, 200.], means)
    assert r.slope == pytest.approx(ref.slope)
    assert r.intercept == pytest.approx(ref.intercept)
    assert r.r2 == pytest.approx(ref.rvalue ** 2)


def test_worked_example_blank_then_interpolate():
    s = C.guess_setup(exact()); s.sample_abs, s.blank_abs = 0.674, 0.034
    r = C.compute(exact(), s)
    assert r.corrected == pytest.approx(0.640)
    assert r.conc == pytest.approx((0.640 - 0.300) / 0.006)
    assert C.conc_text(r.conc) == "56.67"


def test_full_precision_is_used_not_the_printed_equation():
    s = C.guess_setup(standards()); s.skip_zero = True; s.sample_abs = 0.640
    r = C.compute(standards(), s)
    assert r.conc == pytest.approx((0.640 - r.intercept) / r.slope, rel=1e-12)
    # the stored coefficients keep more digits than the equation shows
    assert r.slope != float(f"{r.slope:.4f}") or r.intercept != float(f"{r.intercept:.4f}")


def test_already_corrected_never_subtracts():
    s = C.guess_setup(standards()); s.sample_abs, s.blank_abs, s.already_corrected = 0.64, 0.3, True
    r = C.compute(standards(), s)
    assert r.blank is None and r.corrected == 0.64


def test_double_correction_is_flagged_and_the_fix_gives_the_right_answer():
    s = C.guess_setup(standards()); s.sample_abs = 0.64
    plain = C.compute(standards(), s).conc
    s.blank_abs = 0.30
    assert any("double correction" in w for w in C.compute(standards(), s).warnings)
    s.correct_standards = True
    r = C.compute(standards(), s)
    assert r.conc == pytest.approx(plain) and not any("double" in w for w in r.warnings)


def test_small_colour_blank_is_not_flagged():
    s = C.guess_setup(standards()); s.sample_abs, s.blank_abs = 0.674, 0.034
    assert not any("double" in w for w in C.compute(standards(), s).warnings)


@pytest.mark.parametrize("reading,word", [(0.1, "negative"), (0.1, "below"), (3.0, "above")])
def test_impossible_readings_warn(reading, word):
    s = C.guess_setup(standards()); s.sample_abs = reading
    r = C.compute(standards(), s)
    assert any(word in w for w in r.warnings)
    assert not r.show_projection


def test_all_readings_fit_matches_scipy_with_a_blank_cell():
    s = C.guess_setup(standards()); s.fit_on = "all"
    r = C.compute(standards(), s)
    f = standards()
    x = [float(f[X].iat[i]) for i in range(7) for v in f.iloc[i, 2:] if v]
    y = [float(v) for row in f.iloc[:7, 2:].values for v in row if v]
    ref = stats.linregress(x, y)
    assert (r.slope, r.intercept, r.n_fit) == (pytest.approx(ref.slope),
                                                pytest.approx(ref.intercept), 20)


def test_too_few_standards_is_a_message_not_a_crash():
    f = standards().iloc[:2]
    assert not C.compute(f, C.guess_setup(f, [X, A1])).ok


def test_methods_sentence_reports_the_blank():
    s = C.guess_setup(standards()); s.sample_abs, s.blank_abs = 0.674, 0.034
    rep = C.report(s, C.compute(standards(), s))
    m = A.methods_sentence(rep.split("\n")[0].lower(), rep, "0.4.0", "1", "1")
    assert "calibration curve" in m and "Blank absorbance was subtracted" in m
    s.already_corrected = True
    rep = C.report(s, C.compute(standards(), s))
    assert "was subtracted" not in A.methods_sentence(rep.split("\n")[0].lower(), rep, "", "", "")


# ------------------------------------------------------------- the window
@pytest.fixture
def win():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from biostat.app import MainWindow
    top = MainWindow(); top.resize(1400, 900)
    w = top.page
    w.model.load_frame(standards()); w.make_graph("calibration")
    yield w
    top.deleteLater()


def texts(w):
    ax = w.fig.axes[0]
    return ax.texts[0].get_text(), [t.get_text() for t in ax.get_legend().get_texts()]


def test_graph_follows_the_sheet_and_undo(win):
    note, legend = texts(win)
    assert legend[0] == "Catechin standards" and "Sample projection" in legend
    win.model.setData(win.model.index(6, 2), "1.9")
    after, legend2 = texts(win)
    r = win._cal[1]
    assert after != note and r.equation in after and f"R² {r.r2_text}" in after
    assert f"Linear regression (R² {r.r2_text})" in legend2 and legend2 != legend
    win.undo()
    assert texts(win)[0] == note


def test_typed_legend_text_survives_while_the_rest_updates(win):
    win._label_edits[0].setText("GA"); win._labels_edited()
    win.model.setData(win.model.index(6, 2), "1.9")
    legend = texts(win)[1]
    assert legend[0] == "GA" and win._cal[1].r2_text in legend[1]


def test_projection_ends_on_the_result(win):
    r = win._cal[1]
    dashed = [l for l in win.fig.axes[0].lines if l.get_linestyle() == "--"]
    assert len(dashed) == 2
    assert dashed[0].get_ydata()[0] == r.corrected and dashed[1].get_xdata()[0] == r.conc


def test_drag_moves_the_equation_and_it_stays_put(win):
    from matplotlib.backend_bases import MouseEvent
    win.canvas.draw()
    b = win.fig.axes[0].texts[0].get_window_extent()
    x, y = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    for name, dx, btn in (("button_press_event", 0, 1), ("motion_notify_event", 60, None),
                          ("button_release_event", 60, 1)):
        win.canvas.callbacks.process(name, MouseEvent(name, win.canvas, x + dx, y, btn))
    pos = win.fig.axes[0].texts[0].get_position()
    assert pos[0] > 0.1
    win.model.setData(win.model.index(6, 2), "1.5")
    assert win.fig.axes[0].texts[0].get_position() == pos


def test_rename_reload_and_other_charts_still_work(win):
    win._rename(2, "Abs A")
    assert win._cal[1].ok and "Abs A" in win.cal_panel.setup.y_cols
    from PySide6.QtCore import QItemSelectionModel as S
    win.table.selectionModel().select(win.model.index(0, 3), S.Select | S.Columns)
    win.make_graph("bar")
    assert win.opts.colors[0] == "#0072B2" and win.cal_panel.isHidden()
    win.model.setData(win.model.index(1, 3), "0.4")          # no calibration left to update
    win.make_graph("calibration")
    assert win._cal[1].ok
    win.new_sheet()
    assert win.opts.kind == "bar" and not win.fig.axes


def test_exports_are_real_files_of_fixed_shape(win, tmp_path):
    from PIL import Image
    win.save_figure(str(tmp_path / "a.png"), 600)
    win.save_figure(str(tmp_path / "a.pdf"), 300)
    im = Image.open(tmp_path / "a.png")
    assert im.width > 3500 and im.width > im.height and round(im.info["dpi"][0]) == 600
    PdfReader = pytest.importorskip("pypdf").PdfReader
    text = PdfReader(tmp_path / "a.pdf").pages[0].extract_text()
    assert f"R² {win._cal[1].r2_text}" in text
