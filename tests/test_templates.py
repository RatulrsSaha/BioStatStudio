"""Every template runs unedited, and agrees with the app's own menus."""
import json
import os
import re
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QItemSelectionModel as S
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from biostat import analyses as A
from biostat import app as APP
from biostat import templates as TP
from scipy import stats

from test_calibration import A1, A2, A3, X, standards
from test_regressions_040 import DEMO
from test_xy_inhibition import CONC, CONTROL, PERCENT, YS, dpph

CODE = {title: code for _, title, code in TP.TEMPLATES}
animals = lambda: pd.DataFrame({"Row": [f"Animal {i}" for i in range(1, 6)],
                                **{n: [f"{v:g}" for v in x] for n, x in DEMO}}, dtype=object)


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])
    w = APP.MainWindow(); w.resize(1366, 720); w.show()
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    yield w
    w.hide(); w.deleteLater()


def run(page, title, frame=None):
    if frame is not None:
        page.load_table(frame)
    page.console.use_template(CODE[title]); page.console.out.clear(); page.console.run_all()
    out = page.console.out.toPlainText()
    assert page.console.status.text() == "ok", f"{title}\n{out}"
    return out


def number(out, pattern):
    return float(re.search(pattern + r"\s*(-?[\d.]+(?:e[-+]?\d+)?)", out)[1])


@pytest.mark.parametrize("title", CODE)
@pytest.mark.parametrize("sheet", ["standards", "animals", "dpph"])
def test_every_template_runs_as_inserted(win, title, sheet, monkeypatch, tmp_path):
    page = win.page
    page.load_table({"standards": standards, "animals": animals, "dpph": dpph}[sheet]())
    import plotly.graph_objects as go
    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    code = CODE[title]
    f = tmp_path / "f.xlsx"; standards().to_excel(f, index=False)
    code = re.sub(r'r"C:\\Users\\Public\\[^"]*"', lambda m: f"r{str(f)!r}", code)
    page.console.use_template(code)
    assert "<<" not in page.console.editor.toPlainText()
    page.console.run_all()
    if "qPCR" in title:                     # needs four columns; these sheets may not have them
        assert "columns are" in page.console.out.toPlainText() or sheet == "animals"
        return
    assert page.console.status.text() == "ok", page.console.out.toPlainText()


def test_group_tests_match_the_menus(win):
    p = win.page
    import pingouin as pg
    out = run(p, "Welch ANOVA with Games-Howell (unequal spread)", animals())
    f = pg.welch_anova(data=A._long(DEMO), dv="value", between="group").iloc[0]["F"]
    assert f"{f:.4f}" in out or f"{f:.4f}".rstrip("0").rstrip(".") in out
    f = number(run(p, "One-way ANOVA with Tukey (all pairs)"), r"F\(3, 16\) =")
    assert f"= {f:.4f}" in A.anova_one(DEMO, "tukey")
    h = number(run(p, "Kruskal-Wallis with Dunn (not normal)"), "H =")
    assert f"H = {h:.4f}" in A.kruskal(DEMO)
    u = number(run(p, "Mann-Whitney test"), "U =")
    assert f"{u:.1f}" in A.mannwhitney(DEMO[:2])
    out = run(p, "Unpaired t test (Welch and Student)")
    assert f"{number(out, 'Welch   t ='):.4f}" in A.ttest_two(DEMO[:2], True, False)
    assert f"{number(out, 'Student t ='):.4f}" in A.ttest_two(DEMO[:2], False, False)
    assert f"{number(run(p, 'Paired t test'), 't ='):.4f}" in A.ttest_two(DEMO[:2], False, True)


def test_calibration_template_matches_the_calibration_graph(win):
    out = run(win.page, "TPC, TFC or TTC from a calibration curve", standards())
    win.page.make_graph("calibration")
    assert number(out, "equivalent") == pytest.approx(win.page._cal[1].conc, abs=0.005)
    f = standards()
    nums = f[[A1, A2, A3]].apply(pd.to_numeric, errors="coerce")
    is_std = f[X] != ""
    ref = stats.linregress(f.loc[is_std, X].astype(float), nums[is_std].mean(axis=1))
    content = (nums[~is_std].iloc[0].dropna() - ref.intercept) / ref.slope
    assert f"{content.mean():.2f} +/- {content.std():.2f} mg/g" in out
    assert "Sample" in out


def test_mg_per_ml_standards_are_converted(win):
    f = standards().rename(columns={X: "Quercetin (mg/mL)"})
    assert "to_ug       = 1000 " in TP.fill(CODE["TPC, TFC or TTC from a calibration curve"],
                                            TP.context(f))


def test_inhibition_then_ic50_in_code(win):
    p = win.page; p.load_table(dpph())
    p.console.use_template(CODE["Percent inhibition from raw absorbance (DPPH)"])
    code = p.console.editor.toPlainText().replace("control = 1.0", f"control = {CONTROL}")
    code = code.replace("# for name", "for name").replace("#     add_column", "    add_column")
    p.console.run(code)
    assert str(PERCENT[0][0]) in p.console.out.toPlainText()
    assert "Absorbance 517 nm_1 % inhibition" in p._all_names()
    out = run(p, "IC50 from a straight line on log concentration")
    ref = stats.linregress(np.log10(np.tile(CONC, 3)), np.ravel(PERCENT))
    want = 10 ** ((50 - ref.intercept) / ref.slope)
    assert number(out, "IC50 =") == pytest.approx(want, rel=1e-3) and "WARNING" not in out
    x = np.tile(np.array(CONC, float), 3)
    _, fit = A.fit_ic50([("c", x), ("y", np.ravel(PERCENT))], False)
    out = run(p, "IC50 from an S-shaped curve (4PL)")
    assert number(out, "IC50 =") == pytest.approx(10 ** fit["popt"][2], rel=2e-3)


def test_qpcr_and_two_way_match(win):
    ct = {"Ct target treated": [22.1, 22.3, 22.0], "Ct ref treated": [18.0, 18.1, 17.9],
          "Ct target control": [24.0, 24.2, 24.1], "Ct ref control": [18.1, 18.0, 18.2]}
    out = run(win.page, "qPCR fold change (2^-ddCt)", pd.DataFrame(ct).astype(str))
    want = A.qpcr([(k, np.array(v)) for k, v in ct.items()])
    assert f"{number(out, 'Fold change ='):.4f}" in want
    two = pd.DataFrame({"D": [1, 2, 3, 6, 7, 9], "E": [2, 4, 3, 9, 8, 12]}).astype(str)
    out = run(win.page, "Two-way ANOVA", two)
    want = A.anova_two([(c, two[c].astype(float).to_numpy()) for c in two], 2)
    f = re.search(r"A \* B.*", out)[0].split()
    assert any(f"{float(v):.3f}" in want for v in f[6:8])


def test_selected_headers_and_the_y_box_choose_the_columns(win):
    p = win.page; p.load_table(animals())
    p._click_order = [3, 1]; sm = p.table.selectionModel()
    for c in (3, 1):
        sm.select(p.model.index(0, c), S.Select | S.Columns)
    ctx = p._code_context()
    assert (ctx["A"], ctx["B"]) == (DEMO[2][0], DEMO[0][0])


def test_script_figure_is_kept_and_can_be_exported(win, tmp_path, monkeypatch):
    p = win.page; p.load_table(standards()); p.make_graph("calibration")
    run(p, "Box plot")
    assert p.tabs.currentIndex() == 1 and p.cal_panel.isHidden()
    win.resize(1200, 700); QApplication.processEvents()
    assert p.fig.axes[0].get_ylabel() == "Value"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.png"), ""))
    p.export(100)
    assert (tmp_path / "a.png").stat().st_size > 1000


def test_own_code_is_never_lost(win, monkeypatch):
    c = win.page.console
    c.editor.setPlainText("mine = 1")
    monkeypatch.setattr(c, "_ask_where", lambda: "cancel"); c.use_template(CODE["Box plot"])
    assert c.editor.toPlainText() == "mine = 1"
    monkeypatch.setattr(c, "_ask_where", lambda: "add"); c.use_template(CODE["Box plot"])
    assert c.editor.toPlainText().startswith("mine = 1") and "BOX PLOT" in c.editor.toPlainText()
    monkeypatch.setattr(c, "_ask_where", lambda: "replace"); c.use_template(CODE["Paired t test"])
    c.editor.undo()
    assert "mine = 1" in c.editor.toPlainText()


@pytest.mark.parametrize("kind", ["xlsx", "csv", "json"])
def test_import_from_the_python_tab_feeds_the_same_script(win, tmp_path, monkeypatch, kind):
    f = tmp_path / f"d.{kind}"
    data = pd.DataFrame({"Control": [1.5, 2.5, 3.5], "Treated": [4, 5, 9]})
    {"xlsx": lambda: data.to_excel(f, index=False), "csv": lambda: data.to_csv(f, index=False),
     "json": lambda: f.write_text(json.dumps(data.to_dict("records")))}[kind]()
    p = win.page; p.load_table(animals())
    p.console.editor.setPlainText("print('mean', df.iloc[:, 0].mean())"); p._show_tab(2)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f), ""))
    win.import_for_code(p)
    new = win.page
    assert new is not p and new.tabs.currentIndex() == 2 and "3 rows" in new.console.linked.text()
    new.console.run_all()
    assert "mean 2.5" in new.console.out.toPlainText()


def test_results_go_back_to_the_sheet(win):
    p = win.page; p.load_table(animals())
    run(p, "Put a results table on a new page")
    assert win.page is p and [q.name for q in win.pages()] == ["Page 1", "Summary"]
    assert "std" in win.pages()[1]._all_names()
    p.console.run("add_column('double', df.iloc[:, 1] * 2)")
    assert p.model.df["double"].iat[0] == f"{DEMO[0][1][0] * 2:g}"
    p.undo(); assert "double" not in p._all_names()


def test_exit_and_a_wrong_column_name_do_no_harm(win):
    c = win.page.console; win.page.load_table(animals())
    c.run("exit()")
    assert c.status.text() == "error" and win.isVisible()
    c.run("df['Contrl']")
    c.run("x = 1\ny = (2")
    assert "line 2:  y = (2" in c.out.toPlainText()
    c.run("a = 1\nimport no_such_lib")
    assert "pip install no_such_lib" in c.out.toPlainText()
    assert "columns are" in c.out.toPlainText() and "Traceback" not in c.out.toPlainText()
    assert DEMO[0][0] in c.out.toPlainText()


def test_long_names_fit_under_a_script_graph(win):
    p = win.page
    run(p, "Bar graph with error bars and points", animals()); QApplication.processEvents()
    p.canvas.draw()
    assert all(t.get_window_extent().y0 >= -1 for t in p.fig.axes[0].get_xticklabels())
