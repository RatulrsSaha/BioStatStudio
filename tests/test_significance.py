"""Asterisks must agree with the post-hoc tables of the Analyze menu."""
import os
import re
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QItemSelectionModel as S
from PySide6.QtWidgets import QApplication

from biostat import analyses as A
from biostat import app as APP
from biostat import significance as SIG
from test_regressions_040 import DEMO
from test_templates import animals

EQ, UN, RK = SIG.KINDS
CTRL, ALL = SIG.MODES[1:]


@pytest.mark.parametrize("mode,data,table", [
    (CTRL, EQ, lambda: A.anova_one(DEMO, "dunnett")), (ALL, EQ, lambda: A.anova_one(DEMO, "tukey")),
    (ALL, UN, lambda: A.welch_anova(DEMO)), (ALL, RK, lambda: A.kruskal(DEMO))])
def test_same_p_values_and_stars_as_the_menu(mode, data, table):
    text = table()
    names = [n for n, _ in DEMO]
    pairs, _ = SIG.compare(DEMO, mode, data)
    assert len(pairs) == (3 if mode == CTRL else 6)
    for i, j, p in pairs:
        line = next(l for l in text.splitlines()
                    if f"{names[i]} vs {names[j]}" in l or f"{names[j]} vs {names[i]}" in l)
        assert line.rstrip().endswith(f"{A.fmt_p(p)}{A.stars(p)}"), line


def test_two_groups_use_a_two_group_test():
    two = DEMO[:2]
    for data, name, table in ((EQ, "unpaired", A.ttest_two(two, False, False)),
                              (UN, "Welch", A.ttest_two(two, True, False)),
                              (RK, "Mann", A.mannwhitney(two))):
        [(i, j, p)], test = SIG.compare(two, CTRL, data)
        assert name in test and A.fmt_p(p) in table


def test_unequal_spread_is_pointed_out():
    wild = [("a", np.array([1, 1.1, .9, 1, 1.05])), ("b", np.array([1, 9, 20, 3, 14.]))]
    assert "unequal" in SIG.advice(wild, EQ) and SIG.advice(wild, UN) == ""


@pytest.fixture
def page():
    QApplication.instance() or QApplication([])
    w = APP.MainWindow(); w.resize(1366, 720); w.show()
    p = w.page; p.load_table(animals()); p._click_order = [1, 2, 3, 4]
    for c in (1, 2, 3, 4):
        p.table.selectionModel().select(p.model.index(0, c), S.Select | S.Columns)
    p.make_graph("bar")
    yield p
    w.hide(); w.deleteLater()


def marks(p):
    return [t for t in p.fig.axes[0].texts if t.get_gid() == "sig"]


def test_nothing_until_asked_then_stars_over_the_right_bars(page):
    assert not marks(page)
    page.cb_sig.setCurrentText(CTRL)
    want = {j: A.stars(p).strip() for _, j, p in SIG.compare(DEMO, CTRL, EQ)[0] if p < .05}
    assert {round(t.get_position()[0]): t.get_text() for t in marks(page)} == want
    assert "Dunnett" in page.lb_sig.text() and "Dunnett" in page.fig._supxlabel.get_text()
    page.cb_sigctrl.setCurrentIndex(3)
    assert 0 in {round(t.get_position()[0]) for t in marks(page)}
    page.cb_sig.setCurrentText("None")
    assert not marks(page) and page.fig._supxlabel is None


@pytest.mark.parametrize("kind", SIG.GRAPHS)
def test_marks_clear_the_data_and_each_other(page, kind):
    page.make_graph(kind)
    page.ck_signs.setChecked(True); page.cb_sig.setCurrentText(ALL)
    page.canvas.draw()
    ms = marks(page); assert len(ms) == 6
    boxes = [t.get_window_extent() for t in ms]
    ax = page.fig.axes[0]
    assert all(b.y1 <= ax.get_window_extent().y1 + 1 for b in boxes)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert not (a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 4 and b.y0 < a.y1 - 4)
    top = ax.transData.transform((0, max(x.max() for _, x in DEMO)))[1]
    assert min(b.y0 for b in boxes) > ax.transData.transform((0, 11))[1]
    assert max(b.y1 for b in boxes) > top


def test_p_values_ns_and_kinds_without_marks(page):
    page.cb_sig.setCurrentText(CTRL); page.cb_sigtext.setCurrentText("P values")
    assert all(re.match(r"P [=<] 0\.\d+", t.get_text()) for t in marks(page))
    page.make_graph("bar_h")
    assert not marks(page) and not page.cb_sig.isEnabled()


def test_saved_with_the_project(page, tmp_path):
    page.cb_sig.setCurrentText(CTRL); page.cb_sigctrl.setCurrentIndex(1)
    page.cb_sigdata.setCurrentText(UN)
    w = page.main; w.path = str(tmp_path / "a.biostat"); w.save_project()
    w2 = APP.MainWindow(); w2.open_project(w.path); q = w2.page
    assert (q.cb_sig.currentText(), q.cb_sigctrl.currentIndex(), q.cb_sigdata.currentText()) \
        == (CTRL, 1, UN) and not w2.changed()
    assert [t.get_text() for t in marks(q)] == [t.get_text() for t in marks(page)]
    w2.deleteLater()


@pytest.mark.parametrize("style", ["BioStat", "Prism classic"])
@pytest.mark.parametrize("width", [1100, 1366, 1900])
def test_group_names_never_touch(page, style, width):
    page.cb_style.setCurrentText(style); page.main.resize(width, 720)
    QApplication.processEvents(); page.canvas.draw()
    names = page.fig.axes[0].get_xticklabels()
    if names[0].get_rotation():             # slanted: boxes overlap although the words do not
        assert width < 1900
        return
    b = [t.get_window_extent() for t in names]
    assert all(x.x1 <= y.x0 + 1 for x, y in zip(b, b[1:]))
