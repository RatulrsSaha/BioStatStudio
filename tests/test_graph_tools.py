"""Dragging stars, the dots option, and graphs from tables made in Python."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import QItemSelectionModel as S
from PySide6.QtWidgets import QApplication

from biostat import app as APP
from biostat import significance as SIG
from biostat import templates as TP
from test_regressions_040 import DEMO
from test_significance import marks, page        # noqa: F401  (fixture)
from test_templates import CODE, animals, run

NAMES = [n for n, _ in DEMO]


def click(p, names, clear=True):
    sm = p.table.selectionModel()
    if clear:
        sm.clearSelection(); p._click_order = []
    for n in names:
        c = p._all_names().index(n); p._click_order.append(c)
        sm.select(p.model.index(0, c), S.Select | S.Columns)


def drag(p, artist, dx, dy):
    p.canvas.draw()
    b = artist.get_window_extent(); x, y = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    for name, k, btn in (("button_press_event", 0, 1), ("motion_notify_event", .5, None),
                         ("motion_notify_event", 1, None), ("button_release_event", 1, 1)):
        p.canvas.callbacks.process(name, MouseEvent(name, p.canvas, x + dx * k, y + dy * k, btn))
    p.canvas.draw()


def centre(a):
    b = a.get_window_extent(); return np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2])


def test_titles_are_unique():
    assert len(CODE) == len(TP.TEMPLATES)


def test_one_star_moves_with_the_mouse_and_the_rest_stay(page):
    page.cb_sig.setCurrentText(SIG.MODES[1]); page.canvas.draw()
    before = [centre(t) for t in marks(page)]
    drag(page, marks(page)[2], 20, -15)
    after = [centre(t) for t in marks(page)]
    assert after[2] - before[2] == pytest.approx([20, -15], abs=1.5)
    assert np.allclose(after[0], before[0], atol=1.5)
    page.ed_title.setText("Group means")                       # a redraw keeps the position
    page.canvas.draw()
    assert page.opts.sig_moves and centre(marks(page)[2])[0] == pytest.approx(after[2][0], abs=1.5)
    page.btn_sigreset.click(); page.canvas.draw()
    assert not page.opts.sig_moves


def test_bracket_slides_up_and_down_with_its_star(page):
    page.cb_sig.setCurrentText(SIG.MODES[2]); page.canvas.draw()
    text = marks(page)[0]; key = text._mark[0]
    x0 = centre(text)[0]
    drag(page, text, 40, 12)
    dx, dy = page.opts.sig_moves[key]
    assert dx == 0 and dy > 0 and centre(marks(page)[0])[0] == pytest.approx(x0, abs=1.5)
    line = next(l for l in page.fig.axes[0].lines if getattr(l, "_mark", [0])[0] == key)
    assert line.get_transform() == marks(page)[0].get_transform() or \
        centre(marks(page)[0])[1] > line.get_window_extent().y0


def test_moves_survive_saving_zoom_and_export_but_not_new_groups(page, tmp_path):
    page.cb_sig.setCurrentText(SIG.MODES[1]); drag(page, marks(page)[0], 15, 10)
    w = page.main; w.path = str(tmp_path / "a.biostat"); w.save_project()
    w2 = APP.MainWindow(); w2.open_project(w.path)
    assert {k: tuple(v) for k, v in w2.page.opts.sig_moves.items()} == page.opts.sig_moves
    assert not w2.changed(); w2.deleteLater()
    moves = dict(page.opts.sig_moves)
    page.zoom_right.set_value(150); page.save_figure(str(tmp_path / "a.png"), 100)
    assert page.opts.sig_moves == moves
    click(page, NAMES[:3]); page.make_graph("bar")
    assert not page.opts.sig_moves


@pytest.mark.parametrize("kind", ["bar", "bar_h", "box", "violin", "column_scatter"])
def test_dots_can_be_hidden_and_coloured(page, kind):
    page.make_graph(kind)
    dots = lambda: [c for c in page.fig.axes[0].collections if c.get_gid() == "dots"]
    assert sum(len(c.get_offsets()) for c in dots()) == 20
    page.cb_dots.setCurrentText("Black")
    assert tuple(dots()[0].get_facecolor()[0][:3]) == (0, 0, 0)
    page.ck_points.setChecked(False)
    assert not dots() and not page.cb_dots.isEnabled()


def test_python_table_opens_as_a_sheet_ready_to_graph(page):
    c = page.console
    c.run("res = df.dropna(axis=1, how='all').agg(['mean', 'std', 'count']).T\nk = 3")
    assert list(c.tables()) == ["res"] and "(1)" in c.btn_results.text()
    c._on_table("res", c.tables()["res"])
    keep = c.tables()["res"]; c.run("print(k)")
    assert not c.tables() and c.btn_results.text() == "Results to sheet"      # only the latest run
    c.run("res = res * 1"); assert c.tables()["res"].equals(keep)
    q = page.main.page
    assert q is not page and q._all_names()[:4] == ["group", "mean", "std", "count"]
    q.make_graph("bar")
    ax = q.fig.axes[0]
    want = [x.mean() for _, x in DEMO]
    assert [b.get_height() for b in ax.patches] == pytest.approx(want, rel=1e-4)
    seg = ax.collections[0].get_segments()[1]
    assert seg[1][1] - seg[0][1] == pytest.approx(2 * DEMO[1][1].std(ddof=1), rel=1e-3)
    assert ax.get_ylabel() == "mean" and len(ax.get_xticklabels()) == 4


def test_clicking_a_mean_header_draws_one_bar_per_row(page):
    page.main.page_from_code(pd.DataFrame({"Group": ["a", "b", "c"], "Mean": [1., 2, 3],
                                           "SEM": [.1, .2, .3]}), "T")
    q = page.main.pages()[-1]; q.clear_xy(); q.cb_err.setCurrentText("sem")
    click(q, ["Mean"]); q.make_graph("bar")
    assert [b.get_height() for b in q.fig.axes[0].patches] == [1, 2, 3]
    assert q.opts.error == "from column" and q.opts.error_column == "SEM"


def test_raw_groups_are_still_averaged(page):
    click(page, NAMES[:2]); page.make_graph("bar")
    assert [b.get_height() for b in page.fig.axes[0].patches] == \
        pytest.approx([x.mean() for _, x in DEMO[:2]])


def test_row_names_are_kept_and_row_numbers_are_not(page):
    t = page.main._as_table
    f = pd.DataFrame({"g": ["x", "x", "y"], "v": [1, 2, 3.]})
    assert list(t(f.groupby("g")["v"].agg(["mean", "std"])).columns) == ["g", "mean", "std"]
    assert list(t(f[f.v > 1]).columns) == ["g", "v"]
    assert list(t(np.array([[1, 2], [3, 4]])).columns) == ["0", "1"]


@pytest.mark.parametrize("title", ["Bar graph with dots", "Box plot", "Bar graph with asterisks (each vs control)"])
def test_python_graph_follows_the_clicked_headers(page, title):
    click(page, NAMES)
    run(page, title)
    click(page, [NAMES[0], NAMES[2]]); page.console.run_all()
    ax = page.fig.axes[0]
    assert len(ax.get_xticklabels()) == 2, page.console.out.toPlainText()


def test_missing_seaborn_says_how_to_get_it(page, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "seaborn", None)
    page.console.run("a = 1\nimport seaborn as sns")
    assert "pip install seaborn" in page.console.out.toPlainText()
