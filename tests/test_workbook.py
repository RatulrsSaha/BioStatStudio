"""Pages, project files, the save question, minimizing and zooming."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6.QtCore import QItemSelectionModel as S
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QCloseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from biostat import app as APP
from test_calibration import standards


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])
    w = APP.MainWindow(); w.resize(1366, 720); w.show()
    w.asked = []
    monkeypatch.setattr(w, "_ask_save", lambda *a: (w.asked.append(a), w.reply)[1])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: w.asked.append(a))
    w.reply = "cancel"
    QApplication.processEvents()
    yield w
    w.hide(); w.deleteLater()


def put(page, r, c, v):
    page.model.setData(page.model.index(r, c), v)


def select(page, cols):
    page._click_order = list(cols)
    sm = page.table.selectionModel(); sm.clearSelection()
    for c in cols:
        sm.select(page.model.index(0, c), S.Select | S.Columns)


def leave(w):
    ev = QCloseEvent(); w.closeEvent(ev)
    return ev.isAccepted()


def test_pages_are_independent(win):
    a = win.page; put(a, 0, 0, "1")
    b = win.add_page(); put(b, 0, 0, "2")
    assert win.page is b and [p.name for p in win.pages()] == ["Page 1", "Page 2"]
    b.undo()
    assert a.model.df.iat[0, 0] == "1" and b.model.df.iat[0, 0] == ""


def test_minimize_page_keeps_data_and_last_one_stays(win):
    a = win.page; put(a, 0, 0, "1")
    win.minimize_page(a)
    assert win._visible() == [a]
    b = win.add_page()
    win.minimize_page(a)
    assert win._hidden() == [a] and win.page is b and not win.btn_hidden.isHidden()
    win._show_page(a)
    assert win.page is a and a.model.df.iat[0, 0] == "1" and win.btn_hidden.isHidden()


def test_closing_a_page_asks_only_when_there_is_work(win):
    win.close_page()
    assert not win.asked and len(win.pages()) == 1       # blank page: replaced silently
    put(win.page, 0, 0, "5")
    assert not win.close_page() and win.asked             # cancel keeps it
    win.reply = "discard"
    assert win.close_page() and win.page.is_blank()
    win.reopen_page()
    assert win.page.model.df.iat[0, 0] == "5" and win.page.changed()


def test_closing_while_the_others_are_minimized(win):
    a = win.page; b = win.add_page()
    win.minimize_page(a); win.close_page(b)
    assert win.pages() == [a] and win._visible() == [a] and win.page is a


@pytest.mark.parametrize("reply,leaves", [("cancel", False), ("discard", True)])
def test_exit_question(win, reply, leaves):
    assert leave(win) and not win.asked
    put(win.page, 0, 0, "5"); win.reply = reply
    assert leave(win) is leaves and len(win.asked) == 1


def test_exit_save_writes_the_file_and_a_cancelled_dialog_stays(win, tmp_path, monkeypatch):
    put(win.page, 0, 0, "5"); win.reply = "save"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    assert not leave(win)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "x"), ""))
    assert leave(win) and (tmp_path / "x.biostat").exists() and not win.changed()


def test_failed_save_does_not_close(win, tmp_path, monkeypatch):
    put(win.page, 0, 0, "5"); win.reply = "save"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a: (str(tmp_path / "no" / "such" / "x.biostat"), ""))
    assert not leave(win) and win.changed()


def test_project_round_trip(win, tmp_path):
    a = win.page
    a.model.load_frame(standards()); a.make_graph("calibration")
    p = a.cal_panel
    p.ck_zero.setChecked(True); p.cb_sample.setCurrentIndex(p.cb_sample.count() - 1)
    p.ed_name.setText("Test sample"); p.ed_abs.setText("0.674"); p.ed_blank.setText("0.034"); p._emit()
    a._label_edits[0].setText("GA"); a._labels_edited()
    b = win.add_page(); b.load_example()
    select(b, [4, 5]); b.make_graph("dose"); b.ed_title.setText("Dose µg")
    b.console.editor.setPlainText("print(1)"); b.zoom_sheet.set_value(130)
    c = win.add_page(); c.load_example(); select(c, [0, 1]); c.make_graph("violin")
    win.minimize_page(c); win._show_page(a)
    conc, before = a._cal[1].conc, [q._key() for q in win.pages()]
    win.path = str(tmp_path / "p.biostat"); assert win.save_project()

    w2 = APP.MainWindow(); assert w2.open_project(win.path)
    assert [q._key() for q in w2.pages()] == before
    assert not w2.changed() and [q.name for q in w2._hidden()] == ["Page 3"]
    a2, b2, c2 = w2.pages()
    assert w2.page is a2 and a2._cal[1].conc == conc
    assert a2.fig.axes[0].get_legend().get_texts()[0].get_text() == "GA"
    assert b2.fig.axes[0].get_title() == "Dose µg" and len(b2.fig.axes[0].lines) >= 1
    assert b2.zoom_sheet.value() == 130 and c2.opts.kind == "violin" and c2.fig.axes
    put(a2, 6, 2, "1.9")
    assert a2._cal[1].conc != conc and w2.changed()
    w2.deleteLater()


def test_renaming_or_removing_a_saved_page_counts_as_a_change(win, tmp_path, monkeypatch):
    win.add_page(); win.path = str(tmp_path / "p.biostat"); win.save_project()
    win.close_page()
    assert win.changed()
    win.save_project()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("TPC", True))
    win.rename_page()
    assert win.page.name == "TPC" and win.changed()


@pytest.mark.parametrize("text", ["{", "{}", '{"format": "biostat-project", "pages": [{"name": "x"}]}'])
def test_damaged_project_leaves_the_open_work_alone(win, tmp_path, text):
    put(win.page, 0, 0, "5"); win.reply = "discard"
    f = tmp_path / "bad.biostat"; f.write_text(text)
    assert not win.open_project(str(f))
    assert len(win.pages()) == 1 and win.page.model.df.iat[0, 0] == "5"


def test_import_opens_every_table_and_never_overwrites(win, tmp_path, monkeypatch):
    put(win.page, 0, 0, "mine")
    f = tmp_path / "t.xlsx"
    with pd.ExcelWriter(f) as x:
        for n in ("TPC", "TFC"):
            pd.DataFrame({n: [1, 2, 3]}).to_excel(x, sheet_name=n, index=False)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: (a[3][0], True))
    win.open_path(str(f))
    assert [p.name for p in win.pages()] == ["Page 1", "TPC", "TFC"]
    assert win.page.name == "TPC" and win.pages()[0].model.df.iat[0, 0] == "mine"
    assert [p.name for p in win.unsaved_pages()] == ["Page 1"]


def test_pane_minimizes_and_comes_back_when_a_result_arrives(win):
    p = win.page; p.load_example()
    p.minimize_right()
    assert p.tabs.isHidden() and p.right.width() < 60 and p.strip.isVisible()
    select(p, [0, 1]); p.make_graph("bar")
    assert p.tabs.isVisible() and p.tabs.currentIndex() == 1
    p.toggle_expand(); assert p.left.isHidden()
    p.minimize_right(); assert p.left.isVisible() and p.tabs.isHidden()
    p.strip.tabBarClicked.emit(2)
    assert p.tabs.isVisible() and p.tabs.currentIndex() == 2


def test_sheet_zoom_scales_and_returns(win):
    p = win.page; p.table.setColumnWidth(1, 200)
    p.zoom_sheet.set_value(150)
    assert p.table.columnWidth(0) == 156 and p.table.columnWidth(1) == 300
    assert p.table.font().pointSize() == 15
    p.zoom_sheet.set_value(100)
    assert p.table.columnWidth(0) == 104 and p.table.columnWidth(1) == 200


def test_figure_zoom_changes_the_screen_not_the_export(win, tmp_path):
    from PIL import Image
    p = win.page; p.load_example(); select(p, [0, 1]); p.make_graph("bar")
    QApplication.processEvents()
    w0 = p.canvas.width(); p.save_figure(str(tmp_path / "a.png"), 300)
    p.zoom_right.set_value(200); QApplication.processEvents()
    assert p.canvas.width() > 1.9 * w0 - 40
    p.zoom_right.set_value(100); QApplication.processEvents()
    assert p.canvas.width() == w0
    p.zoom_right.set_value(200); QApplication.processEvents()
    p.save_figure(str(tmp_path / "b.png"), 300)
    a, b = Image.open(tmp_path / "a.png"), Image.open(tmp_path / "b.png")
    assert abs(a.width - b.width) < 0.04 * a.width


def test_ctrl_wheel_zooms_what_the_mouse_is_over(win):
    p = win.page
    def wheel(w):
        QApplication.sendEvent(w, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120),
                               Qt.NoButton, Qt.ControlModifier, Qt.NoScrollPhase, False))
    wheel(p.table.viewport()); assert p.zoom_sheet.value() == 110 and p.zoom_right.value() == 100
    wheel(p.results.viewport()); assert p.zoom_right.value() == 110


def test_f5_runs_the_visible_page_and_df_is_never_stale(win):
    a = win.page; a.load_example()
    a.console.editor.setPlainText("k = 7\nprint('first', df.iloc[0, 0])")
    b = win.add_page(); b.console.editor.setPlainText("print(list(pages))")
    b._show_tab(2); b.console.editor.setFocus(); QApplication.processEvents()
    QTest.keyClick(b.console.editor, Qt.Key_F5)
    assert "['Page 1', 'Page 2']" in b.console.out.toPlainText()
    assert a.console.out.toPlainText() == ""
    a.console.run_all(); put(a, 0, 0, "99")
    a.console.run("print('second', df.iloc[0, 0], k)")
    assert "second 99.0 7" in a.console.out.toPlainText()


def test_axis_labels_stay_inside_after_a_resize(win):
    p = win.page; p.model.load_frame(standards()); p.make_graph("calibration")
    for size in ((1000, 650), (1366, 720)):
        win.resize(*size); QApplication.processEvents(); p.canvas.draw()
        assert p.fig.axes[0].yaxis.label.get_window_extent().x0 >= 0


@pytest.mark.parametrize("steps", [
    ["drag0", "minimize"], ["minimize", "drag0"], ["drag0", "restore"], ["drag1", "minimize"],
    ["expand", "minimize"], ["expand", "minimize", "drag0"], ["drag0", "expand", "expand"],
    ["minimize", "restore"], ["expand", "expand"], ["drag1", "expand", "expand"]])
def test_the_window_never_ends_up_blank(win, steps):
    """Whatever the user drags or folds, the page keeps something to work in."""
    p = win.page; win.resize(1920, 1008); QApplication.processEvents()
    do = {"drag0": lambda: p.split.setSizes([0, 9000]), "drag1": lambda: p.split.setSizes([9000, 0]),
          "minimize": p.minimize_right, "restore": p.restore_right, "expand": p.toggle_expand}
    for s in steps:
        do[s](); QApplication.processEvents()
    sheet = p.table.isVisible() and p.left.width() > 60
    pane = p.tabs.isVisible() and p.right.width() > 100
    assert sheet or pane
    used = (p.left.width() if p.left.isVisible() else 0) + p.right.width()
    assert used > p.split.width() - 40          # no large blank strip
