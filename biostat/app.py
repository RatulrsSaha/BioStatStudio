"""The main window: a workbook of pages, the menus, and saving.

Everything about a single sheet lives in page.py. This file adds, closes,
minimizes and reorders pages, and writes them all to one .biostat file.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("QtAgg")                      # must come before any canvas import
import pandas as pd

from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QInputDialog, QMainWindow, QMenu, QMessageBox,
    QStackedWidget, QVBoxLayout, QWidget,
)

from . import __version__
from . import analyses as A
from . import figures as F
from .importers import FILE_FILTER, read_any
from .page import APPNAME, Page
from .widgets import PageTabs, tool

PROJECT_FILTER = "BioStat project (*.biostat)"
ALL_PAGES = "All tables (one page each)"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1480, 920)
        self.path = None                # the project file, once there is one
        self._saved_names: list = []    # page names in that file
        self._closed: list = []         # recently closed pages, newest last

        self.stack = QStackedWidget()
        self.page_tabs = PageTabs()
        self.page_tabs.currentChanged.connect(self._page_shown)
        self.page_tabs.close_clicked.connect(self.close_page)
        self.page_tabs.minimize_clicked.connect(self.minimize_page)
        self.page_tabs.tabBarDoubleClicked.connect(self._tab_double_clicked)
        self.page_tabs.customContextMenuRequested.connect(self._tab_menu)

        self.bottom = QHBoxLayout()
        self.bottom.setContentsMargins(4, 0, 4, 2)
        self.bottom.setSpacing(4)
        self.bottom.addWidget(self.page_tabs)
        self.btn_add = tool("+", "Add a page (Ctrl+N)", self.add_page)
        self.btn_add.setStyleSheet("font-size: 16px; font-weight: bold; padding: 1px 8px;")
        self.bottom.addWidget(self.btn_add)
        self.btn_hidden = tool("", "Minimized pages: click to bring one back", self._hidden_menu)
        self.bottom.addWidget(self.btn_hidden)
        self.bottom.addStretch(1)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.stack, 1)
        lay.addLayout(self.bottom)
        self.setCentralWidget(body)
        self._build_menu()
        self.add_page()

    # --------------------------------------------------------------- pages
    @property
    def page(self) -> Page:
        """The page on screen."""
        return self.stack.currentWidget()

    def pages(self) -> list:
        """Every page in tab order, minimized ones included."""
        return self.page_tabs.pages()

    def page_frames(self) -> dict:
        """All sheets as numeric DataFrames, for the Python tab."""
        return {p.name: p.model.numeric_frame() for p in self.pages()}

    def _free_name(self, wanted: str = "", ignore=None) -> str:
        taken = {p.name for p in self.pages() if p is not ignore}
        if wanted and wanted not in taken:
            return wanted
        base, n = (wanted + " ({})", 2) if wanted else ("Page {}", 1)
        while base.format(n) in taken:
            n += 1
        return base.format(n)

    def add_page(self, state: dict | None = None, name: str = "") -> Page:
        """A new page, empty or rebuilt from a saved state. It becomes current."""
        page = Page(self, self._free_name(name or (state or {}).get("name", "")))
        if state:
            page.restore_state({**state, "name": page.name})
        self.stack.addWidget(page)
        self.bottom.addWidget(page.zoom_sheet)
        page.zoom_sheet.hide()
        i = self.page_tabs.add_page(page, page.name)
        self.page_tabs.setCurrentIndex(i)
        self._page_shown(i)
        return page

    def _page_shown(self, i: int):
        page = self.page_tabs.tabData(i) if i >= 0 else None
        if page is None:                        # between removing and adding tabs
            return
        self.stack.setCurrentWidget(page)
        for p in self.pages():
            p.zoom_sheet.setVisible(p is page)
        self._refresh_bar()

    def _refresh_bar(self):
        hidden = self._hidden()
        self.btn_hidden.setVisible(bool(hidden))
        self.btn_hidden.setText(f"Minimized pages ({len(hidden)}) \u25b4")
        title = os.path.basename(self.path) if self.path else "Untitled project"
        self.setWindowTitle(f"{title} - {APPNAME}")

    def _hidden(self) -> list:
        return [p for i, p in enumerate(self.pages()) if not self.page_tabs.isTabVisible(i)]

    def _visible(self) -> list:
        return [p for i, p in enumerate(self.pages()) if self.page_tabs.isTabVisible(i)]

    def _show_page(self, page):
        i = self.page_tabs.index_of(page)
        self.page_tabs.setTabVisible(i, True)
        self.page_tabs.setCurrentIndex(i)
        self._page_shown(i)

    def _step_away_from(self, page):
        """Select a neighbour before `page` disappears from the tabs."""
        others = [p for p in self._visible() if p is not page]
        if others and self.page is page:
            order = self.pages()
            at = order.index(page)
            before = [p for p in others if order.index(p) < at]
            self._show_page(before[-1] if before else others[0])
        return bool(others)

    def minimize_page(self, page=None):
        """Put a page aside. Nothing is lost; it is listed at the bottom."""
        page = page or self.page
        if not self._step_away_from(page):
            self.statusBar().showMessage("This is the only page showing, so it stays. "
                                         "Add another page first.")
            return
        self.page_tabs.setTabVisible(self.page_tabs.index_of(page), False)
        self._refresh_bar()
        self.statusBar().showMessage(f"{page.name} minimized. Its data is kept.")

    def _hidden_menu(self):
        m = QMenu(self)
        for p in self._hidden():
            m.addAction(p.name, lambda p=p: self._show_page(p))
        m.addSeparator()
        m.addAction("Show all", lambda: [self._show_page(p) for p in self._hidden()])
        m.exec(self.btn_hidden.mapToGlobal(self.btn_hidden.rect().topLeft()))

    def close_page(self, page=None) -> bool:
        """Remove a page, offering to save it first if it holds unsaved work."""
        page = page or self.page
        if page.changed():
            answer = self._ask_save(f"Save '{page.name}' before closing it?",
                                    "Save writes this page to its own file.")
            if answer == "cancel" or (answer == "save" and not self.save_page_as(page)):
                return False
        self._remove(page)
        self.statusBar().showMessage(
            f"{page.name} closed. Page > Reopen closed page brings it back.")
        return True

    def _remove(self, page):
        self._closed.append((page.state(), page._baseline))
        del self._closed[:-10]
        self._step_away_from(page)
        if len(self.pages()) == 1:
            self.add_page()                     # a workbook always has a page
        elif not [p for p in self._visible() if p is not page]:
            self._show_page(next(p for p in self.pages() if p is not page))
        self._discard(page)

    def _discard(self, page):
        self.page_tabs.removeTab(self.page_tabs.index_of(page))
        self.stack.removeWidget(page)
        page.zoom_sheet.setParent(None)
        page.setParent(None)
        page.deleteLater()
        self._page_shown(self.page_tabs.currentIndex())

    def reopen_page(self):
        if not self._closed:
            self.statusBar().showMessage("No closed page to bring back")
            return
        state, baseline = self._closed.pop()
        page = self.add_page(state)
        page._baseline = baseline if page.name == state["name"] else ""

    def rename_page(self, page=None):
        page = page or self.page
        name, ok = QInputDialog.getText(self, APPNAME, "Page name:", text=page.name)
        if ok and name.strip():
            page.name = self._free_name(name.strip(), ignore=page)
            page._show_link()
            i = self.page_tabs.index_of(page)
            self.page_tabs.setTabText(i, page.name)
            self.page_tabs.setTabToolTip(
                i, f"{page.name}\nDouble-click to rename, right-click for more")

    def duplicate_page(self, page=None):
        page = page or self.page
        self.add_page(page.state(), f"{page.name} copy")

    def _tab_double_clicked(self, i: int):
        self.rename_page(self.page_tabs.tabData(i)) if i >= 0 else self.add_page()

    def _tab_menu(self, pos):
        page = self.page_tabs.tabData(self.page_tabs.tabAt(pos))
        if page is None:
            return
        m = QMenu(self)
        m.addAction("Rename...", lambda: self.rename_page(page))
        m.addAction("Duplicate", lambda: self.duplicate_page(page))
        m.addAction("Minimize", lambda: self.minimize_page(page))
        m.addAction("Save this page as...", lambda: self.save_page_as(page))
        m.addSeparator()
        m.addAction("Close", lambda: self.close_page(page))
        m.exec(self.page_tabs.mapToGlobal(pos))

    def _next_page(self, step: int):
        shown = self._visible()
        self._show_page(shown[(shown.index(self.page) + step) % len(shown)])

    # -------------------------------------------------- saving and opening
    def _ask_save(self, text: str, detail: str = "") -> str:
        """Save / Don't save / Cancel. Closing the box counts as Cancel."""
        box = QMessageBox(QMessageBox.Question, APPNAME, text, parent=self)
        box.setInformativeText(detail)
        save = box.addButton("Save", QMessageBox.AcceptRole)
        no = box.addButton("Don't save", QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        return {save: "save", no: "discard"}.get(box.clickedButton(), "cancel")

    def unsaved_pages(self) -> list:
        return [p for p in self.pages() if p.changed()]

    def changed(self) -> bool:
        # With a project file, adding, removing or moving a page counts too.
        return bool(self.unsaved_pages()) or (
            self.path is not None and [p.name for p in self.pages()] != self._saved_names)

    def _ok_to_leave(self) -> bool:
        """True once the work is saved or the user chose to drop it."""
        if not self.changed():
            return True
        names = [p.name for p in self.unsaved_pages()]
        more = f" and {len(names) - 6} more" if len(names) > 6 else ""
        detail = "Unsaved: " + ", ".join(names[:6]) + more if names \
            else "Pages were added, removed or moved."
        answer = self._ask_save("Save your work before leaving?", detail)
        return answer == "discard" or (answer == "save" and self.save_project())

    def closeEvent(self, ev):
        ev.accept() if self._ok_to_leave() else ev.ignore()

    def _write(self, path: str, pages: list, active: int = 0) -> bool:
        data = {"format": "biostat-project", "version": 1, "app": __version__,
                "active": active, "pages": []}
        for p in pages:
            st = p.state()
            st["view"]["page_minimized"] = p in self._hidden()
            data["pages"].append(st)
        try:
            # Write beside the old file, then swap, so a crash or a full disk
            # halfway through cannot destroy the previous save.
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            QMessageBox.warning(self, APPNAME, f"Could not save the file, so nothing was "
                                               f"closed.\n\n{exc}")
            return False
        return True

    def _ask_path(self, suggested: str) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "Save", suggested, PROJECT_FILTER)
        if path and not path.lower().endswith(".biostat"):
            path += ".biostat"
        return path

    def save_project(self, ask=False) -> bool:
        path = self.path
        if ask or not path:
            path = self._ask_path(path or "project.biostat")
        if not path or not self._write(path, self.pages(), self.pages().index(self.page)):
            return False
        self.path = path
        self._mark_saved()
        self.statusBar().showMessage(f"Saved {len(self.pages())} page(s) to "
                                     f"{os.path.basename(path)}")
        return True

    def _mark_saved(self):
        for p in self.pages():
            p.mark_saved()
        self._saved_names = [p.name for p in self.pages()]
        self._refresh_bar()

    def save_page_as(self, page=None) -> bool:
        page = page or self.page
        safe = "".join(c if c.isalnum() or c in " -_." else "_" for c in page.name)
        path = self._ask_path(f"{safe}.biostat")
        return bool(path) and self._write(path, [page])

    def open_project(self, path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            states = data["pages"]
            if data.get("format") != "biostat-project" or not states:
                raise ValueError("this is not a BioStat project")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, APPNAME, f"Could not open that project.\n\n{exc}")
            return False
        if not self._ok_to_leave():
            return False
        old, made = self.pages(), []
        try:
            for st in states:
                made.append(self.add_page(st))
        except Exception as exc:                # damaged file: keep what was open
            for p in [p for p in self.pages() if p not in old]:
                self._discard(p)
            QMessageBox.warning(self, APPNAME, f"That project is damaged.\n\n{exc}")
            return False
        for p in old:
            self._discard(p)
        for p, st in zip(made, states):         # names are free again now
            p.name = st["name"]
            self.page_tabs.setTabText(self.page_tabs.index_of(p), p.name)
        self._show_page(made[min(data.get("active", 0), len(made) - 1)])
        for p, st in zip(made, states):
            if st.get("view", {}).get("page_minimized") and p is not self.page:
                self.page_tabs.setTabVisible(self.page_tabs.index_of(p), False)
        self.path = path
        self._mark_saved()
        self.statusBar().showMessage(f"Opened {len(made)} page(s)")
        return True

    def new_project(self):
        if not self._ok_to_leave():
            return
        old = self.pages()
        self.path = None
        self.add_page()
        for p in old:
            self._discard(p)
        self.page.name = "Page 1"
        self.page_tabs.setTabText(0, "Page 1")
        self.page.mark_saved()
        self._refresh_bar()

    def _landing_page(self, name: str) -> Page:
        """Imports never overwrite work: they use an empty page or a new one."""
        if self.page.is_blank() and not self.page.changed():
            page = self.page
            page.name = self._free_name(name, ignore=page)
            self.page_tabs.setTabText(self.page_tabs.index_of(page), page.name)
            page._show_link()
            return page
        return self.add_page(name=name)

    def open_file(self):
        first, others = FILE_FILTER.split(";;", 1)
        filt = ";;".join([first.replace("(", "(*.biostat ", 1), PROJECT_FILTER, others])
        path, _ = QFileDialog.getOpenFileName(self, "Open", "", filt)
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        if path.lower().endswith(".biostat"):
            self.open_project(path)
            return
        try:
            tables = read_any(path)
        except Exception as exc:
            QMessageBox.warning(self, APPNAME, f"Could not read that file.\n\n{exc}")
            return
        if not tables:
            QMessageBox.warning(self, APPNAME, "That file holds no tables.")
            return
        if len(tables) > 1:
            name, ok = QInputDialog.getItem(
                self, APPNAME, "This file holds several tables. Which one?",
                [ALL_PAGES, *tables], 0, False)
            if not ok:
                return
            if name != ALL_PAGES:
                tables = {name: tables[name]}
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            tables = {stem: next(iter(tables.values()))}
        first = None
        for name, frame in tables.items():
            page = self._landing_page(str(name))
            page.load_table(frame, f"Loaded {os.path.basename(path)}  -  "
                                   f"{len(tables)} page(s)")
            page.mark_saved()                   # it is still on disk, unchanged
            first = first or page
        self._show_page(first)

    def import_for_code(self, page):
        """Import from the Python tab: the same script, now on the new data."""
        code = page.console.editor.toPlainText()
        before = [p for p in self.pages()], page.model.df
        self.open_file()
        if self.page is page and page.model.df is before[1]:
            return                                  # cancelled, or nothing read
        if self.page not in before[0] and self.page.console.is_untouched():
            self.page.console.editor.setPlainText(code)
            self.page.mark_saved()
        self.page._show_tab(2)

    @staticmethod
    def _as_table(data) -> pd.DataFrame:
        """Any result a script can hold, as a sheet with plain column names."""
        frame = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
        frame = frame.copy()
        frame.columns = [" ".join(str(p) for p in c if str(p)) if isinstance(c, tuple)
                         else str(c) for c in frame.columns]
        # Row names carry meaning (groups, doses); plain row numbers do not.
        idx = frame.index
        if isinstance(idx, pd.MultiIndex) or idx.name is not None or \
                not pd.api.types.is_numeric_dtype(idx):
            idx.names = [n if n is not None else "group" if k == 0 else f"group {k + 1}"
                         for k, n in enumerate(idx.names)]
            if not set(map(str, idx.names)) & set(frame.columns):
                return frame.reset_index()
        return frame.reset_index(drop=True)

    @staticmethod
    def _tidy(frame: pd.DataFrame) -> pd.DataFrame:
        """Eight significant figures: plenty for a sheet, and readable."""
        for c in frame.columns:
            if pd.api.types.is_float_dtype(frame[c]):
                frame[c] = [f"{v:.8g}" if pd.notna(v) else "" for v in frame[c]]
        return frame

    def page_from_code(self, data, name: str = "From code"):
        """to_sheet(table, "Name") in a script: opens the table as a page."""
        here = self.page
        page = self.add_page(name=str(name))
        page.load_table(self._tidy(self._as_table(data)))
        page.set_up_table()
        self._show_page(here)                       # stay with the script
        self.statusBar().showMessage(f"New page: {page.name}")
        return page

    def open_result(self, name: str, data):
        """'Results to sheet': open the table and go there, ready to graph."""
        page = self.page_from_code(data, name)
        self._show_page(page)
        self.statusBar().showMessage(
            f"'{name}' is now a sheet. Click its headers and use the Graph menu.")

    def load_example(self):
        page = self._landing_page("Example")
        page.load_example()
        page.mark_saved()

    # --------------------------------------------------------------- menus
    def _build_menu(self):
        def act(menu, text, slot, shortcut=None):
            a = QAction(text, self)
            a.triggered.connect(lambda *_: slot())
            if shortcut:
                a.setShortcuts([QKeySequence(k) for k in shortcut.split("|")])
            menu.addAction(a)
            return a

        m = self.menuBar().addMenu("&File")
        act(m, "&New page", self.add_page, "Ctrl+N")
        act(m, "New pro&ject", self.new_project)
        act(m, "&Open project or data file...", self.open_file, "Ctrl+O")
        m.addSeparator()
        act(m, "&Save project", self.save_project, "Ctrl+S")
        act(m, "Save project &as...", lambda: self.save_project(ask=True), "Ctrl+Shift+S")
        act(m, "Save this page's data as &CSV...", lambda: self.page.save_csv())
        act(m, "Save &results as text...", lambda: self.page.save_results())
        m.addSeparator()
        act(m, "Load &example data", self.load_example)
        m.addSeparator()
        act(m, "E&xit", self.close)

        e = self.menuBar().addMenu("&Edit")
        act(e, "&Undo", lambda: self.page.undo(), "Ctrl+Z")
        act(e, "&Redo", lambda: self.page.redo(), "Ctrl+Y")
        e.addSeparator()
        act(e, "&Paste into sheet", lambda: self.page.paste(), "Ctrl+V")
        act(e, "&Copy selected columns", lambda: self.page.copy_cols(), "Ctrl+C")
        e.addSeparator()
        act(e, "&Rename current column...", lambda: self.page.rename_column(
            self.page.table.currentIndex().column()))
        act(e, "Clear &all data", lambda: self.page.new_sheet())

        p = self.menuBar().addMenu("&Page")
        act(p, "&Add page", self.add_page)
        act(p, "&Rename page...", self.rename_page)
        act(p, "&Duplicate page", self.duplicate_page)
        act(p, "&Minimize page", self.minimize_page)
        act(p, "Show a&ll minimized pages",
            lambda: [self._show_page(q) for q in self._hidden()])
        p.addSeparator()
        act(p, "&Next page", lambda: self._next_page(1), "Ctrl+PgDown")
        act(p, "&Previous page", lambda: self._next_page(-1), "Ctrl+PgUp")
        p.addSeparator()
        act(p, "Save this page as...", self.save_page_as)
        act(p, "&Close page", self.close_page, "Ctrl+W")
        act(p, "Re&open closed page", self.reopen_page, "Ctrl+Shift+T")

        v = self.menuBar().addMenu("&View")
        act(v, "Zoom &in", lambda: self.page.zoom_control().step(1), "Ctrl++|Ctrl+=")
        act(v, "Zoom &out", lambda: self.page.zoom_control().step(-1), "Ctrl+-")
        act(v, "&Actual size (100%)",
            lambda: self.page.zoom_control().set_value(100), "Ctrl+0")
        v.addSeparator()
        act(v, "&Minimize or restore results, figure and Python",
            lambda: self.page.toggle_right(), "F6")
        act(v, "&Expand results, figure and Python over the sheet",
            lambda: self.page.toggle_expand(), "F7")

        dm = self.menuBar().addMenu("&Data")
        act(dm, "Use selected column as &X", lambda: self.page.selection_as("X"))
        act(dm, "Use selected column(s) as &Y", lambda: self.page.selection_as("Y"))
        act(dm, "&Clear X and Y", lambda: self.page.clear_xy())
        dm.addSeparator()
        act(dm, "Percent &inhibition...", lambda: self.page.do_inhibition())
        act(dm, "&Average replicates...", lambda: self.page.do_replicates())
        dm.addSeparator()
        act(dm, "Subtract &blank...", lambda: self.page.do_control("blank"))
        act(dm, "&Normalise to control...", lambda: self.page.do_control("control"))
        act(dm, "&Transform...", lambda: self.page.do_transform())

        a = self.menuBar().addMenu("&Analyze")
        act(a, "&Which test should I use?", lambda: self.page.suggest_test())
        a.addSeparator()
        act(a, "&Descriptive statistics", lambda: self.page.run(A.descriptives, -1))
        act(a, "&Normality (Shapiro-Wilk)", lambda: self.page.run(A.normality, -1))
        a.addSeparator()
        act(a, "One-sample t test...", lambda: self.page.one_sample())
        act(a, "Unpaired t test", lambda: self.page.run(lambda g: A.ttest_two(g, False, False), 2))
        act(a, "Unpaired t test (Welch)", lambda: self.page.run(lambda g: A.ttest_two(g, True, False), 2))
        act(a, "Paired t test", lambda: self.page.run(lambda g: A.ttest_two(g, False, True), 2, rows="pair"))
        a.addSeparator()
        act(a, "Mann-Whitney test", lambda: self.page.run(A.mannwhitney, 2))
        act(a, "Wilcoxon signed-rank test", lambda: self.page.run(A.wilcoxon, 2, rows="pair"))
        a.addSeparator()
        act(a, "One-way ANOVA with Tukey", lambda: self.page.run(lambda g: A.anova_one(g, "tukey"), -2))
        act(a, "One-way ANOVA with Dunnett (vs first)", lambda: self.page.run(lambda g: A.anova_one(g, "dunnett"), -2))
        act(a, "Welch ANOVA with Games-Howell", lambda: self.page.run(A.welch_anova, -2))
        act(a, "Kruskal-Wallis with Dunn", lambda: self.page.run(A.kruskal, -2))
        act(a, "Two-way ANOVA...", lambda: self.page.two_way())
        a.addSeparator()
        act(a, "Correlation (Pearson)", lambda: self.page.run_xy(lambda g: A.correlation(g, False), stack=False))
        act(a, "Correlation (Spearman)", lambda: self.page.run_xy(lambda g: A.correlation(g, True), stack=False))
        act(a, "Linear regression", lambda: self.page.run_xy(A.regression))
        a.addSeparator()
        act(a, "Dose-response / IC50", lambda: self.page.dose(False))
        act(a, "Dose-response / IC50 (X is already log)", lambda: self.page.dose(True))
        act(a, "qPCR relative expression", lambda: self.page.run(A.qpcr, 4))
        a.addSeparator()
        act(a, "Standard curve: interpolate unknowns...", lambda: self.page.do_standard_curve())
        act(a, "Calibration curve with blank correction",
            lambda: self.page.make_graph("calibration"))
        act(a, "Percent inhibition...", lambda: self.page.do_inhibition())
        act(a, "IC50 from linear regression", lambda: self.page.do_ic50_linear(False))
        act(a, "IC50 from linear regression (X is already log)",
            lambda: self.page.do_ic50_linear(True))

        g = self.menuBar().addMenu("&Graph")
        for key, label in F.CHART_TYPES:
            act(g, label, (lambda k: lambda: self.page.make_graph(k))(key))

        h = self.menuBar().addMenu("&Help")
        act(h, "&How to use this", lambda: self.page.show_help())


def light_palette() -> "QPalette":
    """Force a white interface.

    Qt follows the Windows dark theme by default, which makes a data sheet and
    a white figure sit badly together, so the app keeps its own light palette.
    """
    from PySide6.QtGui import QPalette
    p = QPalette()
    white, near_white = QColor("#FFFFFF"), QColor("#F4F4F6")
    text, grey = QColor("#1A1A1C"), QColor("#9A9AA0")
    p.setColor(QPalette.Window, near_white)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, white)
    p.setColor(QPalette.AlternateBase, QColor("#FAFAFC"))
    p.setColor(QPalette.ToolTipBase, white)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, near_white)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.BrightText, QColor("#C62828"))
    p.setColor(QPalette.Highlight, QColor("#3B82C4"))
    p.setColor(QPalette.HighlightedText, white)
    p.setColor(QPalette.PlaceholderText, grey)
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, grey)
    return p


def main():
    from PySide6.QtWidgets import QApplication
    import sys
    app = QApplication(sys.argv)
    app.setApplicationName(APPNAME)
    app.setStyle("Fusion")
    app.setPalette(light_palette())
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
