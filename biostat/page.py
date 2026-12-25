"""One page of the workbook: a sheet on the left; results, figure and code on the right.

A page owns everything it shows, so pages never share data by accident. The
window in app.py only decides which page is visible and saves them.
"""
from __future__ import annotations

import io
import json
import os
import re
from dataclasses import asdict, fields

import matplotlib
matplotlib.use("QtAgg")                      # must come before the canvas import
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
    QMenu, QScrollArea, QSpinBox, QSplitter, QTabBar, QTableView,
    QTabWidget, QToolButton,
    QToolBar, QVBoxLayout, QWidget,
)

from . import analyses as A
from . import calibration as C
from . import figures as F
from . import significance as SIG
from . import templates as TP
from . import transforms as T
from .adviser import advise
from .calpanel import CalibrationDialog, CalibrationPanel
from .codepane import CodePane
from . import dialogs as D
from .datamodel import SheetModel
from .importers import read_any
from .widgets import FigureArea, ZoomControl, tool

APPNAME = "BioStat Studio"


class ColorButton(QPushButton):
    """A button that shows a colour and opens the colour picker when clicked."""

    def __init__(self, color: str, on_change, parent=None):
        super().__init__(parent)
        self._color = color
        self._on_change = on_change
        self.setFixedSize(34, 22)
        self._paint()
        self.clicked.connect(self._pick)

    def _paint(self):
        self.setStyleSheet(
            f"background-color: {self._color}; border: 1px solid #888; border-radius: 3px;")
        self.setToolTip(self._color)

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._color), self, "Series colour")
        if c.isValid():
            self._color = c.name()
            self._paint()
            self._on_change()

    def color(self) -> str:
        return self._color


class Page(QWidget):
    def __init__(self, window, name: str = "Page 1"):
        super().__init__()
        self.main = window
        self.name = name
        self._right_zoom = {"results": 100, "figure": 100, "python": 100}
        self._active_pane = "sheet"     # which side Ctrl+plus zooms
        self._baseline = ""             # what the page looked like when last saved

        self.model = SheetModel()
        self.opts = F.FigureOptions()
        self.last_fit = None            # kept so the dose-response graph matches the fit
        self._click_order: list[int] = []
        self._undo: list = []          # DataFrame snapshots, newest last
        self._redo: list = []
        self._auto_labels = True       # until the user types a label of their own
        self._color_buttons: list[ColorButton] = []
        self._label_edits: list[QLineEdit] = []
        self.x_col = ""                # the X column, by name
        self.y_cols: list = []         # the Y columns, in order
        self.y_mode = "replicates"     # or "separate": one line per column
        self._logx_choice = None       # None until the user ticks or unticks log X
        self._xy = None                # how the graph on screen uses X
        self._series: list = []
        self._series_names: list = []
        self._cal = None               # (Setup, Result) while a calibration is shown
        self._cal_labels: dict = {}    # legend texts the user typed over
        self._cal_colors = list(F.CALIBRATION_COLORS)
        self._plain_colors = None      # the other charts' colours, kept safe
        self._drag = None

        self._build_grid()
        self._build_right()
        # The calibration graph follows the sheet, whatever changed it.
        for sig in (self.model.dataChanged, self.model.modelReset, self.model.layoutChanged,
                    self.model.rowsInserted, self.model.rowsRemoved, self.model.columnsInserted,
                    self.model.columnsRemoved, self.model.headerDataChanged):
            sig.connect(lambda *a: self._sheet_changed())

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(2)
        bar = QToolBar()
        bar.addAction("+ Column", lambda: self._edit(
            self.model.insert_column, self.model.columnCount()))
        bar.addAction("+ Row", lambda: self._edit(
            self.model.insert_row, self.model.rowCount()))
        bar.addAction("+ 20 Rows", lambda: self._edit(
            self.model.insert_row, self.model.rowCount(), 20))
        bar.addSeparator()
        bar.addAction("Delete column", lambda: self._edit(
            self.model.delete_column, max(0, self.table.currentIndex().column())))
        bar.addAction("Delete row", lambda: self._edit(
            self.model.delete_row, max(0, self.table.currentIndex().row())))
        bar.addSeparator()
        bar.addAction("Undo", self.undo)
        bar.addAction("Redo", self.redo)
        lv.addWidget(bar)
        lv.addWidget(self._build_xy_bar())
        lv.addWidget(self.table, 1)
        self._sheet_zoom = 100
        self.zoom_sheet = ZoomControl("the sheet", slider=True)
        self.zoom_sheet.changed.connect(self._set_sheet_zoom)
        self.table.verticalHeader().setDefaultSectionSize(30)

        # The right pane folds away into a strip of vertical tabs.
        self.left = left
        self.right = QWidget()
        rh = QHBoxLayout(self.right)
        rh.setContentsMargins(0, 0, 0, 0)
        rh.setSpacing(0)
        self.strip = QTabBar()
        self.strip.setShape(QTabBar.RoundedEast)
        for i in range(self.tabs.count()):
            self.strip.addTab(self.tabs.tabText(i))
            self.strip.setTabToolTip(i, "Click to bring this pane back")
        self.strip.tabBarClicked.connect(lambda i: i >= 0 and self._show_tab(i))
        self.strip.hide()
        rh.addWidget(self.tabs, 1)
        rh.addWidget(self.strip, 0, Qt.AlignTop)

        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 4)
        self.split.setSizes([620, 820])
        # Dragging the divider to an edge used to leave a blank window, so
        # neither side can be squeezed away: Minimize and Expand do that.
        self.split.setChildrenCollapsible(False)
        self.left.setMinimumWidth(120)
        self.right.setMinimumWidth(self.strip.sizeHint().width())
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.addWidget(self.split)
        for w in (self.table.viewport(), self.canvas, self.results.viewport(),
                  self.console.editor.viewport(), self.console.out.viewport()):
            w.installEventFilter(self)              # Ctrl+wheel, and which pane is in use

        self.statusBar().showMessage("Select columns by clicking their headers, then use Analyze or Graph")
        self.show_help()
        self._sync_xy_bar()
        self._show_link()
        self.mark_saved()

    def statusBar(self):
        return self.main.statusBar()

    # ---------------------------------------------------------------- grid
    def _build_grid(self):
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionsClickable(True)
        self.table.horizontalHeader().sectionDoubleClicked.connect(self.rename_column)
        self.table.horizontalHeader().sectionClicked.connect(self._header_clicked)
        self.table.setFont(QFont("Segoe UI", 10))
        self.table.horizontalHeader().setDefaultSectionSize(104)
        self.table.horizontalHeader().setTextElideMode(Qt.ElideRight)
        # The app forces its own light palette, so fixed colours are safe here.
        # A whole-column selection covers many empty rows, so keep it pale.
        self.table.setStyleSheet(
            "QTableView { gridline-color: #DCDCE0; }"
            "QTableView::item:selected { background: #D3E4F7; color: #10121A; }"
            "QHeaderView::section { background: #EFEFF2; color: #1A1A1C;"
            " padding: 4px; border: 0px; border-right: 1px solid #DCDCE0;"
            " border-bottom: 1px solid #CFCFD4; }"
            "QHeaderView::section:checked { background: #BFD8F2; }")
        self.table.selectionModel().selectionChanged.connect(self._show_selection)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._cell_menu)
        h = self.table.horizontalHeader()
        h.setContextMenuPolicy(Qt.CustomContextMenu)
        h.customContextMenuRequested.connect(self._column_menu)
        v = self.table.verticalHeader()
        v.setContextMenuPolicy(Qt.CustomContextMenu)
        v.customContextMenuRequested.connect(self._row_menu)
        self.model.before_edit = self.mark      # typing in a cell can be undone

    # --------------------------------------------------------- undo stack
    def mark(self):
        """Remember the sheet before a change, so Ctrl+Z can come back."""
        self._undo.append(self.model.snapshot())
        del self._undo[:-50]
        self._redo.clear()

    def undo(self):
        if not self._undo:
            self.statusBar().showMessage("Nothing to undo")
            return
        self._redo.append(self.model.snapshot())
        self.model.restore(self._undo.pop())
        self._after_restore()

    def redo(self):
        if not self._redo:
            return
        self._undo.append(self.model.snapshot())
        self.model.restore(self._redo.pop())
        self._after_restore()

    def _after_restore(self):
        self._show_selection()

    # ------------------------------------------------- X and Y columns
    def _build_xy_bar(self) -> QWidget:
        """The line above the sheet that says which column is X and which are Y."""
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 0, 4, 2)
        lay.setSpacing(6)
        self.cb_xcol = QComboBox()
        self.cb_xcol.setToolTip("The column for the X axis, such as concentration")
        self.btn_y = QToolButton()
        self.btn_y.setPopupMode(QToolButton.InstantPopup)
        self.btn_y.setToolTip("Tick one column, or every replicate")
        self.btn_y.setMenu(QMenu(self.btn_y))
        self.cb_ymode = QComboBox()
        self.cb_ymode.addItem("Y are replicates", "replicates")
        self.cb_ymode.addItem("Y are separate", "separate")
        self.cb_ymode.setToolTip("Replicates: one line, drawn as mean and error bar.\n"
                                 "Separate: one line for each column.")
        for combo in (self.cb_xcol, self.cb_ymode):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        for w in (self.cb_xcol, self.btn_y, self.cb_ymode):
            w.setMinimumWidth(56)           # give way when the sheet is narrow
        lay.addWidget(QLabel("X axis"))
        lay.addWidget(self.cb_xcol, 2)
        lay.addWidget(QLabel("Y axis"))
        lay.addWidget(self.btn_y, 1)
        lay.addWidget(self.cb_ymode, 1)
        self.cb_xcol.activated.connect(lambda i: self.set_xy(x=self.cb_xcol.itemData(i)))
        self.cb_ymode.activated.connect(
            lambda i: self.set_xy(mode=self.cb_ymode.itemData(i)))
        return bar

    def set_xy(self, x=None, y=None, mode=None):
        """Change any of X, Y and how Y is read. A column is never both."""
        if x is not None:
            self.x_col = x
            self.y_cols = [c for c in self.y_cols if c != x]
        if y is not None:
            self.y_cols = [c for c in self._all_names() if c in y]      # sheet order
            if self.x_col in self.y_cols:
                self.x_col = ""
        if mode is not None:
            self.y_mode = mode
        self._sync_xy_bar()
        if self.has_xy():
            self.statusBar().showMessage(f"X = {self.x_col};  Y = {', '.join(self.y_cols)}")

    def has_xy(self) -> bool:
        return bool(self.x_col and self.y_cols)

    def _sync_xy_bar(self):
        """Drop roles whose column has gone, then show the current choice."""
        names = self._all_names()
        self.x_col = self.x_col if self.x_col in names else ""
        self.y_cols = [c for c in self.y_cols if c in names]
        roles = {**{c: "Y" for c in self.y_cols}, **({self.x_col: "X"} if self.x_col else {})}
        now = (names, roles, self.y_mode)
        if now == getattr(self, "_xy_shown", None):
            return
        self._xy_shown = now
        self.model.roles = roles
        self.table.horizontalHeader().viewport().update()
        self.table.viewport().update()
        keep = self.opts.error_column
        self.cb_errcol.blockSignals(True)
        self.cb_errcol.clear(); self.cb_errcol.addItems([""] + names)
        self.cb_errcol.setCurrentText(keep if keep in names else "")
        self.cb_errcol.blockSignals(False)
        self.cb_xcol.clear()
        self.cb_xcol.addItem("not set", "")
        for c in names:
            self.cb_xcol.addItem(c, c)
        self.cb_xcol.setCurrentIndex(max(0, self.cb_xcol.findData(self.x_col)))
        self.cb_ymode.setCurrentIndex(self.cb_ymode.findData(self.y_mode))
        self.cb_ymode.setEnabled(len(self.y_cols) > 1)
        n = len(self.y_cols)
        text = "not set" if not n else self.y_cols[0] if n == 1 else f"{n} columns"
        self.btn_y.setText(text if len(text) <= 18 else text[:17] + "\u2026")
        menu = self.btn_y.menu()
        menu.clear()
        for c in names:
            a = menu.addAction(c)
            a.setCheckable(True)
            a.setChecked(c in self.y_cols)
            a.triggered.connect(lambda on, c=c: self.set_xy(
                y=[*self.y_cols, c] if on else [v for v in self.y_cols if v != c]))

    def selection_as(self, role: str):
        """Data menu and right-click: use the selected columns as X or Y."""
        names = self._selected_names()
        if not names:
            QMessageBox.information(self, APPNAME, "Click a column header first.")
        elif role == "X":
            self.set_xy(x=names[0])
        else:
            self.set_xy(y=names)

    def clear_xy(self):
        self.set_xy(x="", y=[])

    def xy_pairs(self, what: str, stack=True) -> list | None:
        """The X and Y to analyse, as a list of [(x name, x), (y name, y)].

        Uses the X/Y bar when both are set, otherwise the two selected columns.
        Replicates are pooled into one long X and Y (stack) or averaged.
        """
        if not self.has_xy():
            gs = self.groups(2, what, rows="pair")
            return gs and [gs]
        self._rows_skipped = 0
        x = self.model.numeric_rows(self.x_col)
        ys = [(c, self.model.numeric_rows(c)) for c in self.y_cols]
        if len(ys) > 1 and self.y_mode == "replicates":
            block = np.array([y for _, y in ys])
            name = f"{ys[0][0]} and {len(ys) - 1} more replicate(s)"
            if stack:
                x, y = np.tile(x, len(ys)), block.ravel()
            else:
                n = np.isfinite(block).sum(0)
                y = np.where(n > 0, np.nansum(block, 0) / np.maximum(n, 1), np.nan)
                name = f"mean of {len(ys)} replicates"
            ys = [(name, y)]
        out = []
        for name, y in ys:
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 3:
                out.append([(self.x_col, x[ok]), (name, y[ok])])
        if not out:
            QMessageBox.information(
                self, APPNAME, f"X is '{self.x_col}' and Y is '{', '.join(self.y_cols)}', but "
                "fewer than 3 rows have numbers in both. Check the X and Y boxes above the sheet.")
            return None
        return out

    def run_xy(self, fn, stack=True):
        """Run an X-against-Y analysis on the chosen columns."""
        pairs = self.xy_pairs("X then Y", stack)
        if not pairs:
            return
        try:
            text = "\n".join(fn(p) for p in pairs)
        except Exception as exc:
            text = f"That analysis could not run:\n\n{type(exc).__name__}: {exc}\n"
        if self.has_xy() and len(self.y_cols) > 1 and self.y_mode == "replicates":
            text += ("\nn counts every replicate reading.\n" if stack else
                     "\nThe mean of the replicates was used, so n is the number of rows.\n")
        if self._rows_skipped:
            text += (f"\nNote: {self._rows_skipped} row(s) had a number in only one of the "
                     "columns\nand were left out, so the pairs stay matched.\n")
        self.results.setPlainText(text)
        self._show_tab(0)

    # ------------------------------------------------------ context menus
    def _column_menu(self, pos):
        col = self.table.horizontalHeader().logicalIndexAt(pos)
        if col < 0:
            return
        m = QMenu(self)
        name = self.model.name(col)
        m.addAction(f"Rename '{name}'...", lambda: self.rename_column(col))
        m.addSeparator()
        # A right-click on one of several selected headers means all of them.
        many = [c for c in self._selected_names()] if col in self.selected_columns() else [name]
        m.addAction("Use as X", lambda: self.set_xy(x=name))
        m.addAction("Use as Y" if len(many) == 1 else f"Use these {len(many)} as Y",
                    lambda: self.set_xy(y=many))
        if self.x_col or self.y_cols:
            m.addAction("Clear X and Y", self.clear_xy)
        m.addSeparator()
        m.addAction("Insert column left", lambda: self._edit(self.model.insert_column, col))
        m.addAction("Insert column right", lambda: self._edit(self.model.insert_column, col + 1))
        m.addAction("Duplicate column", lambda: self._edit(self.model.duplicate_column, col))
        m.addSeparator()
        m.addAction("Move left", lambda: self._edit(self.model.move_column, col, -1))
        m.addAction("Move right", lambda: self._edit(self.model.move_column, col, 1))
        m.addSeparator()
        m.addAction("Clear contents", lambda: self._edit(self.model.clear_column, col))
        m.addAction("Delete column", lambda: self._edit(self.model.delete_column, col))
        m.exec(self.table.horizontalHeader().mapToGlobal(pos))

    def _row_menu(self, pos):
        row = self.table.verticalHeader().logicalIndexAt(pos)
        if row < 0:
            return
        m = QMenu(self)
        m.addAction("Insert row above", lambda: self._edit(self.model.insert_row, row))
        m.addAction("Insert row below", lambda: self._edit(self.model.insert_row, row + 1))
        m.addSeparator()
        m.addAction("Clear contents", lambda: self._edit(self.model.clear_row, row))
        m.addAction("Delete row", lambda: self._edit(self.model.delete_row, row))
        m.exec(self.table.verticalHeader().mapToGlobal(pos))

    def _cell_menu(self, pos):
        m = QMenu(self)
        m.addAction("Paste block\tCtrl+V", self.paste)
        m.addAction("Copy selected columns\tCtrl+C", self.copy_cols)
        m.addSeparator()
        m.addAction("Undo\tCtrl+Z", self.undo)
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _edit(self, fn, *args):
        self.mark()
        fn(*args)

    def _header_clicked(self, section: int):
        """Remember the order headers were clicked in.

        Qt reports a selection as a sorted set, which loses the order. For an
        X-then-Y analysis the order is the whole point, so track it here.
        """
        mods = QGuiApplication.keyboardModifiers()
        if not (mods & Qt.ControlModifier):
            self._click_order = [section]
        elif section in self._click_order:
            self._click_order.remove(section)
        else:
            self._click_order.append(section)

    def _show_selection(self):
        cols = self.selected_columns()
        if cols:
            names = ", ".join(self.model.name(c) for c in cols)
            self.statusBar().showMessage(f"Selected: {names}")

    def selected_columns(self) -> list[int]:
        """Which columns the analysis should use, in the order they were picked.

        Clicking a header selects a whole column; dragging across cells also
        counts.  Order matters for X-then-Y analyses, so we keep click order.
        """
        sm = self.table.selectionModel()
        chosen = {i.column() for i in sm.selectedColumns()}
        if not chosen:
            chosen = {idx.column() for idx in sm.selectedIndexes()}
        if not chosen:
            return []
        # Click order first, then anything selected by dragging, by index.
        ordered = [c for c in self._click_order if c in chosen]
        ordered += [c for c in sorted(chosen) if c not in ordered]
        return ordered

    def groups(self, need=None, what="data", rows=None):
        """Selected columns as (name, values); warns if the count is wrong.

        rows=None    each column on its own, blanks closed up (group tests)
        rows="pair"  only rows where every column has a number (X with Y)
        rows="keep"  every row kept, blanks as NaN (rows are categories)
        """
        cols = self.selected_columns()
        if self.y_cols and rows != "pair" and not self.table.selectionModel().selectedColumns():
            cols = [self._all_names().index(c) for c in self.y_cols]    # no header picked
        self._rows_skipped = 0
        if rows is None:
            gs = [(self.model.name(c), self.model.numeric(c)) for c in cols]
        else:
            full = [(self.model.name(c), self.model.numeric_rows(c)) for c in cols]
            full = [(n, x) for n, x in full if np.isfinite(x).any()]
            gs = full
            if full:
                ok_rows = np.array([np.isfinite(x) for _, x in full])
                if rows == "pair":
                    self._rows_skipped = int((ok_rows.any(0) & ~ok_rows.all(0)).sum())
                    gs = [(n, x[ok_rows.all(0)]) for n, x in full]
                else:
                    last = int(np.flatnonzero(ok_rows.any(0))[-1]) + 1
                    gs = [(n, x[:last]) for n, x in full]
        gs = [(n, x) for n, x in gs if len(x)]
        ok = (len(gs) >= -need) if (need is not None and need < 0) else \
             (need is None or len(gs) == need)
        if not ok:
            howmany = f"at least {-need}" if need < 0 else f"exactly {need}"
            QMessageBox.information(
                self, APPNAME,
                f"Select {howmany} column(s) with numbers in them ({what}).\n\n"
                "Click a column header to select it.\n"
                "Ctrl+click adds another; the order you click is the order used."
                + ("\n\nFor X against Y you can also use the X axis and Y axis boxes "
                   "above the sheet, which accept replicates." if rows == "pair" else ""))
            return None
        return gs

    # --------------------------------------------------------------- right
    def _build_right(self):
        self.tabs = QTabWidget()

        self.results = QPlainTextEdit(readOnly=True)
        self.results.setFont(QFont("Consolas", 10))
        self.results.setLineWrapMode(QPlainTextEdit.NoWrap)
        res_page = QWidget()
        rv = QVBoxLayout(res_page)
        rv.setContentsMargins(0, 0, 0, 0)
        rbar = QHBoxLayout()
        btn_advise = QPushButton("Which test should I use?")
        btn_advise.setToolTip("Looks at the selected columns and suggests a test")
        btn_advise.clicked.connect(self.suggest_test)
        btn_methods = QPushButton("Copy methods sentence")
        btn_methods.clicked.connect(self.copy_methods)
        rbar.addWidget(btn_advise)
        rbar.addWidget(btn_methods)
        rbar.addStretch(1)
        rv.addLayout(rbar)
        rv.addWidget(self.results, 1)
        self.tabs.addTab(res_page, "Results")

        self.fig = Figure(figsize=(6.4, 4.6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.mpl_connect("resize_event", self._relayout)
        self.canvas.mpl_connect("button_press_event", self._drag_start)
        self.canvas.mpl_connect("motion_notify_event", self._drag_move)
        self.canvas.mpl_connect("button_release_event", self._drag_end)
        fig_page = QWidget()
        fl = QHBoxLayout(fig_page)
        fl.setContentsMargins(0, 0, 0, 0)
        fsplit = QSplitter(Qt.Horizontal)
        self.fig_area = FigureArea(self.canvas)
        fsplit.addWidget(self.fig_area)
        fsplit.addWidget(self._build_controls())
        fsplit.setStretchFactor(0, 3)
        fsplit.setSizes([560, 350])
        fl.addWidget(fsplit)
        self.tabs.addTab(fig_page, "Figure")

        self.console = CodePane(self._console_namespace, on_figure=self.canvas.draw_idle,
                                context=self._code_context,
                                on_import=lambda: self.main.import_for_code(self),
                                on_table=self.main.open_result)
        self.tabs.addTab(self.console, "Python")

        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 4, 0)
        cl.setSpacing(2)
        self.zoom_right = ZoomControl("this pane")
        self.zoom_right.changed.connect(self._set_right_zoom)
        self.btn_min = tool("\u2212  Minimize", "Fold this pane away to the right edge",
                            self.minimize_right)
        self.btn_max = tool("\u25a1  Expand", "Hide the sheet so this pane fills the page",
                            self.toggle_expand)
        for w in (self.zoom_right, self.btn_min, self.btn_max):
            cl.addWidget(w)
        self.tabs.setCornerWidget(corner, Qt.TopRightCorner)
        self.tabs.currentChanged.connect(self._tab_changed)

    # ------------------------------------------ minimize, expand and zoom
    def _show_tab(self, i: int):
        """Bring a result into view, unfolding the pane if it is minimized."""
        if self.right_minimized():
            self.restore_right()
        self.tabs.setCurrentIndex(i)

    def _relayout(self, _event):
        """Refit the margins when the pane changes size, so labels stay whole."""
        if self.fig.axes:
            try:
                self.fig.tight_layout()
                F.fit_names(self.fig, self.opts)
                self.fig.tight_layout()
            except Exception:                   # pane too small to lay anything out
                pass

    def _tab_changed(self, i: int):
        self._active_pane = "right"
        self.zoom_right.set_value(self._right_zoom[self._right_key()], quiet=True)

    def _right_key(self) -> str:
        return ("results", "figure", "python")[self.tabs.currentIndex()]

    def right_minimized(self) -> bool:
        return self.tabs.isHidden()

    def minimize_right(self):
        if self.right_minimized():
            return
        if self.left.isHidden():
            self.toggle_expand()                    # never leave the page empty
        self._sizes = self.split.sizes()
        self.strip.setCurrentIndex(self.tabs.currentIndex())
        self.tabs.hide()
        self.strip.show()
        strip = self.strip.sizeHint().width()
        self.right.setFixedWidth(strip)
        self.split.setSizes([max(1, self.split.width() - strip), strip])  # sheet takes the rest
        self._active_pane = "sheet"

    def restore_right(self):
        self.right.setMinimumWidth(self.strip.sizeHint().width())
        self.right.setMaximumWidth(16777215)
        self.strip.hide()
        self.tabs.show()
        sizes = getattr(self, "_sizes", None)
        if not sizes or min(sizes) < 60:        # never come back to an empty side
            sizes = [self.split.width() * 0.43, self.split.width() * 0.57]
        self.split.setSizes([int(v) for v in sizes])

    def toggle_right(self):
        self.restore_right() if self.right_minimized() else self.minimize_right()

    def toggle_expand(self):
        if self.right_minimized():
            self.restore_right()
        grow = not self.left.isHidden()
        if grow:
            self._sizes = self.split.sizes()
        self.left.setVisible(not grow)
        if not grow:
            self.restore_right()                # give the sheet its width back
        self.btn_max.setText("\u25a3  Show sheet" if grow else "\u25a1  Expand")

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.MouseButtonPress, QEvent.Wheel):
            side = "sheet" if obj is self.table.viewport() else "right"
            if ev.type() == QEvent.MouseButtonPress:
                self._active_pane = side
            elif ev.modifiers() & Qt.ControlModifier:
                if ev.angleDelta().y():
                    self.zoom_control(side).step(1 if ev.angleDelta().y() > 0 else -1)
                return True
        return super().eventFilter(obj, ev)

    def zoom_control(self, side=None) -> ZoomControl:
        """The zoom buttons for the sheet or for the pane beside it."""
        side = side or self._active_pane
        if side == "right" and not self.right_minimized():
            return self.zoom_right
        return self.zoom_sheet if not self.left.isHidden() else self.zoom_right

    def _set_sheet_zoom(self, percent: int):
        old, self._sheet_zoom = self._sheet_zoom, percent
        ratio = percent / old
        self.table.setFont(QFont("Segoe UI", max(4, round(10 * percent / 100))))
        for h, size in ((self.table.horizontalHeader(), 104), (self.table.verticalHeader(), 30)):
            h.setFont(QFont("Segoe UI", max(4, round(9 * percent / 100))))
            h.setMinimumSectionSize(8)
            widths = [h.sectionSize(i) for i in range(h.count())]
            h.setDefaultSectionSize(max(8, round(size * percent / 100)))
            for i, w in enumerate(widths):          # keep columns the user widened
                h.resizeSection(i, max(8, round(w * ratio)))

    def _set_right_zoom(self, percent: int):
        key = self._right_key()
        self._right_zoom[key] = percent
        if key == "figure":
            self.fig_area.set_zoom(percent)
        else:
            boxes = [self.results] if key == "results" else [self.console.editor, self.console.out]
            for box in boxes:
                f = box.font()
                f.setPointSizeF(10 * percent / 100)
                box.setFont(f)

    def _code_context(self) -> dict:
        """Column names for the Python tab's templates and menu."""
        ctx = TP.context(self.model.df, self.x_col, self.y_cols, self._whole_columns())
        ctx["COLUMNS"] = [c for c in self._all_names()
                          if any(str(v).strip() for v in self.model.df[c])]
        return ctx

    def _show_link(self):
        """Tell the Python tab which data df holds right now."""
        cells = self.model.df.to_numpy()
        used = np.array([[bool(str(v).strip()) for v in row] for row in cells])
        rows, cols = int(used.any(1).sum()), int(used.any(0).sum())
        self.console.linked.setText(f"df = {self.name}: {rows} rows, {cols} columns" if rows
                                    else "df is empty: type, paste or import data")

    def set_up_table(self):
        """A table made by a script: choose X, Y and error bars ready for a graph."""
        label = C._label_column(self.model.df)
        numeric = [c for c in self._all_names() if len(self.model.numeric(c)) and c != label]
        means = [c for c in numeric if self._MEAN.search(c)]
        if not label or not means:
            return
        self.set_xy(x=label, y=means[:1])
        spread = [c for c in numeric if self._SPREAD.search(c)]
        if spread:
            self._set_error_column(spread[0])

    def _script_figure(self):
        """A script has drawn on `fig`: the app must not draw over it."""
        self._leave_calibration()
        self.opts.kind = "bar"
        self._show_kind("bar")
        self._series, self._series_names, self._xy = [], [], None

    def _add_column(self, name: str, values):
        """add_column(...) in a script: a new column beside the data."""
        if isinstance(values, pd.Series):       # line up by row number
            values = values.reindex(range(len(self.model.df)))
        values = [None if v is None or v is pd.NA else
                  float(v) if isinstance(v, (int, float, np.number)) else v
                  for v in np.asarray(values, dtype=object).ravel()]
        self.mark()
        self.model.add_columns({str(name): values})

    def _console_namespace(self):
        """What a script in the Python tab can see."""
        import matplotlib.pyplot as plt

        def show():
            """Push whatever was drawn on `fig` into the Figure tab."""
            self._script_figure()
            self._relayout(None)            # room for long names under the axis
            self.canvas.draw_idle()
            self._show_tab(1)

        text = self.model.df
        filled = text.map(lambda v: bool(str(v).strip()))
        ns = {
            "df": self.model.numeric_frame(), "sheet": self.model,
            "raw": text.loc[filled.any(axis=1), filled.any(axis=0)].copy(),
            "X": self.x_col, "Y": list(self.y_cols),
            "selected": [c for c in self._whole_columns() if len(self.model.numeric(c))],
            "add_column": self._add_column, "to_sheet": self.main.page_from_code,
            "read_file": read_any,
            "np": np, "pd": pd, "stats": scipy_stats, "plt": plt,
            "fig": self.fig, "show": show, "show_fig": show,
            "analyses": A, "figures": F,
            "pages": self.main.page_frames(),       # {"Page 1": DataFrame, ...}
        }
        for name, mod in (("px", "plotly.express"), ("go", "plotly.graph_objects"),
                          ("sns", "seaborn"), ("pg", "pingouin")):
            try:
                ns[name] = __import__(mod, fromlist=["_"])
            except Exception:
                pass
        return ns

    def _build_controls(self) -> QWidget:
        box = QWidget()
        outer = QVBoxLayout(box)
        outer.setContentsMargins(8, 8, 8, 8)

        self.cal_panel = CalibrationPanel()
        self.cal_panel.changed.connect(self._cal_update)
        self.cal_panel.columns_wanted.connect(self.choose_cal_columns)
        self.cal_panel.report_wanted.connect(self.cal_report)

        form = QFormLayout()
        self.cb_kind = QComboBox()
        for key, label in F.CHART_TYPES:
            self.cb_kind.addItem(label, key)
        self.cb_kind.currentIndexChanged.connect(self._kind_changed)
        form.addRow("Chart", self.cb_kind)

        self.ed_title = QLineEdit(); self.ed_title.textChanged.connect(self._opts_changed)
        self.ed_x = QLineEdit(); self.ed_x.textChanged.connect(self._opts_changed)
        self.ed_y = QLineEdit(); self.ed_y.textChanged.connect(self._opts_changed)
        for w in (self.ed_x, self.ed_y):
            w.textEdited.connect(self._labels_touched)
        form.addRow("Title", self.ed_title)
        form.addRow("X label", self.ed_x)
        form.addRow("Y label", self.ed_y)

        self.cb_err = QComboBox()
        self.cb_err.addItems(["sem", "sd", "ci95", "none", "from column"])
        self.cb_err.setToolTip("'from column' uses SD or SEM values you already have in the sheet")
        self.cb_err.currentTextChanged.connect(self._opts_changed)
        form.addRow("Error bars", self.cb_err)
        self.cb_errcol = QComboBox()
        self.cb_errcol.setToolTip("For line and grouped bar graphs with one Y column")
        self.cb_errcol.currentTextChanged.connect(self._opts_changed)
        form.addRow("Error column", self.cb_errcol)

        dots = QHBoxLayout()
        self.ck_points = QCheckBox("Show"); self.ck_points.setChecked(True)
        self.ck_points.setToolTip("One dot for every reading, on top of the bars")
        self.ck_points.stateChanged.connect(self._opts_changed)
        self.cb_dots = QComboBox(); self.cb_dots.addItems(["White", "Black", "Group colour"])
        self.cb_dots.currentTextChanged.connect(self._opts_changed)
        self.sp_dot = QSpinBox(); self.sp_dot.setRange(4, 150); self.sp_dot.setValue(26)
        self.sp_dot.setToolTip("Dot size")
        self.sp_dot.valueChanged.connect(self._opts_changed)
        for w in (self.ck_points, self.cb_dots, self.sp_dot):
            dots.addWidget(w)
        form.addRow("Data dots", dots)

        self.cb_style = QComboBox()
        self.cb_style.addItems(["BioStat", "Prism classic"])
        self.cb_style.setToolTip(
            "Prism classic: bold axis titles, outward ticks, square markers")
        self.cb_style.currentTextChanged.connect(self._style_changed)
        form.addRow("Style", self.cb_style)

        self.ed_note = QLineEdit()
        self.ed_note.setPlaceholderText("text placed inside the plot")
        self.ed_note.textChanged.connect(self._opts_changed)
        form.addRow("Annotation", self.ed_note)
        outer.addLayout(form)
        outer.addWidget(self.cal_panel)

        self.cal_note = QGroupBox("Equation in the graph")
        nf = QFormLayout(self.cal_note)
        self.ck_note = QCheckBox("Show equation and R²"); self.ck_note.setChecked(True)
        self.ck_note.toggled.connect(self._opts_changed)
        nf.addRow(self.ck_note)
        self.cb_notepos = QComboBox()
        self.cb_notepos.addItems([*F.NOTE_POS, "dragged"])
        self.cb_notepos.activated.connect(self._note_preset)
        nf.addRow("Position", self.cb_notepos)
        hint = QLabel("Drag the equation or the legend with the mouse to move it.")
        hint.setWordWrap(True)
        nf.addRow(hint)
        outer.addWidget(self.cal_note)
        self.cal_panel.hide(); self.cal_note.hide()

        # ---- colours -----------------------------------------------------
        colgrp = QGroupBox("Colours and legend text")
        cg = QVBoxLayout(colgrp)
        prow = QHBoxLayout()
        self.cb_pal = QComboBox()
        self.cb_pal.addItems(list(F.PALETTES))
        self.cb_pal.currentTextChanged.connect(self._palette_changed)
        prow.addWidget(QLabel("Palette"))
        prow.addWidget(self.cb_pal, 1)
        cg.addLayout(prow)

        rrow = QHBoxLayout()
        self.cb_ramp = QComboBox()
        self.cb_ramp.addItems(F.COLORMAPS)
        btn_ramp = QPushButton("Apply gradient")
        btn_ramp.setToolTip("Spread the series across a continuous colour scale")
        btn_ramp.clicked.connect(self._apply_ramp)
        rrow.addWidget(self.cb_ramp, 1)
        rrow.addWidget(btn_ramp)
        cg.addLayout(rrow)

        btn_blend = QPushButton("Blend first colour to last")
        btn_blend.setToolTip("Fade between the first and last series colour, "
                             "for a graded series such as a dose range")
        btn_blend.clicked.connect(self._blend)
        cg.addWidget(btn_blend)

        self.color_box = QWidget()
        self.color_lay = QVBoxLayout(self.color_box)
        self.color_lay.setContentsMargins(0, 4, 0, 0)
        cg.addWidget(self.color_box)
        outer.addWidget(colgrp)

        # ---- legend ------------------------------------------------------
        leggrp = QGroupBox("Legend")
        lg = QFormLayout(leggrp)
        self.ck_legend = QCheckBox("Show legend")
        self.ck_legend.stateChanged.connect(self._opts_changed)
        lg.addRow(self.ck_legend)
        self.cb_legpos = QComboBox()
        self.cb_legpos.addItems(list(F.LEGEND_POS))
        self.cb_legpos.currentTextChanged.connect(self._opts_changed)
        self.cb_legpos.activated.connect(self._legend_preset)
        lg.addRow("Position", self.cb_legpos)
        outer.addWidget(leggrp)

        # ---- asterisks ---------------------------------------------------
        self.sig_box = QGroupBox("Asterisks (significance)")
        sg = QFormLayout(self.sig_box)
        self.cb_sig = QComboBox(); self.cb_sig.addItems(SIG.MODES)
        sg.addRow("Compare", self.cb_sig)
        self.cb_sigctrl = QComboBox()
        sg.addRow("Control", self.cb_sigctrl)
        self.cb_sigdata = QComboBox(); self.cb_sigdata.addItems(list(SIG.KINDS))
        self.cb_sigdata.setToolTip("'Which test should I use?' in Results helps you decide")
        sg.addRow("My data are", self.cb_sigdata)
        self.cb_sigtext = QComboBox(); self.cb_sigtext.addItems(["Asterisks", "P values"])
        sg.addRow("Show", self.cb_sigtext)
        self.ck_sigbr = QCheckBox("Brackets")
        self.ck_signs = QCheckBox("Write ns when not significant")
        self.ck_sigkey = QCheckBox("Explain under the graph"); self.ck_sigkey.setChecked(True)
        for w in (self.ck_sigbr, self.ck_signs, self.ck_sigkey):
            sg.addRow(w)
            w.toggled.connect(self._opts_changed)
        for w in (self.cb_sig, self.cb_sigctrl, self.cb_sigdata, self.cb_sigtext):
            w.currentIndexChanged.connect(self._opts_changed)
        hint = QLabel("Drag a star or bracket on the graph to move it.")
        hint.setWordWrap(True)
        sg.addRow(hint)
        self.btn_sigreset = QPushButton("Put them back")
        self.btn_sigreset.clicked.connect(self._reset_marks)
        sg.addRow(self.btn_sigreset)
        self.lb_sig = QLabel()
        self.lb_sig.setWordWrap(True)
        sg.addRow(self.lb_sig)
        outer.addWidget(self.sig_box)

        # ---- appearance --------------------------------------------------
        appgrp = QGroupBox("Appearance")
        ag = QFormLayout(appgrp)
        self.ck_values = QCheckBox("Value labels on bars")
        self.ck_grid = QCheckBox("Gridlines")
        self.ck_logx = QCheckBox("log10 of X (XY and line graphs)")
        self.ck_logx.setToolTip("Plots and fits against log10 of the X column, as for DPPH.\n"
                                "Leave it off if the column already holds log values.")
        self.ck_logx.clicked.connect(self._logx_clicked)
        for w in (self.ck_values, self.ck_grid):
            w.stateChanged.connect(self._opts_changed)
            ag.addRow(w)
        ag.addRow(self.ck_logx)
        self.sp_font = QDoubleSpinBox(); self.sp_font.setRange(6, 28); self.sp_font.setValue(11)
        self.sp_alpha = QDoubleSpinBox(); self.sp_alpha.setRange(0.1, 1.0)
        self.sp_alpha.setSingleStep(0.05); self.sp_alpha.setValue(1.0)
        self.sp_width = QDoubleSpinBox(); self.sp_width.setRange(0.1, 1.0)
        self.sp_width.setSingleStep(0.05); self.sp_width.setValue(0.62)
        self.sp_bins = QSpinBox(); self.sp_bins.setRange(3, 100); self.sp_bins.setValue(12)
        for w in (self.sp_font, self.sp_alpha, self.sp_width, self.sp_bins):
            w.valueChanged.connect(self._opts_changed)
        ag.addRow("Font size", self.sp_font)
        ag.addRow("Opacity", self.sp_alpha)
        ag.addRow("Bar width", self.sp_width)
        ag.addRow("Histogram bins", self.sp_bins)
        self.ed_ymin = QLineEdit(); self.ed_ymin.setPlaceholderText("auto")
        self.ed_ymax = QLineEdit(); self.ed_ymax.setPlaceholderText("auto")
        for w in (self.ed_ymin, self.ed_ymax):
            w.editingFinished.connect(self._opts_changed)
        ag.addRow("Axis min", self.ed_ymin)
        ag.addRow("Axis max", self.ed_ymax)
        outer.addWidget(appgrp)

        exp = QGroupBox("Export")
        el = QVBoxLayout(exp)
        for label, fn in (("PNG 300 dpi", lambda: self.export(300)),
                          ("PNG 600 dpi", lambda: self.export(600)),
                          ("SVG (vector)", lambda: self.export(0, "svg")),
                          ("PDF (vector)", lambda: self.export(0, "pdf")),
                          ("Copy image", self.copy_figure)):
            btn = QPushButton(label); btn.clicked.connect(fn); el.addWidget(btn)
        outer.addWidget(exp)
        outer.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(box)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for combo in box.findChildren(QComboBox):       # long items must not widen it
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
        return scroll

    # ------------------------------------------------------------- series
    def _sync_series_rows(self, n: int):
        """One row per series: a colour button and an editable legend label."""
        while self.color_lay.count():
            item = self.color_lay.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self._color_buttons = []
        self._label_edits = []
        while len(self.opts.labels) < n:
            idx = len(self.opts.labels)
            self.opts.labels.append(
                self._series_names[idx] if idx < len(self._series_names) else f"Series {idx+1}")
        for i in range(n):
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            cb = ColorButton(self.opts.colors[i % len(self.opts.colors)],
                             self._colors_changed)
            ed = QLineEdit(self.opts.labels[i])
            ed.setToolTip("The text used for this series in the legend")
            ed.textEdited.connect(self._labels_edited)
            rl.addWidget(cb)
            rl.addWidget(ed, 1)
            self.color_lay.addWidget(row)
            self._color_buttons.append(cb)
            self._label_edits.append(ed)

    def _labels_edited(self, *_):
        if self.opts.kind == "calibration" and self._cal:
            # Remember only what was typed; the rest keeps following the data.
            auto = F.calibration_labels(*self._cal)
            self._cal_labels = {i: e.text() for i, e in enumerate(self._label_edits)
                                if e.text().strip() and i < len(auto) and e.text() != auto[i]}
        self.opts.labels = [e.text() for e in self._label_edits]
        if not self.ck_legend.isChecked():
            self.ck_legend.setChecked(True)      # editing a label implies wanting one
        self.redraw()

    def _labels_touched(self, *_):
        self._auto_labels = False

    def _set_auto_labels(self, xlab: str, ylab: str):
        if not self._auto_labels:
            return
        for widget, text in ((self.ed_x, xlab), (self.ed_y, ylab)):
            widget.blockSignals(True)
            widget.setText(text)
            widget.blockSignals(False)

    def _colors_changed(self):
        for i, cb in enumerate(self._color_buttons):
            while len(self.opts.colors) <= i:
                self.opts.colors.append("#888888")
            self.opts.colors[i] = cb.color()
        self.redraw()

    def _palette_changed(self, name):
        self.opts.colors = list(F.PALETTES[name])
        self._sync_series_rows(len(self._color_buttons) or 4)
        self.redraw()

    def _apply_ramp(self):
        n = max(len(self._color_buttons), 2)
        self.opts.colors[:n] = F.ramp(self.cb_ramp.currentText(), n)
        self._sync_series_rows(n)
        self.redraw()

    def _blend(self):
        n = len(self._color_buttons)
        if n < 2:
            return
        self.opts.colors[:n] = F.blend(self._color_buttons[0].color(),
                                       self._color_buttons[-1].color(), n)
        self._sync_series_rows(n)
        self.redraw()

    def _kind_changed(self, *_):
        kind = self.cb_kind.currentData()
        if kind and (self._series or kind == "calibration"):
            self.make_graph(kind)
        else:
            self._opts_changed()

    def _style_changed(self, name):
        # Prism reports spread as SD, so switch the error bars to match.
        if name == "Prism classic":
            self.cb_err.blockSignals(True)
            self.cb_err.setCurrentText("sd")
            self.cb_err.blockSignals(False)
        self._opts_changed()

    def _opts_changed(self, *_):
        o = self.opts
        o.kind = self.cb_kind.currentData() or "bar"
        o.title = self.ed_title.text()
        o.xlabel = self.ed_x.text()
        o.ylabel = self.ed_y.text()
        o.error = self.cb_err.currentText()
        o.show_points = self.ck_points.isChecked()
        self.cb_dots.setEnabled(o.show_points); self.sp_dot.setEnabled(o.show_points)
        o.dot_color, o.point_size = self.cb_dots.currentText(), self.sp_dot.value()
        o.error_column = self.cb_errcol.currentText()
        self.cb_errcol.setEnabled(o.error == "from column")
        o.show_values = self.ck_values.isChecked()
        o.legend = self.ck_legend.isChecked()
        o.legend_pos = self.cb_legpos.currentText()
        o.grid = self.ck_grid.isChecked()
        o.font_size = self.sp_font.value()
        o.alpha = self.sp_alpha.value()
        o.bar_width = self.sp_width.value()
        o.bins = self.sp_bins.value()
        o.style = self.cb_style.currentText()
        o.annotation = self.ed_note.text()
        o.note = self.ck_note.isChecked()
        o.log_x = self.ck_logx.isChecked()
        o.sig = self.cb_sig.currentText()
        o.sig_data = self.cb_sigdata.currentText()
        o.sig_control = max(0, self.cb_sigctrl.currentIndex())
        o.sig_text = self.cb_sigtext.currentText()
        o.sig_brackets = self.ck_sigbr.isChecked()
        o.sig_ns = self.ck_signs.isChecked()
        o.sig_key = self.ck_sigkey.isChecked()
        self._sync_sig()

        def num(w):
            try:
                return float(w.text())
            except ValueError:
                return None
        o.y_min, o.y_max = num(self.ed_ymin), num(self.ed_ymax)
        self.redraw()

    def make_graph(self, kind: str):
        """Pick the columns a chart needs, then draw it."""
        if kind == "calibration":
            self.start_calibration()
            return
        if kind in ("bar", "bar_grouped", "line"):
            kind = self._use_summary(kind)
        logx = self._choose_log_x(kind)
        if kind == "dose":
            pairs = self._inhibition_pairs("concentration then response")
            if not pairs:
                return
            gs = pairs[0]
            if len(pairs) > 1:
                self.statusBar().showMessage(
                    f"This graph holds one curve, so it shows {gs[1][0]}")
            report, fit = A.fit_ic50(gs, x_is_log=False)
            if fit is None:
                QMessageBox.information(self, APPNAME, report)
                return
            self.last_fit = fit
            self._series = gs
            self._series_names = ["data", "fitted curve"]
        elif kind == "xy":
            pairs = self.xy_pairs("X then Y")
            if not pairs:
                return
            reps = self.has_xy() and len(self.y_cols) > 1 and self.y_mode == "replicates"
            if self.has_xy():
                self._series = [(c, self.model.numeric_rows(c))
                                for c in (self.x_col, *self.y_cols)]
            else:
                self._series = pairs[0]
            self._xy = {"replicates": reps}
            if len(self._series) == 2 or reps:
                x, y = pairs[0][0][1], pairs[0][1][1]
                if logx:
                    y, x = y[x > 0], np.log10(x[x > 0])
                self._series_names = [f"mean (n = {len(self.y_cols)})" if reps
                                      else pairs[0][1][0],
                                      F.line_label(x, y) if len(set(x)) > 2 else "fit"]
            else:
                self._series_names = [n for n, _ in self._series[1:]]
        else:
            by_row = kind in ("bar_grouped", "bar_stacked", "line", "area")
            self._xy = None
            gs = self._rows_against_x(kind) if by_row and self.has_xy() else self.groups(-1, "the groups", rows="keep" if by_row else None)
            if not gs:
                return
            self._series = gs
            self._series_names = [n for n, _ in gs]

        self._leave_calibration()
        self.ck_logx.setChecked(logx)
        self.opts.labels = list(self._series_names)
        self.cb_kind.blockSignals(True)
        idx = self.cb_kind.findData(kind)
        if idx >= 0:
            self.cb_kind.setCurrentIndex(idx)
        self.cb_kind.blockSignals(False)
        self.opts.kind = kind
        self._fill_controls()
        if kind in ("xy", "dose"):
            y = self._series[1][0]
            if kind == "xy" and self._xy["replicates"]:
                y = re.sub(r"[ _]\d+$", "", y)      # "Absorbance_1" -> "Absorbance"
            if all("inhibition" in n.lower() for n, _ in self._series[1:]):
                y = "% Inhibition"
            x = self._series[0][0]
            self._set_auto_labels(f"log10 {x}" if logx else x, y if len(self._series) == 2
                                  or kind == "dose" or self._xy["replicates"]
                                  or y == "% Inhibition" else "Value")
        elif self._xy:
            pct = all("inhibition" in c.lower() for c in self.y_cols)
            self._set_auto_labels(f"log10 {self.x_col}" if logx else self.x_col,
                                  "% Inhibition" if pct else self.y_cols[0]
                                  if len(self.y_cols) == 1 else "Value")
        elif kind in ("pie", "donut"):
            self._set_auto_labels("", "")
        elif kind == "histogram":
            self._set_auto_labels("Value", "Count")
        else:
            self._set_auto_labels("", "Value")
        # Several series on one axis need a key; a single series rarely does.
        multi = kind in ("bar_grouped", "bar_stacked", "line", "area",
                         "histogram", "pie", "donut")
        self.ck_legend.blockSignals(True)
        self.ck_legend.setChecked((multi and len(self._series) > 1) or kind == "xy")
        self.ck_legend.blockSignals(False)
        self._sync_series_rows(len(self._series_names))
        self._opts_changed()
        self._show_tab(1)

    def _fill_controls(self, index=None):
        """List this graph's groups as possible controls, guessing by name."""
        names = [n for n, _ in self._series]
        old = [self.cb_sigctrl.itemText(i) for i in range(self.cb_sigctrl.count())]
        if index is None and names == old:
            return                              # same groups: keep the user's choice
        if index is None:
            self.opts.sig_moves = {}            # positions belonged to the old groups
            index = next((i for i, n in enumerate(names) if D._CONTROL.search(n)), 0)
        self.cb_sigctrl.blockSignals(True)
        self.cb_sigctrl.clear(); self.cb_sigctrl.addItems(names)
        self.cb_sigctrl.setCurrentIndex(index)
        self.cb_sigctrl.blockSignals(False)

    def _sync_sig(self):
        """Show the asterisk options that apply, and which test is in use."""
        o = self.opts
        fits = o.kind in SIG.GRAPHS
        for w in (self.cb_sig, self.cb_sigdata, self.cb_sigtext, self.ck_signs, self.ck_sigkey):
            w.setEnabled(fits)
        self.cb_sigctrl.setEnabled(fits and o.sig == SIG.MODES[1])
        self.ck_sigbr.setEnabled(fits and o.sig == SIG.MODES[1])
        self.btn_sigreset.setEnabled(bool(o.sig_moves))
        text, warn = "", False
        if not fits:
            text = "For bar (vertical), box, violin and column scatter graphs."
        elif o.sig != "None" and self._series:
            try:
                pairs, test = SIG.compare(self._series, o.sig, o.sig_data, o.sig_control)
                n = sum(p < 0.05 for *_, p in pairs)
                text = f"Test: {test}. {n} of {len(pairs)} significant."
                extra = SIG.advice(self._series, o.sig_data)
                text, warn = text + ("\n" + extra if extra else ""), bool(extra)
            except ValueError as exc:
                text, warn = str(exc), True
        self.lb_sig.setText(text)
        self.lb_sig.setStyleSheet("background: #FFF4D6; color: #5C4300; padding: 4px;"
                                  if warn else "color: #555;")

    def _logx_clicked(self, on: bool):
        self._logx_choice = on                  # from now on the user decides
        if self.opts.kind in ("xy", "line") and self._series:
            self.make_graph(self.opts.kind)

    def _choose_log_x(self, kind: str) -> bool:
        """Percent inhibition over a wide dose range is read against log dose."""
        if kind not in ("xy", "line"):
            return False
        if self._logx_choice is not None:
            return self._logx_choice
        if not self.has_xy() or not all("inhib" in c.lower() for c in self.y_cols) \
                or re.search(r"\blog", self.x_col, re.I):
            return False
        x = self.model.numeric(self.x_col)
        return bool(len(x) and x.min() >= 0 and (x > 0).sum() > 2
                    and x.max() / x[x > 0].min() >= 30)

    _MEAN = re.compile(r"\bmean\b|\baverage\b|\bavg\b", re.I)
    _SPREAD = re.compile(r"^(sd|std|sem|se)\b|\b(sd|sem|std\.?( dev\w*)?)$", re.I)

    def _use_summary(self, kind: str) -> str:
        """Notice a table of means, such as one made in Python, and set it up.

        Averaging a column of means would give one meaningless bar, so each
        row becomes a bar, with the SD or SEM column as its error bar.
        """
        names, whole = self._all_names(), self._whole_columns()
        nums = {c: self.model.numeric_rows(c) for c in names}
        numeric = [c for c in names if np.isfinite(nums[c]).any()]
        picked = [c for c in whole if c in numeric and not self._SPREAD.search(c)]
        if whole and picked and all(self._MEAN.search(c) for c in picked):
            means = picked
        elif not whole and self.has_xy() and self.x_col not in numeric:
            return "bar_grouped" if kind == "bar" else kind      # X holds names
        else:
            return kind
        label = self.x_col or C._label_column(self.model.df) or ""
        if not label:
            return kind
        self.set_xy(x=label, y=means, mode="separate")
        spread = [c for c in whole if c in numeric and self._SPREAD.search(c)] or \
                 [c for c in numeric if self._SPREAD.search(c)]
        if spread and len(means) == 1:
            self._set_error_column(spread[0])
        return "bar_grouped" if kind == "bar" else kind

    def _set_error_column(self, name: str):
        for combo, text in ((self.cb_err, "from column"), (self.cb_errcol, name)):
            combo.blockSignals(True); combo.setCurrentText(text); combo.blockSignals(False)
        self.opts.error, self.opts.error_column = "from column", name

    def _whole_columns(self) -> list[str]:
        """Columns whose header is selected, in the order they were clicked."""
        whole = {self.model.name(i.column())
                 for i in self.table.selectionModel().selectedColumns()}
        return [n for n in self._selected_names() if n in whole]

    def _rows_against_x(self, kind: str) -> list:
        """Series for a line or bar chart whose axis comes from the X column."""
        xs = self.model.numeric_rows(self.x_col)
        cells = [str(v).strip() for v in self.model.df[self.x_col]]
        ys = [(c, self.model.numeric_rows(c)) for c in self.y_cols]
        block = np.array([y for _, y in ys])
        numeric = np.isfinite(xs).sum() >= 2 and not any(
            c for c, v in zip(cells, xs) if c and not np.isfinite(v))
        keep = np.isfinite(block).any(0) & (np.isfinite(xs) if numeric else
                                            np.array([bool(c) for c in cells]))
        order = np.flatnonzero(keep)
        if numeric:
            order = order[np.argsort(xs[order], kind="stable")]
        self._xy = {"labels": [f"{xs[i]:g}" if numeric else cells[i] for i in order],
                    "x": [float(xs[i]) for i in order] if numeric else None,
                    "rows": [int(i) for i in order]}
        if len(ys) > 1 and self.y_mode == "replicates" and kind in ("line", "bar_grouped"):
            self._xy["block"] = [[float(v) for v in row] for row in block[:, order]]
            n = np.isfinite(block[:, order]).sum(0)
            mean = np.nansum(block[:, order], 0) / np.maximum(n, 1)
            return [(f"mean (n = {len(ys)})", mean)]
        return [(c, y[order]) for c, y in ys]

    def redraw(self):
        if not self._series:
            return
        extra = None
        if self.opts.kind == "dose" and self.last_fit:
            extra = {"fit": self.last_fit["popt"], "logx": self.last_fit["logx"],
                     "y": self.last_fit["y"]}
        if self.opts.kind == "calibration":
            extra = {"cal": self._cal}
        elif self._xy:
            extra = {"xy": dict(self._xy)}
            if self._xy.get("block"):
                # Worked out here so the Error bars box keeps working.
                extra["xy"]["err"] = [F._err(v[np.isfinite(v)], self.opts.error)
                                      for v in np.array(self._xy["block"], float).T]
            elif self.opts.error == "from column" and len(self._series) == 1 \
                    and self.opts.error_column in self._all_names():
                spread = self.model.numeric_rows(self.opts.error_column)
                rows = [i for i in self._xy.get("rows", []) if i < len(spread)]
                if len(rows) == len(self._series[0][1]):
                    extra["xy"]["err"] = [float(spread[i]) for i in rows]
        try:
            F.draw(self.fig, self._series, self.opts, extra)
            self.canvas.draw_idle()
        except Exception as exc:                      # never let a draw kill the app
            QMessageBox.warning(self, APPNAME, f"Could not draw that chart:\n{exc}")

    # ------------------------------------------------- calibration curve
    def start_calibration(self):
        """Find the standards and draw the curve, asking only if unsure."""
        cols = self.selected_columns()
        names = [self.model.name(c) for c in cols if len(self.model.numeric(c))]
        if self.has_xy():
            names = [self.x_col, *self.y_cols]
        setup = C.guess_setup(self.model.df, names)
        if setup is None or not C.compute(self.model.df, setup).ok:
            setup = self._ask_cal_columns(setup)
        if setup is None:                       # cancelled: put the old choice back
            self._show_kind(self.opts.kind)
            return
        if self.opts.kind != "calibration":
            self._plain_colors = list(self.opts.colors)
            self.opts.colors = list(self._cal_colors)
            # Replicate spread is conventionally shown as SD on a standard curve.
            self.cb_err.blockSignals(True); self.cb_err.setCurrentText("sd")
            self.cb_err.blockSignals(False)
        self._cal_labels = {}
        self.opts.note_pos = self.opts.legend_xy = None
        self.cb_notepos.setCurrentText("auto")
        self.opts.kind = "calibration"
        self._show_kind("calibration")
        self.cal_panel.load(setup, self.model.df)
        self.cal_panel.show(); self.cal_note.show()
        self.ck_legend.blockSignals(True); self.ck_legend.setChecked(True)
        self.ck_legend.blockSignals(False)
        self._cal_axis_labels()
        self._cal_update()
        self._opts_changed()
        self.cal_report(show=False)
        self._show_tab(1)

    def _show_kind(self, kind):
        self.cb_kind.blockSignals(True)
        self.cb_kind.setCurrentIndex(self.cb_kind.findData(kind))
        self.cb_kind.blockSignals(False)

    def _leave_calibration(self):
        """Give the other charts their own colours back and hide the panel."""
        if self._plain_colors is not None:
            self._cal_colors = list(self.opts.colors)
            self.opts.colors = self._plain_colors
            self._plain_colors = None
        self._cal = None
        self.cal_panel.hide(); self.cal_note.hide()

    def _cal_axis_labels(self):
        s = self.cal_panel.setup
        self._set_auto_labels(s.x_label, s.y_label)

    def _ask_cal_columns(self, setup):
        dlg = CalibrationDialog(self._all_names(), setup, self)
        return dlg.apply_to(setup) if dlg.exec() else None

    def choose_cal_columns(self):
        if self._ask_cal_columns(self.cal_panel.setup) is None:
            return
        self.cal_panel.refresh_samples(self.model.df, first=True)
        self._cal_axis_labels()
        self._cal_update()
        self._opts_changed()

    def _sheet_changed(self):
        self._sync_xy_bar()
        self._show_link()
        if self.opts.kind == "calibration" and self._cal:
            self.cal_panel.refresh_samples(self.model.df)
            self._cal_update()

    def _cal_update(self):
        """Recalculate everything from the sheet and the panel, then redraw."""
        if self.opts.kind != "calibration" or self.cal_panel.setup is None:
            return
        self.cal_panel.read()
        setup = self.cal_panel.setup
        res = C.compute(self.model.df, setup)
        self._cal = (setup, res)
        self.cal_panel.show_result(res)
        notes = res.warnings if res.ok else [res.problem]
        self.statusBar().showMessage(
            f"CHECK: {notes[0]}" if notes else f"{res.equation}   R² {res.r2_text}")
        self._series = [(setup.x_col, res.x), ("mean", res.y_mean)]
        auto = F.calibration_labels(setup, res) if res.ok else []
        self._series_names = auto
        self.opts.labels = [self._cal_labels.get(i, t) for i, t in enumerate(auto)]
        if len(self._label_edits) != len(auto):
            self._sync_series_rows(len(auto))
            if len(self._color_buttons) == 5:
                self._color_buttons[4].hide()       # that legend line has no symbol
        for ed, text in zip(self._label_edits, self.opts.labels):
            if ed.text() != text:
                ed.setText(text)                    # setText does not fire textEdited
        self.redraw()

    def cal_report(self, *_, show=True):
        if self._cal:
            self.results.setPlainText(C.report(*self._cal))
            if show:
                self._show_tab(0)

    # ------------------------------------- dragging the equation and legend
    def _movable(self):
        """What the mouse can pick up: (kind, artist), front one first."""
        if not self.fig.axes:
            return []
        ax = self.fig.axes[0]
        if self.opts.kind != "calibration":
            return [("mark", a) for a in [*ax.texts, *ax.lines] if hasattr(a, "_mark")]
        items = [("note", t) for t in ax.texts if t.get_gid() == "cal_note"]
        if ax.get_legend() is not None and self.opts.legend_pos != "outside right":
            items.append(("legend", ax.get_legend()))
        return items

    def _hit(self, event):
        """The movable thing under the mouse, or None."""
        for what, artist in self._movable():
            box = artist.get_window_extent()
            if what == "mark":                      # stars are small: be generous
                box = box.padded(5)
            if box.contains(event.x, event.y):
                return what, artist
        return None

    def _drag_start(self, event):
        found = self._hit(event) if event.button == 1 else None
        if not found:
            return
        what, artist = found
        ax = self.fig.axes[0]
        if what == "mark":
            key, bracket = artist._mark
            self._drag = (what, (key, bracket, self.opts.sig_moves.get(key, (0.0, 0.0))),
                          (event.x, event.y))
            return
        box = artist.get_window_extent()
        inv = ax.transAxes.inverted()
        corner = (box.x0, box.y0) if what == "legend" else \
            ax.transAxes.transform(artist.get_position())
        self._drag = (what, inv.transform(corner), inv.transform((event.x, event.y)))

    def _drag_move(self, event):
        if event.x is None:
            return
        if not self._drag:                          # a hand shows what can be moved
            self.canvas.setCursor(Qt.OpenHandCursor if self._hit(event) else Qt.ArrowCursor)
            return
        what, corner, start = self._drag
        if what == "mark":
            key, bracket, (dx, dy) = corner
            k = 72 / self.fig.dpi                   # pixels to points
            # A bracket only slides up and down; its ends must stay on its bars.
            self.opts.sig_moves[key] = (dx if bracket else dx + (event.x - start[0]) * k,
                                        dy + (event.y - start[1]) * k)
            self.btn_sigreset.setEnabled(True)
            self.redraw()
            return
        now = self.fig.axes[0].transAxes.inverted().transform((event.x, event.y))
        x, y = (float(np.clip(v, -0.1, 1.1)) for v in corner + now - start)
        if what == "note":
            self.opts.note_pos = (x, y)
            self.cb_notepos.setCurrentText("dragged")
        else:
            self.opts.legend_xy = (x, y)
        self.redraw()

    def _drag_end(self, _event):
        self._drag = None

    def _reset_marks(self):
        self.opts.sig_moves = {}
        self.btn_sigreset.setEnabled(False)
        self.redraw()

    def _note_preset(self, *_):
        name = self.cb_notepos.currentText()
        if name in F.NOTE_POS:
            self.opts.note_pos = F.NOTE_POS[name]
            self.redraw()

    def _legend_preset(self, *_):
        self.opts.legend_xy = None              # a chosen corner replaces a drag
        self.redraw()

    def export(self, dpi: int, fmt: str = "png"):
        if not self.fig.axes:
            QMessageBox.information(self, APPNAME, "Make a graph first.")
            return
        filt = {"png": "PNG image (*.png)", "svg": "SVG vector (*.svg)",
                "pdf": "PDF vector (*.pdf)"}[fmt]
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", f"figure.{fmt}", filt)
        if not path:
            return
        self.save_figure(path, dpi or 300)
        self.statusBar().showMessage(f"Saved {os.path.basename(path)}")

    def save_figure(self, path: str, dpi: int):
        """Write the figure. A calibration curve gets a fixed page shape, so
        the file does not depend on how the window happened to be sized."""
        old = self.fig.get_size_inches().copy()
        try:
            if self.opts.kind == "calibration":
                self.fig.set_size_inches(6.8, 5.0, forward=False)
                self.redraw()
            with matplotlib.rc_context({"pdf.fonttype": 42}):    # editable text in PDF
                self.fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        finally:
            if self.opts.kind == "calibration":
                self.fig.set_size_inches(old, forward=False)
                self.redraw()

    def copy_figure(self):
        # Drawn afresh, so the copy is sharp whatever the zoom on screen.
        buf = io.BytesIO()
        self.save_figure(buf, 200)
        QGuiApplication.clipboard().setImage(QImage.fromData(buf.getvalue()))
        self.statusBar().showMessage("Figure copied to the clipboard")

    # ------------------------------------------------------------- actions
    def run(self, fn, need, what="data", rows=None):
        gs = self.groups(need, what, rows)
        if gs is None:
            return
        try:
            text = fn(gs)
            if self._rows_skipped:
                text += (f"\nNote: {self._rows_skipped} row(s) had a number in only some of the\n"
                         "selected columns and were left out, so the pairs stay matched.\n")
        except Exception as exc:
            text = f"That analysis could not run:\n\n{type(exc).__name__}: {exc}\n"
        self.results.setPlainText(text)
        self._show_tab(0)

    def one_sample(self):
        gs = self.groups(1, "the sample")
        if gs is None:
            return
        val, ok = QInputDialog.getDouble(self, APPNAME, "Compare the mean with:",
                                         0.0, -1e12, 1e12, 6)
        if ok:
            self.results.setPlainText(A.ttest_one(gs, val))
            self._show_tab(0)

    def two_way(self):
        gs = self.groups(-2, "the levels of factor B", rows="keep")
        if gs is None:
            return
        n, ok = QInputDialog.getInt(
            self, APPNAME, "How many levels does factor A have?\n"
            "(the rows are split into this many equal blocks)", 2, 2, 50)
        if ok:
            self.results.setPlainText(A.anova_two(gs, n))
            self._show_tab(0)

    def dose(self, is_log: bool):
        pairs = self._inhibition_pairs("concentration then response")
        if not pairs:
            return
        done = [A.fit_ic50(gs, is_log) for gs in pairs]
        text = "\n".join(t for t, _ in done)
        self.last_fit = done[0][1] or self.last_fit
        self.results.setPlainText(text)
        self._show_tab(0)

    # ------------------------------------------------------ data actions
    def _selected_names(self) -> list[str]:
        return [self.model.name(c) for c in self.selected_columns()]

    def _all_names(self) -> list[str]:
        return [self.model.name(c) for c in range(self.model.columnCount())]

    def _apply_columns(self, mapping: dict, what: str):
        if not mapping:
            QMessageBox.information(self, APPNAME, "Nothing was produced.")
            return
        self.mark()
        self.model.add_columns(mapping)
        self.statusBar().showMessage(
            f"{what}: added {len(mapping)} column(s). Your raw data is unchanged.")

    def do_replicates(self):
        sel = self._selected_names()
        if not sel:
            QMessageBox.information(self, APPNAME, "Select the columns holding the replicates first.")
            return
        dlg = D.ReplicateDialog(self._all_names(), sel, self)
        if not dlg.exec():
            return
        v = dlg.values()
        if not v["wanted"]:
            return
        frame = self.model.df
        try:
            if v["how"] == "columns":
                cols = T.average_across_columns(frame, sel, v["every"], v["wanted"])
            elif v["how"] == "rows":
                cols = T.average_down_rows(frame, sel, v["every"], v["wanted"])
            else:
                cols, _ = T.average_by_label(frame, v["label_col"],
                                             [c for c in sel if c != v["label_col"]],
                                             v["wanted"])
        except Exception as exc:
            QMessageBox.warning(self, APPNAME, f"Could not average those:\n{exc}")
            return
        self._apply_columns(cols, "Replicate averages")

    def do_control(self, mode: str):
        sel = self._selected_names()
        if not sel:
            QMessageBox.information(self, APPNAME, "Select the columns to adjust first.")
            return
        dlg = D.ControlDialog(self._all_names(), mode, self)
        if not dlg.exec():
            return
        v = dlg.values()
        frame = self.model.df
        done = [c for c in sel if C.looks_blank_corrected(c)]
        if mode == "blank" and done and QMessageBox.question(
                self, APPNAME, "These columns look blank-corrected already:\n\n"
                + "\n".join(done) + "\n\nSubtract a blank again?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            if mode == "blank":
                cols = T.subtract_blank(frame, sel, v["column"], v["value"])
                what = "Blank subtracted"
            else:
                cols = T.normalise_to_control(frame, sel, v["column"], v["value"],
                                              v["inhibition"])
                what = "Percent inhibition" if v["inhibition"] else "Percent of control"
        except Exception as exc:
            QMessageBox.warning(self, APPNAME, f"Could not do that:\n{exc}")
            return
        self._apply_columns(cols, what)

    def _inhibition_pairs(self, what: str):
        """X and Y for an IC50, catching raw absorbances before they are fitted."""
        pairs = self.xy_pairs(what)
        if not pairs:
            return None
        raw = [p[1][0] for p in pairs if np.nanmax(np.abs(p[1][1])) < 5
               and not re.search(r"%|inhib|percent", p[1][0], re.I)]
        if raw:
            answer = QMessageBox.question(
                self, APPNAME, f"'{raw[0]}' looks like raw absorbance, not percent inhibition. An "
                "IC50 needs percent inhibition.\n\nCalculate percent inhibition first?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
            if answer == QMessageBox.Yes:
                self.do_inhibition()
            if answer != QMessageBox.No:
                return None
        return pairs

    def do_inhibition(self):
        """Percent inhibition for the chosen columns, added beside the data."""
        names = [c for c in self._all_names() if len(self.model.numeric(c))]
        if not names:
            QMessageBox.information(self, APPNAME, "Put the readings in the sheet first.")
            return
        whole = [self.model.name(i.column())
                 for i in self.table.selectionModel().selectedColumns()]
        guess = C.guess_setup(self.model.df)
        raw = lambda cs: [c for c in cs if c in names and "inhibition" not in c.lower()]
        ticked = raw(self.y_cols) or raw(whole) or (raw(guess.y_cols) if guess else [])
        ticked = [c for c in ticked if c != self.x_col]
        dlg = D.InhibitionDialog(self.model.df, names, ticked, self)
        if not dlg.exec():
            return
        cols, said = dlg.compute()
        samples = dlg.samples()
        x = self.x_col or (guess.x_col if guess and guess.x_col not in samples else "")
        before = set(self._all_names())
        self._apply_columns(cols, "Percent inhibition")
        new = [c for c in self._all_names() if c not in before]
        if dlg.ck_y.isChecked():
            self.x_col = x
            self.set_xy(y=new[:len(samples)], mode="replicates" if len(samples) > 1 else None)
        self.results.setPlainText(self._inhibition_report(samples, new, said, x))
        self._show_tab(0)

    def _inhibition_report(self, samples, new, said, x) -> str:
        out = "PERCENT INHIBITION\n" + "-" * 64 + "\n"
        out += "(control - sample) / control x 100\n\n"
        out += f"  control   {said}\n  samples   {', '.join(samples)}\n\n"
        first = self.model.df[x] if x else None
        shown = new[-2:] if len(new) > len(samples) else new[:4]
        head = [x or "row", *(["mean %", "SD"] if len(new) > len(samples) else shown)]
        out += "  " + "".join(f"{h[:20]:<22}" for h in head) + "\n"
        for r in range(len(self.model.df)):
            vals = [str(self.model.df[c].iat[r]) for c in shown]
            if any(vals):
                lead = str(first.iat[r]) if first is not None else str(r + 1)
                nums = [f"{float(v):.2f}" if v else "-" for v in vals]
                out += "  " + "".join(f"{v[:20]:<22}" for v in [lead, *nums]) + "\n"
        if self.has_xy():
            out += (f"\nX is now '{self.x_col}' and Y is the new columns, so you can go "
                    "straight to\n  Graph > XY scatter with fit\n"
                    "  Analyze > IC50 from linear regression, or Dose-response / IC50\n")
        return out

    def do_transform(self):
        sel = self._selected_names()
        if not sel:
            QMessageBox.information(self, APPNAME, "Select the columns to transform first.")
            return
        dlg = D.TransformDialog(list(T.TRANSFORMS), self)
        if not dlg.exec():
            return
        cols = T.transform(self.model.df, sel, dlg.values()["name"])
        self._apply_columns(cols, "Transform")

    def do_standard_curve(self):
        names = self._all_names()
        sel = self.selected_columns()
        dlg = D.StandardCurveDialog(names, self)
        if len(sel) >= 3:
            dlg.cb_x.setCurrentIndex(sel[0])
            dlg.cb_y.setCurrentIndex(sel[1])
            dlg.cb_u.setCurrentIndex(sel[2])
        if not dlg.exec():
            return
        v = dlg.values()
        sx, sy = self.model.numeric_rows(v["x"]), self.model.numeric_rows(v["y"])
        both = np.isfinite(sx) & np.isfinite(sy)      # keep X with its own Y
        gs = [(v["x"], sx[both]), (v["y"], sy[both]),
              (v["unknown"], self.model.numeric(v["unknown"]))]
        try:
            text = A.standard_curve(gs, dilution=v["dilution"],
                                    sample_conc=v["sample_conc"], unit=v["unit"])
        except Exception as exc:
            text = f"That could not be fitted:\n\n{type(exc).__name__}: {exc}\n"
        self.results.setPlainText(text)
        self._last_methods = ("standard curve", "linear interpolation")
        self._show_tab(0)

    def do_ic50_linear(self, is_log: bool):
        pairs = self._inhibition_pairs("concentration then percent inhibition")
        if not pairs:
            return
        done = [A.ic50_linear(gs, x_is_log=is_log) for gs in pairs]
        text, fit = "\n".join(t for t, _ in done), done[0][1]
        if fit:
            self.last_fit = {"popt": None, "logx": fit["logx"], "y": fit["y"]}
        self.results.setPlainText(text)
        self._last_methods = ("IC50", "linear regression on log concentration")
        self._show_tab(0)

    def suggest_test(self):
        cols = self.selected_columns()
        gs = [(self.model.name(c), self.model.numeric(c)) for c in cols]
        skipped = {}
        for c in cols:
            total = sum(1 for v in self.model.df.iloc[:, c] if str(v).strip())
            skipped[self.model.name(c)] = total - len(self.model.numeric(c))
        gs = [(n, x) for n, x in gs if len(x)]
        paired = None
        if len(gs) == 2:
            box = QMessageBox(self)
            box.setWindowTitle(APPNAME)
            box.setText("Are these two columns independent groups, or paired?")
            box.setInformativeText(
                "Independent: different animals or different samples.\n"
                "Paired: the same subject measured twice, such as before and after.\n\n"
                "No software can tell these apart, and it changes the test.")
            ind = box.addButton("Independent", QMessageBox.AcceptRole)
            pai = box.addButton("Paired", QMessageBox.AcceptRole)
            box.addButton("Not sure", QMessageBox.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            paired = True if clicked is pai else (False if clicked is ind else None)
        self.results.setPlainText(advise(gs, paired=paired, skipped=skipped))
        self._show_tab(0)

    def copy_methods(self):
        text = self.results.toPlainText()
        if not text.strip():
            QMessageBox.information(self, APPNAME, "Run an analysis first.")
            return
        import scipy
        import pingouin
        from . import __version__
        head = text.split("\n", 1)[0].strip().lower()
        sentence = A.methods_sentence(head, text, __version__,
                                      scipy.__version__, pingouin.__version__)
        QGuiApplication.clipboard().setText(sentence)
        self.results.setPlainText(
            text + "\n\n" + "=" * 64 + "\nMETHODS SENTENCE  (copied to the clipboard)\n"
            + "=" * 64 + "\n" + sentence + "\n")

    def _clear_figure(self):
        """A new sheet must not sit beside a calibration of the old one."""
        if self.opts.kind == "calibration":
            self._leave_calibration()
            self.opts.kind = "bar"
            self._show_kind("bar")
            self._series, self._series_names = [], []
            self.fig.clear()
            self.canvas.draw_idle()

    def new_sheet(self):
        self.mark()
        self._clear_figure()
        self.model.restore(SheetModel().df)
        self._series, self._series_names, self.last_fit = [], [], None

    def load_table(self, frame, message: str = ""):
        """Put an imported table on this page."""
        self._clear_figure()
        self.model.load_frame(frame)
        self._series, self._series_names, self._xy = [], [], None
        self.x_col, self.y_cols, self.y_mode = "", [], "replicates"
        self._logx_choice = None
        self._sync_xy_bar()
        self.statusBar().showMessage(message)

    def is_blank(self) -> bool:
        return not any(str(v).strip() for v in self.model.df.to_numpy().ravel())

    def save_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save data", "data.csv", "CSV (*.csv)")
        if path:
            self.model.df.to_csv(path, index=False)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")

    def save_results(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save results", "results.txt", "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.results.toPlainText())

    def paste(self):
        text = QGuiApplication.clipboard().text()
        if not text:
            return
        idx = self.table.currentIndex()
        self.mark()
        self.model.paste(text, max(0, idx.row()), max(0, idx.column()))

    def copy_cols(self):
        cols = self.selected_columns()
        if cols:
            QGuiApplication.clipboard().setText(self.model.to_text(cols))
            self.statusBar().showMessage(f"Copied {len(cols)} column(s)")

    def rename_column(self, section: int):
        if section < 0:
            return
        name, ok = QInputDialog.getText(self, APPNAME, "Column name:",
                                        text=self.model.name(section))
        if ok:
            self.mark()
            self._rename(section, name)

    def _rename(self, section: int, name: str):
        """Rename a column, and keep an open calibration pointing at it."""
        old, setup = self.model.name(section), self.cal_panel.setup
        self.model.blockSignals(True)
        self.model.setHeaderData(section, Qt.Horizontal, name)
        self.model.blockSignals(False)
        new = self.model.name(section)
        self.x_col = new if self.x_col == old else self.x_col
        self.y_cols = [new if c == old else c for c in self.y_cols]
        if setup is not None:
            setup.x_col = new if setup.x_col == old else setup.x_col
            setup.y_cols = [new if c == old else c for c in setup.y_cols]
        self.model.headerDataChanged.emit(Qt.Horizontal, section, section)

    def load_example(self):
        data = {
            "Control": [12.1, 13.4, 11.8, 12.9, 13.1, 12.5],
            "Low dose": [15.2, 14.8, 16.1, 15.5, 14.9, 15.8],
            "High dose": [18.4, 19.1, 17.8, 18.9, 18.2, 18.6],
            "Vehicle": [13.9, 14.2, 13.1, 14.6, 13.5, 14.0],
            "Conc (M)": [1e-8, 3.16e-8, 1e-7, 3.16e-7, 1e-6, 3.16e-6],
            "% inhibition": [3.2, 7.9, 18.4, 39.6, 62.1, 81.3],
        }
        self._clear_figure()
        self.model.load_frame(pd.DataFrame(data))
        self.table.selectionModel().clearSelection()
        self.results.setPlainText(
            "Example data loaded.\n" + "-" * 64 + "\n"
            "Columns A-D are four treatment groups.\n"
            "  Click the 'Control' header, then Ctrl+click the other three.\n"
            "  Analyze > One-way ANOVA with Tukey\n"
            "  Graph > Bar with error bars\n\n"
            "Columns E-F are a dose-response curve.\n"
            "  Select 'Conc (M)' then Ctrl+click '% inhibition'.\n"
            "  Analyze > Dose-response / IC50\n"
            "  Graph > Dose-response curve\n")

    def show_help(self):
        self.results.setPlainText(
            f"{APPNAME}\n" + "-" * 64 + "\n"
            "Statistics and graphing for laboratory data.\n\n"
            "PAGES\n"
            "  Each tab at the bottom is a page with its own sheet, results,\n"
            "  graph and code. + adds one, the - on a tab minimizes it and x\n"
            "  closes it. File > Save project keeps all of them in one file.\n"
            "  Ctrl+wheel zooms whatever the mouse is over.\n\n"
            "HOW TO USE\n"
            "  1. Put each group or variable in its own column.\n"
            "     Type into cells, paste from Excel with Ctrl+V,\n"
            "     or File > Open data file for CSV and Excel.\n"
            "  2. Click a column header to select it; Ctrl+click adds more.\n"
            "     The order you click is the order used, so pick X before Y.\n"
            "  3. Choose something from the Analyze or Graph menu.\n\n"
            "X AND Y\n"
            "  The X axis and Y axis boxes above the sheet say which column is\n"
            "  which. Tick every replicate under Y. Or right-click a header.\n"
            "  Data > Percent inhibition works from raw readings.\n\n"
            "THE FIGURE TAB\n"
            "  Every series has its own colour button. The palettes are\n"
            "  colourblind safe by default. 'Blend first to last' fades the\n"
            "  colours across a graded series such as a dose range.\n"
            "  Export PNG at 300 or 600 dpi, or SVG and PDF for Illustrator.\n\n"
            "ASTERISKS\n"
            "  Make a bar, box, violin or column scatter graph, then use\n"
            "  Asterisks (significance) in the panel beside it.\n\n"
            "THE PYTHON TAB\n"
            "  Templates holds ready-made code for every test, with your column\n"
            "  names filled in. Press F5 to run it. After you edit the sheet or\n"
            "  import another file, F5 uses the new data.\n"
            "  The sheet is there as a pandas DataFrame called df, so you can\n"
            "  keep going in code whenever the menus run out.\n\n"
            "WHERE THE NUMBERS COME FROM\n"
            "  Every test is computed by scipy, statsmodels, pingouin or\n"
            "  scikit-posthocs. Nothing statistical is hand-written here.\n\n"
            "File > Load example data is the quickest way to see it work.\n")

    # ------------------------------------------------- saving and restoring
    # state() is everything needed to rebuild the page. It is plain JSON, so a
    # project file can be read without this program.
    _WIDGETS = {"title": "ed_title", "xlabel": "ed_x", "ylabel": "ed_y", "error": "cb_err",
                "style": "cb_style", "annotation": "ed_note", "legend": "ck_legend",
                "legend_pos": "cb_legpos", "show_points": "ck_points",
                "dot_color": "cb_dots", "point_size": "sp_dot", "error_column": "cb_errcol",
                "show_values": "ck_values", "grid": "ck_grid", "font_size": "sp_font",
                "alpha": "sp_alpha", "bar_width": "sp_width", "bins": "sp_bins",
                "y_min": "ed_ymin", "y_max": "ed_ymax", "note": "ck_note", "log_x": "ck_logx",
                "sig": "cb_sig", "sig_data": "cb_sigdata", "sig_text": "cb_sigtext",
                "sig_brackets": "ck_sigbr", "sig_ns": "ck_signs", "sig_key": "ck_sigkey"}

    def state(self) -> dict:
        cells = [[str(v) for v in row] for row in self.model.df.to_numpy()]
        rows = len(cells)
        while cells and not any(v.strip() for v in cells[-1]):
            cells.pop()
        fit = self.last_fit
        st = {
            "name": self.name,
            "columns": [str(c) for c in self.model.df.columns], "rows": rows, "cells": cells,
            "x_col": self.x_col, "y_cols": list(self.y_cols), "y_mode": self.y_mode,
            "log_x": self._logx_choice,
            "results": self.results.toPlainText(), "code": self.console.editor.toPlainText(),
            "figure": {
                "options": asdict(self.opts), "auto_labels": self._auto_labels,
                "series": [[n, list(map(float, v))] for n, v in self._series],
                "series_names": list(self._series_names), "xy": self._xy,
                "fit": fit and {k: None if fit.get(k) is None else list(map(float, fit[k]))
                                for k in ("popt", "logx", "y")},
                "calibration": self.cal_panel.state() if self._cal else None,
                "cal_labels": {str(k): v for k, v in self._cal_labels.items()},
                "cal_colors": self._cal_colors, "plain_colors": self._plain_colors},
            "view": {"tab": self.tabs.currentIndex(), "sheet_zoom": self.zoom_sheet.value(),
                     "right_zoom": dict(self._right_zoom),
                     "right_minimized": self.right_minimized()},
        }
        return st

    def _key(self) -> str:
        """The page's content as text. Zoom and open tab are not content."""
        st = self.state()
        st.pop("view")
        return json.dumps(st, sort_keys=True)

    def changed(self) -> bool:
        return self._key() != self._baseline

    def mark_saved(self):
        self._baseline = self._key()

    def restore_state(self, st: dict):
        self.name = st.get("name", self.name)
        cols = st["columns"]
        blank = [[""] * len(cols)] * max(0, st.get("rows", 0) - len(st["cells"]))
        self.model.restore(pd.DataFrame(st["cells"] + blank, columns=cols, dtype=object))
        self.x_col, self.y_cols = st.get("x_col", ""), list(st.get("y_cols", []))
        self.y_mode = st.get("y_mode", "replicates")
        self._logx_choice = st.get("log_x")
        self._sync_xy_bar()
        self.results.setPlainText(st.get("results", ""))
        self.console.editor.setPlainText(st.get("code", ""))

        fg = st.get("figure", {})
        known = {f.name for f in fields(F.FigureOptions)}
        opts = {k: v for k, v in fg.get("options", {}).items() if k in known}
        for k in ("note_pos", "legend_xy"):
            opts[k] = tuple(opts[k]) if opts.get(k) else None
        self.opts = F.FigureOptions(**opts)
        self._auto_labels = fg.get("auto_labels", True)
        self._series = [(n, np.array(v, float)) for n, v in fg.get("series", [])]
        self._series_names = list(fg.get("series_names", []))
        self._xy = fg.get("xy")
        fit = fg.get("fit")
        self.last_fit = fit and {k: None if v is None else np.array(v, float)
                                 for k, v in fit.items()}
        self._cal_labels = {int(k): v for k, v in fg.get("cal_labels", {}).items()}
        self._cal_colors = fg.get("cal_colors") or list(F.CALIBRATION_COLORS)
        self._plain_colors = fg.get("plain_colors")
        self._options_to_widgets()
        cal = fg.get("calibration")
        self.cal_panel.setVisible(bool(cal)); self.cal_note.setVisible(bool(cal))
        if cal:
            self.cal_panel.restore(cal, self.model.df)
            self._cal_update()
        else:
            self._sync_series_rows(len(self._series_names))
            self.redraw()

        v = st.get("view", {})
        for key, i in (("results", 0), ("figure", 1), ("python", 2)):
            self.tabs.setCurrentIndex(i)
            self.zoom_right.set_value(v.get("right_zoom", {}).get(key, 100))
        self.zoom_sheet.set_value(v.get("sheet_zoom", 100))
        self.tabs.setCurrentIndex(v.get("tab", 0))
        self._active_pane = "sheet"
        if v.get("right_minimized"):
            self.minimize_right()

    def _options_to_widgets(self):
        """Show self.opts in the controls without triggering a redraw each."""
        self._fill_controls(self.opts.sig_control)
        self._show_kind(self.opts.kind)
        for field, name in self._WIDGETS.items():
            w, value = getattr(self, name), getattr(self.opts, field)
            w.blockSignals(True)
            if isinstance(w, QLineEdit):
                w.setText("" if value is None else str(value))
            elif isinstance(w, QComboBox):
                w.setCurrentText(value)
            elif isinstance(w, QCheckBox):
                w.setChecked(value)
            elif isinstance(w, QSpinBox):
                w.setValue(int(value))
            else:
                w.setValue(value)
            w.blockSignals(False)
        self._sync_sig()
        pos = next((k for k, v in F.NOTE_POS.items() if v == self.opts.note_pos), "dragged")
        self.cb_notepos.setCurrentText(pos)
