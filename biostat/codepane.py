"""A Python script editor inside the app.

The one-line prompt was not enough to actually analyse anything, so this is a
real editor: write a script, press F5, see the output. The sheet is already
loaded as a DataFrame, and matplotlib figures can be pushed straight into the
Figure tab.
"""
from __future__ import annotations

import io
import re
import sys
import traceback

import numpy as np
import pandas as pd
from PySide6.QtCore import QRegularExpression, Qt
from PySide6.QtGui import (QColor, QFont, QKeySequence, QShortcut,
                           QSyntaxHighlighter, QTextCharFormat, QTextCursor)
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QSplitter, QToolButton,
                               QVBoxLayout, QWidget)

from . import templates as TP

STARTER = '''# Your sheet is already here:
#   df    = the numbers on this page      raw   = the page exactly as typed
#   pages = every page, pages["Page 2"]   selected = the headers you have clicked
#
# Pick an analysis from Templates or a graph from Graphs, then press F5.
# Edit the sheet or import another file and press F5 again: it uses the new data.

print(raw.head(10).to_string())
print(df.describe().round(3).to_string())
'''

KEYWORDS = """and as assert async await break class continue def del elif else
except finally for from global if import in is lambda nonlocal not or pass
raise return try while with yield True False None""".split()


class PyHighlighter(QSyntaxHighlighter):
    """Just enough colouring to make a script readable."""

    def __init__(self, doc):
        super().__init__(doc)
        def fmt(color, bold=False, italic=False):
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            if bold:
                f.setFontWeight(QFont.Bold)
            f.setFontItalic(italic)
            return f
        self.rules = [
            (QRegularExpression(r"\b(" + "|".join(KEYWORDS) + r")\b"),
             fmt("#0033B3", bold=True)),
            (QRegularExpression(r"\b[0-9]+\.?[0-9]*([eE][-+]?[0-9]+)?\b"),
             fmt("#1750EB")),
            (QRegularExpression(r"\bdef\s+(\w+)"), fmt("#00627A", bold=True)),
            (QRegularExpression(r"'[^'\\]*(\\.[^'\\]*)*'"), fmt("#067D17")),
            (QRegularExpression(r'"[^"\\]*(\\.[^"\\]*)*"'), fmt("#067D17")),
        ]
        self.comment = fmt("#8C8C8C", italic=True)

    def highlightBlock(self, text):
        for pattern, f in self.rules:
            it = pattern.globalMatch(text)
            while it.hasNext():
                m = it.next()
                self.setFormat(m.capturedStart(), m.capturedLength(), f)
        # A comment starts at the first # outside quotes, so "#0072B2" is not one.
        quote = ""
        for i, ch in enumerate(text):
            if quote:
                quote = "" if ch == quote and text[i - 1] != "\\" else quote
            elif ch in "'\"":
                quote = ch
            elif ch == "#":
                self.setFormat(i, len(text) - i, self.comment)
                break


class CodeEditor(QPlainTextEdit):
    """Plain editor with tab-as-spaces and auto-indent."""

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Tab:
            self.insertPlainText("    ")
            return
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            cursor = self.textCursor()
            line = cursor.block().text()
            indent = re.match(r"[ \t]*", line).group(0)
            if line.rstrip().endswith(":"):
                indent += "    "
            super().keyPressEvent(ev)
            self.insertPlainText(indent)
            return
        super().keyPressEvent(ev)


class CodePane(QWidget):
    def __init__(self, namespace_provider, on_figure=None, parent=None,
                 context=None, on_import=None, on_table=None):
        super().__init__(parent)
        self._context = context or (lambda: None)   # the sheet's columns, when asked
        self._inserted = STARTER                    # last text we put in ourselves
        self._ns_provider = namespace_provider
        self._on_figure = on_figure
        self._made: set = set()            # names the latest run set
        self._persistent: dict = {}        # names the script defines, kept between runs

        mono = QFont("Consolas", 10)
        mono.setStyleHint(QFont.Monospace)

        self.editor = CodeEditor()
        self.editor.setFont(mono)
        self.editor.setPlainText(STARTER)
        self.editor.setTabStopDistance(32)
        self.highlighter = PyHighlighter(self.editor.document())

        self.out = QPlainTextEdit(readOnly=True)
        self.out.setFont(mono)
        self.out.setPlaceholderText("Output appears here.")

        # First row: where the code and the data come from.
        top = QHBoxLayout()
        self.btn_templates = QToolButton()
        self.btn_templates.setText("Templates")
        self.btn_templates.setToolTip("Ready-made code for every test, using your columns")
        self.btn_templates.setPopupMode(QToolButton.InstantPopup)
        self.btn_templates.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.btn_graphs = QToolButton()
        self.btn_graphs.setText("Graphs")
        self.btn_graphs.setToolTip("Graph code for matplotlib, seaborn and plotly.\n"
                                   "Click column headers first to choose what it draws.")
        self.btn_graphs.setPopupMode(QToolButton.InstantPopup)
        for button, wanted in ((self.btn_templates, False), (self.btn_graphs, True)):
            menu = QMenu(button)
            for group, items in TP.grouped().items():
                if (group in TP.GRAPH_GROUPS) != wanted:
                    continue
                sub = menu.addMenu(group)
                for title, code in items:
                    sub.addAction(title, lambda c=code: self.use_template(c))
            button.setMenu(menu)
        self._on_table = on_table
        self.btn_results = QToolButton()
        self.btn_results.setText("Results to sheet")
        self.btn_results.setToolTip("Opens a table your script made as a new page,\n"
                                    "so you can graph it by clicking its headers")
        self.btn_results.setPopupMode(QToolButton.InstantPopup)
        self.btn_results.setMenu(QMenu(self.btn_results))
        self.btn_results.menu().aboutToShow.connect(self._fill_results)
        self.btn_columns = QToolButton()
        self.btn_columns.setText("Insert column name")
        self.btn_columns.setToolTip("Puts a column's exact name where the cursor is")
        self.btn_columns.setPopupMode(QToolButton.InstantPopup)
        self.btn_columns.setMenu(QMenu(self.btn_columns))
        self.btn_columns.menu().aboutToShow.connect(self._fill_columns)
        btn_import = QPushButton("Import data...")
        btn_import.setToolTip("Excel, CSV, JSON or Prism, straight into the sheet")
        if on_import:
            btn_import.clicked.connect(lambda *_: on_import())
        for w in (self.btn_templates, self.btn_graphs, btn_import, self.btn_results):
            top.addWidget(w)
        self.linked = QLabel("")
        self.linked.setStyleSheet("color: #2E7D32;")
        top.addStretch(1)

        bar = QHBoxLayout()
        run = QPushButton("Run  (F5)")
        run.clicked.connect(self.run_all)
        runsel = QPushButton("Run selection")
        runsel.setToolTip("Ctrl+Enter")
        runsel.clicked.connect(self.run_selection)
        openb = QPushButton("Open...")
        openb.clicked.connect(self.open_script)
        saveb = QPushButton("Save...")
        saveb.clicked.connect(self.save_script)
        clearb = QPushButton("Clear output")
        clearb.clicked.connect(self.out.clear)
        for b in (run, runsel, self.btn_columns, openb, saveb, clearb):
            bar.addWidget(b)
        bar.addStretch(1)
        self.status = QLabel("")
        info = QHBoxLayout()
        info.addWidget(self.linked)
        info.addStretch(1)
        info.addWidget(self.status)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.editor)
        split.addWidget(self.out)
        split.setSizes([420, 260])

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addLayout(top)
        lay.addLayout(bar)
        lay.addLayout(info)
        lay.addWidget(split, 1)

        QShortcut(QKeySequence("F5"), self, activated=self.run_all)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.run_selection)
        QShortcut(QKeySequence("Ctrl+Enter"), self, activated=self.run_selection)

    # ------------------------------------------------------------------
    def _fill_columns(self):
        menu, ctx = self.btn_columns.menu(), self._context()
        menu.clear()
        for name in ctx["COLUMNS"]:
            menu.addAction(name, lambda n=name: (self.editor.insertPlainText(repr(n)),
                                                 self.editor.setFocus()))

    def tables(self) -> dict:
        """Tables, columns and arrays the latest run made, newest last."""
        return {k: v for k, v in self._persistent.items() if k in self._made
                and not k.startswith("_") and (
            isinstance(v, (pd.DataFrame, pd.Series)) and len(v) or
            isinstance(v, np.ndarray) and v.ndim in (1, 2) and v.size > 1)}

    def _fill_results(self):
        menu, found = self.btn_results.menu(), self.tables()
        menu.clear()
        for name, v in reversed(list(found.items())):
            size = " x ".join(str(n) for n in v.shape)
            menu.addAction(f"{name}   ({size})", lambda n=name, v=v: self._on_table(n, v))
        if not found:
            menu.addAction("Run a script that makes a table first").setEnabled(False)

    def is_untouched(self) -> bool:
        """True while the editor holds only text the app put there."""
        now = self.editor.toPlainText().strip()
        return not now or now in (STARTER.strip(), self._inserted.strip())

    def use_template(self, code: str):
        """Load a template with this sheet's column names filled in."""
        text = TP.fill(code, self._context())
        where = "replace" if self.is_untouched() else self._ask_where()
        if where == "cancel":
            return
        # Typed in as one edit rather than reset, so Ctrl+Z brings old code back.
        cursor = self.editor.textCursor()
        if where == "replace":
            cursor.select(QTextCursor.Document)
            cursor.insertText(text)
            self._inserted = text
        else:
            cursor.movePosition(QTextCursor.End)
            cursor.insertText("\n\n" + text)
        self.editor.setTextCursor(cursor)
        cursor.movePosition(QTextCursor.Start)
        if where == "replace":
            self.editor.setTextCursor(cursor)
        self.editor.setFocus()
        self.status.setText("template ready, press F5")
        self.status.setStyleSheet("color: #555;")

    def _ask_where(self) -> str:
        box = QMessageBox(QMessageBox.Question, "Templates",
                          "You have your own code here. What should the template do?",
                          parent=self)
        rep = box.addButton("Replace it", QMessageBox.AcceptRole)
        add = box.addButton("Add below", QMessageBox.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(add)
        box.setEscapeButton(cancel)
        box.exec()
        return {rep: "replace", add: "add"}.get(box.clickedButton(), "cancel")

    def write(self, text: str):
        self.out.moveCursor(QTextCursor.End)
        self.out.insertPlainText(text)
        self.out.moveCursor(QTextCursor.End)

    def run_all(self):
        self.run(self.editor.toPlainText())

    def run_selection(self):
        sel = self.editor.textCursor().selectedText().replace("\u2029", "\n")
        self.run(sel or self.editor.toPlainText())

    def run(self, src: str):
        if not src.strip():
            return
        ns = self._ns_provider()
        provided = set(ns)                 # df, fig and so on: always fresh
        ns.update(self._persistent)
        before = dict(ns)
        buf = io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = buf
        failed = False
        try:
            try:                            # a single expression shows its value
                code, single = compile(src, "<script>", "eval"), True
            except SyntaxError:
                code, single = compile(src, "<script>", "exec"), False
            if single:
                value = eval(code, ns)
                if value is not None:
                    print(repr(value))
            else:
                exec(code, ns)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            # SystemExit too: exit() in a script must not close the whole app.
            failed = True
            buf.write(self._explain(exc, src))
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        # Keep whatever the script defined, so the next run can build on it.
        self._made = {k for k, v in ns.items() if k not in before or before[k] is not v}
        # Names the app supplies are left out, or an edited sheet would keep
        # showing up in df as it was on the first run.
        self._persistent = {k: v for k, v in ns.items()
                            if not k.startswith("__") and k not in provided}
        text = buf.getvalue()
        self.write(("" if self.out.toPlainText().endswith("\n") or
                    not self.out.toPlainText() else "\n") + text)
        if not text.strip():
            self.write("(ran with no output)\n")
        made = len(self.tables())
        self.status.setText("error" if failed else "ok")
        self.btn_results.setText(f"Results to sheet ({made})" if made else "Results to sheet")
        self.status.setStyleSheet("color: #B00020;" if failed else "color: #2E7D32;")

    def _explain(self, exc, src: str) -> str:
        """An error in a few lines: where in your script, what, and a hint."""
        lines = src.split("\n")
        if isinstance(exc, SyntaxError):
            rows = [exc.lineno] if exc.lineno else []
        else:
            rows = [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                    if f.filename == "<script>"]
        out = "\nERROR\n"
        for n in rows:
            if 0 < n <= len(lines):
                out += f"  line {n}:  {lines[n - 1].strip()}\n"
        out += "  " + "".join(traceback.format_exception_only(exc)).strip().split("\n")[-1] + "\n"
        if isinstance(exc, KeyError):
            out += ("\nThat name is not in the data. This sheet's columns are:\n  "
                    + "\n  ".join(self._context()["COLUMNS"])
                    + "\nUse 'Insert column name' to get the spelling exactly right.\n")
        elif isinstance(exc, ModuleNotFoundError):
            out += ("\nThat library is not installed. In a command window run:\n"
                    f"  \"{sys.executable}\" -m pip install {exc.name}\n")
        return out

    def open_script(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open script", "",
                                              "Python (*.py);;All files (*)")
        if path:
            with open(path, "r", encoding="utf-8") as fh:
                self.editor.setPlainText(fh.read())

    def save_script(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save script", "analysis.py",
                                              "Python (*.py)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.editor.toPlainText())
