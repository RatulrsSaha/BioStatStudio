"""Small reusable pieces of the window: zoom buttons, page tabs, scrolling figure."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QScrollArea, QSlider, QTabBar, QToolButton,
                               QWidget)

ZOOM_MIN, ZOOM_MAX = 50, 300


def tool(text: str, tip: str, slot, parent=None) -> QToolButton:
    b = QToolButton(parent)
    b.setText(text)
    b.setToolTip(tip)
    b.setAutoRaise(True)
    b.clicked.connect(lambda *_: slot())
    return b


class ZoomControl(QWidget):
    """[-] 100% [+], with an Excel-style slider when there is room."""
    changed = Signal(int)

    def __init__(self, what: str, slider=False, parent=None):
        super().__init__(parent)
        self._value = 100
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(1)
        lay.addWidget(tool("\u2212", f"Zoom {what} out (Ctrl + minus)", lambda: self.step(-1)))
        self.slider = None
        if slider:
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setRange(ZOOM_MIN, ZOOM_MAX)
            self.slider.setValue(100)
            self.slider.setFixedWidth(110)
            self.slider.valueChanged.connect(self.set_value)
            lay.addWidget(self.slider)
        lay.addWidget(tool("+", f"Zoom {what} in (Ctrl + plus)", lambda: self.step(1)))
        self.label = tool("100%", "Back to 100% (Ctrl + 0)", lambda: self.set_value(100))
        self.label.setMinimumWidth(46)
        lay.addWidget(self.label)

    def value(self) -> int:
        return self._value

    def step(self, direction: int):
        self.set_value((round(self._value / 10) + direction) * 10)

    def set_value(self, percent: int, quiet=False):
        percent = int(max(ZOOM_MIN, min(ZOOM_MAX, percent)))
        if percent == self._value:
            return
        self._value = percent
        self.label.setText(f"{percent}%")
        if self.slider is not None:
            self.slider.blockSignals(True)
            self.slider.setValue(percent)
            self.slider.blockSignals(False)
        if not quiet:
            self.changed.emit(percent)


class FigureArea(QScrollArea):
    """Holds the matplotlib canvas and magnifies it.

    At 100% the figure fills the pane. Zooming changes the canvas size and its
    screen resolution together, so text, lines and points all grow in step and
    the figure's size in inches - which is what gets exported - stays the same.
    """

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        self.percent = 100
        self.setWidget(canvas)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignCenter)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setStyleSheet("QScrollArea { background: #E9E9ED; }")

    def set_zoom(self, percent: int):
        self.percent = percent
        fig = self.canvas.figure
        fig._original_dpi = percent             # 100 dpi is this app's 100%
        fig._set_dpi(percent * self.canvas.device_pixel_ratio, forward=False)
        self._fit()
        self.canvas.draw_idle()

    def _fit(self):
        room = self.maximumViewportSize()
        if self.percent > 100:                  # leave space for the scroll bars
            bar = self.verticalScrollBar().sizeHint().width()
            room -= QSize(bar, bar)
        k = self.percent / 100
        self.canvas.resize(max(50, int(room.width() * k)), max(50, int(room.height() * k)))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit()


class PageTabs(QTabBar):
    """The row of page tabs under the sheet, each with - and x buttons."""
    minimize_clicked = Signal(object)
    close_clicked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setShape(QTabBar.RoundedSouth)
        self.setMovable(True)
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.ElideRight)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.setStyleSheet(
            "QTabBar::tab { background: #E9E9ED; border: 1px solid #CFCFD4; border-top: 0;"
            " padding: 5px 6px 5px 10px; margin-right: 2px; min-width: 60px; max-width: 240px; }"
            "QTabBar::tab:selected { background: #FFFFFF; color: #0B5CAD;"
            " border-bottom: 2px solid #0B5CAD; }")

    def add_page(self, page, name: str) -> int:
        i = self.addTab(name)
        self.setTabData(i, page)
        self.setTabToolTip(i, f"{name}\nDouble-click to rename, right-click for more")
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        for text, tip, sig in (("\u2212", "Minimize this page", self.minimize_clicked),
                               ("\u00d7", "Close this page", self.close_clicked)):
            b = tool(text, tip, lambda s=sig: s.emit(page))
            b.setFixedSize(18, 18)
            lay.addWidget(b)
        self.setTabButton(i, QTabBar.RightSide, box)
        return i

    def index_of(self, page) -> int:
        return next((i for i in range(self.count()) if self.tabData(i) is page), -1)

    def pages(self) -> list:
        return [self.tabData(i) for i in range(self.count())]
