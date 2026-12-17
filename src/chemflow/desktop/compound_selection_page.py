"""Compound Prioritization: load a compound file, filter (stage 1), score (stage 2), pick, inspect.

Workflow on one page
--------------------
1. **Load** an SDF / CSV / TSV / SMI / Parquet file. Every property is read; ADMET predictions
   (LogD, kinetic / thermodynamic LogS from the bundled physchem models) can be added by ticking
   the ones you want.
2. **Stage 1 - hard constraints ("sweet spot")**: min / max per property. Compounds outside any
   active range are removed.
3. **Stage 2 - MPO**: pick properties, say whether higher / lower / a target window is better,
   and set a weight for each. Each property becomes a 0..1 desirability; the MPO is their
   weighted average (see :mod:`chemflow.selection.engine`).
4. **Map & table**: Butina clusters + t-SNE; click a point or a table row to see the structure,
   and open the pose (plus receptor) in the live PyMOL session.
5. **Selection result**: top N by MPO, optionally one-per-cluster for diversity; export CSV / SDF
   or send to PyMOL.

All the maths lives in :mod:`chemflow.selection.engine` (no Qt, unit-tested); this file is the UI.
"""

from __future__ import annotations

import math
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QSizePolicy,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from chemflow.desktop.widgets.forms import (
    Card,
    NoScrollComboBox,
    NoScrollDoubleSpinBox,
    NoScrollSpinBox,
    PageHeader,
    PathField,
    action_button,
    field,
)
from chemflow.desktop.widgets.molecule_sketcher import MoleculePreview
from chemflow.selection import engine

MAX_TABLE_ROWS = 5000
DERIVED = ("MPO", "Rank", "Cluster", "tSNE_x", "tSNE_y")
_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
            "#17becf", "#bcbd22", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
            "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#fd8d3c"]
_STOPS = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]


# --------------------------------------------------------------------------- helpers


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return ""
        if float(value).is_integer() and abs(value) < 1e9:
            return str(int(value))
        return f"{value:.4g}"
    return str(value)


def _cap(text: str, widget: QWidget) -> QWidget:
    """Widget with a small caption above it (keeps rule rows self-explanatory)."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    label = QLabel(text)
    label.setObjectName("Muted")
    lay.addWidget(label)
    lay.addWidget(widget)
    return box


def _ramp(t: float) -> QColor:
    t = min(1.0, max(0.0, t)) * (len(_STOPS) - 1)
    a = int(math.floor(t))
    b = min(a + 1, len(_STOPS) - 1)
    f = t - a
    return QColor(*[round(_STOPS[a][i] + (_STOPS[b][i] - _STOPS[a][i]) * f) for i in range(3)])


def _cluster_color(label: int) -> QColor:
    return QColor.fromHsv((int(label) * 47) % 360, 190, 215)


def _is_property(frame: pd.DataFrame, column: str) -> bool:
    return column not in DERIVED and not column.startswith("d_")


class _SortItem(QTableWidgetItem):
    """Table cell that sorts by number when it holds one (so 10 > 9)."""

    def __init__(self, text: str, key=None):
        super().__init__(text)
        self._key = key

    def __lt__(self, other):  # noqa: D105
        a, b = self._key, getattr(other, "_key", None)
        if a is None or b is None:
            return (a is not None) < (b is not None)   # empty cells sort first (last in desc.)
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class _Worker(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, token: int, fn):
        super().__init__()
        self.token = token
        self.fn = fn

    @Slot()
    def run(self):
        try:
            self.done.emit(self.token, self.fn())
        except Exception as exc:  # shown in the status line, never crashes the app
            traceback.print_exc()
            self.failed.emit(self.token, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- map widget


class ScatterWidget(QWidget):
    """t-SNE map: click selects a compound; stage-1 failures are greyed; picks are ringed."""

    clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(430, 430)
        self.setMouseTracking(True)
        self.xy = np.zeros((0, 2))
        self.colors: list[QColor] = []
        self.ids: list[str] = []
        self.active: np.ndarray | None = None
        self.emphasis: set[int] = set()
        self.selected: int | None = None
        self._screen = np.zeros((0, 2))

    def set_data(self, xy, colors, ids, active=None):
        self.xy, self.colors, self.ids, self.active = np.asarray(xy, float), colors, ids, active
        self.update()

    def set_selected(self, index):
        self.selected = index
        self.update()

    def set_emphasis(self, indices):
        self.emphasis = set(int(i) for i in indices)
        self.update()

    def _project(self, width: float, height: float) -> np.ndarray:
        """Data coordinates -> pixels inside a ``width`` x ``height`` canvas."""
        if len(self.xy) == 0:
            return np.zeros((0, 2))
        m = 16.0
        lo, hi = self.xy.min(axis=0), self.xy.max(axis=0)
        span = np.where(hi - lo == 0, 1.0, hi - lo)
        w, h = width - 2 * m, height - 2 * m
        return np.column_stack([m + (self.xy[:, 0] - lo[0]) / span[0] * w,
                                m + (1 - (self.xy[:, 1] - lo[1]) / span[1]) * h])

    def draw_plot(self, p: QPainter, width: float, height: float, k: float = 1.0) -> np.ndarray:
        """Paint the map onto any painter (screen or file). ``k`` scales the marker sizes."""
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(0, 0, width, height)
        p.fillRect(area, QColor("#fafafa"))
        p.setPen(QPen(QColor("#c8c8c8"), 1))
        p.drawRect(area.adjusted(0.5, 0.5, -0.5, -0.5))
        if len(self.xy) == 0:
            p.setPen(QColor("#777777"))
            p.drawText(area, int(Qt.AlignmentFlag.AlignCenter.value),
                       "Run 'Cluster & map' to draw the compound map")
            return np.zeros((0, 2))
        pts = self._project(width, height)
        n = len(self.xy)
        act = self.active if self.active is not None else np.ones(n, bool)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(170, 170, 170, 70))
        for i in np.nonzero(~act)[0]:                    # filtered-out: faint grey
            p.drawEllipse(QPointF(*pts[i]), 2.4 * k, 2.4 * k)
        for i in np.nonzero(act)[0]:
            c = QColor(self.colors[i]) if i < len(self.colors) else QColor("#888888")
            c.setAlpha(215)
            p.setBrush(c)
            p.drawEllipse(QPointF(*pts[i]), 3.6 * k, 3.6 * k)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#111111"), 1.6 * k))
        for i in self.emphasis:
            if 0 <= i < n:
                p.drawEllipse(QPointF(*pts[i]), 6.2 * k, 6.2 * k)
        if self.selected is not None and 0 <= self.selected < n:
            p.setPen(QPen(QColor("#d62728"), 2.6 * k))
            p.drawEllipse(QPointF(*pts[self.selected]), 9 * k, 9 * k)
        return pts

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        self._screen = self.draw_plot(p, self.width(), self.height())

    def save_figure(self, path, *, legend=None, caption: str = "", title: str = "",
                    width: int = 1100, height: int = 850, scale: int = 2) -> None:
        """Write the map to PNG / JPG (raster, ``scale`` x) or SVG (vector), with the cluster
        legend and a caption underneath - at a fixed size, not the on-screen one."""
        legend = list(legend or [])
        per_row = max(1, int((width - 24) // 150))
        rows = (len(legend) + per_row - 1) // per_row
        head = 30 if title else 0
        foot = 14 + rows * 20 + (34 if caption else 10)
        total = height + head + foot
        left = int(Qt.AlignmentFlag.AlignLeft.value) | int(Qt.AlignmentFlag.AlignVCenter.value)

        def paint(p: QPainter) -> None:
            p.fillRect(QRectF(0, 0, width, total), QColor("#ffffff"))
            if title:
                font = p.font()
                font.setBold(True)
                font.setPointSizeF(max(9.0, font.pointSizeF() + 2))
                p.setFont(font)
                p.setPen(QColor("#111111"))
                p.drawText(QRectF(12, 4, width - 24, head - 6), left, title)
                font.setBold(False)
                font.setPointSizeF(max(7.0, font.pointSizeF() - 2))
                p.setFont(font)
            p.save()
            p.translate(0, head)
            self.draw_plot(p, width, height, k=1.35)
            p.restore()
            y = head + height + 12
            for k, (label, color) in enumerate(legend):
                x = 12 + (k % per_row) * 150
                row_y = y + (k // per_row) * 20
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color))
                p.drawEllipse(QRectF(x, row_y + 4, 9, 9))
                p.setPen(QColor("#222222"))
                p.drawText(QRectF(x + 14, row_y, 134, 16), left, str(label))
            if caption:
                p.setPen(QColor("#555555"))
                p.drawText(QRectF(12, y + rows * 20 + 2, width - 24, 30),
                           int(Qt.AlignmentFlag.AlignLeft.value)
                           | int(Qt.TextFlag.TextWordWrap.value), caption)

        if str(path).lower().endswith(".svg"):
            from PySide6.QtSvg import QSvgGenerator

            gen = QSvgGenerator()
            gen.setFileName(str(path))
            gen.setSize(QSize(width, total))
            gen.setViewBox(QRectF(0, 0, width, total))
            gen.setTitle(title or "ChemFlow compound map")
            p = QPainter(gen)
            paint(p)
            p.end()
            return
        image = QImage(width * scale, total * scale, QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(scale)
        p = QPainter(image)
        paint(p)
        p.end()
        if not image.save(str(path)):
            raise OSError(f"could not write {path}")

    def _nearest(self, pos):
        if len(self._screen) == 0:
            return None
        d = np.hypot(self._screen[:, 0] - pos.x(), self._screen[:, 1] - pos.y())
        if self.active is not None and self.active.any():       # prefer visible points
            d = np.where(self.active, d, d + 1e6)
        i = int(np.argmin(d))
        return i if d[i] <= 10 else None

    def mouseMoveEvent(self, event):  # noqa: N802
        i = self._nearest(event.position())
        if i is None:
            self.unsetCursor()
            QToolTip.hideText()
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            QToolTip.showText(event.globalPosition().toPoint(), self.ids[i], self)

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            i = self._nearest(event.position())
            if i is not None:
                self.clicked.emit(i)


class _StructurePreview(MoleculePreview):
    """MoleculePreview that does not push the layout: the stock widget reports the SVG's own
    720x400 size hint, which made the inspector column as wide as the map."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumSize(210, 215)
        self.setMaximumHeight(300)

    @staticmethod
    def _empty_svg() -> str:
        return """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="230">
<rect width="100%" height="100%" rx="8" fill="#f7fbff"/>
<text x="150" y="118" text-anchor="middle" fill="#8295a8"
 font-family="sans-serif" font-size="13">2D structure</text>
</svg>"""


class RadarWidget(QWidget):
    """Radar plot of per-property desirability (0..1) for one compound."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 215)
        self.labels: list[str] = []
        self.values: list[float] = []

    def set_data(self, labels, values):
        self.labels, self.values = list(labels), [0.0 if v is None or v != v else float(v)
                                                  for v in values]
        self.update()

    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#fafafa"))
        p.setPen(QPen(QColor("#c8c8c8"), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        n = len(self.labels)
        if n < 3:
            p.setPen(QColor("#555555"))
            text = ("Radar plot of the stage-2 scores" if n == 0 else
                    "The radar plot needs at least 3 scored properties")
            p.drawText(self.rect().adjusted(14, 0, -14, 0),
                       int(Qt.AlignmentFlag.AlignCenter.value) | int(Qt.TextFlag.TextWordWrap.value),
                       text)
            return
        cx, cy = self.width() / 2, self.height() / 2
        radius = max(40.0, min(self.width(), self.height()) / 2 - 58)
        angles = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]

        def point(i, frac):
            return QPointF(cx + radius * frac * math.cos(angles[i]),
                           cy + radius * frac * math.sin(angles[i]))

        p.setBrush(Qt.BrushStyle.NoBrush)
        for frac in (0.25, 0.5, 0.75, 1.0):
            p.setPen(QPen(QColor("#d4d4d4" if frac < 1 else "#aaaaaa"), 1))
            p.drawPolygon(QPolygonF([point(i, frac) for i in range(n)]))
        p.setPen(QPen(QColor("#d4d4d4"), 1))
        for i in range(n):
            p.drawLine(QPointF(cx, cy), point(i, 1.0))
        p.setPen(QColor("#777777"))
        p.drawText(QPointF(cx + 3, cy - radius * 0.5 + 12), "0.5")
        p.drawText(QPointF(cx + 3, cy - radius + 12), "1")
        shape = QPolygonF([point(i, min(1.0, max(0.0, v))) for i, v in enumerate(self.values)])
        p.setPen(QPen(QColor("#1f77b4"), 2))
        p.setBrush(QColor(31, 119, 180, 95))
        p.drawPolygon(shape)
        p.setBrush(QColor("#1f77b4"))
        for i, v in enumerate(self.values):
            p.drawEllipse(point(i, min(1.0, max(0.0, v))), 3.5, 3.5)
        p.setPen(QColor("#222222"))
        for i, name in enumerate(self.labels):
            text = name if len(name) <= 16 else name[:15] + "…"
            c = math.cos(angles[i])
            anchor = point(i, 1.0)
            x, y = anchor.x() + 12 * c, anchor.y() + 12 * math.sin(angles[i])
            if c > 0.3:
                rect, align = QRectF(x, y - 9, 110, 18), Qt.AlignmentFlag.AlignLeft
            elif c < -0.3:
                rect, align = QRectF(x - 110, y - 9, 110, 18), Qt.AlignmentFlag.AlignRight
            else:
                rect, align = QRectF(x - 55, y - 9 if math.sin(angles[i]) > 0 else y - 13, 110, 18), \
                    Qt.AlignmentFlag.AlignHCenter
            p.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, text)


# --------------------------------------------------------------------------- rule rows


class _ConstraintRow(QFrame):
    removed = Signal(object)

    def __init__(self, columns, ranges):
        super().__init__()
        self._ranges = ranges
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.enabled = QCheckBox()
        self.enabled.setChecked(True)
        self.prop = NoScrollComboBox()
        self.prop.addItems(columns)
        self.minimum = QLineEdit()
        self.maximum = QLineEdit()
        for edit in (self.minimum, self.maximum):
            edit.setMaximumWidth(120)
        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self.removed.emit(self))
        row.addWidget(_cap("On", self.enabled))
        row.addWidget(_cap("Property", self.prop), 3)
        row.addWidget(_cap("Minimum", self.minimum), 1)
        row.addWidget(_cap("Maximum", self.maximum), 1)
        row.addWidget(remove, 0, Qt.AlignmentFlag.AlignBottom)
        self.prop.currentTextChanged.connect(self._hint)
        self._hint()

    def _hint(self, *_):
        lo, hi = self._ranges.get(self.prop.currentText(), (None, None))
        self.minimum.setPlaceholderText("no min" if lo is None else f"min  (data {lo:.4g})")
        self.maximum.setPlaceholderText("no max" if hi is None else f"max  (data {hi:.4g})")

    def to_constraint(self) -> engine.Constraint:
        def parse(edit, label):
            text = edit.text().strip()
            if not text:
                return None
            try:
                return float(text)
            except ValueError:
                raise ValueError(f"{self.prop.currentText()}: {label} {text!r} is not a number")

        lo, hi = parse(self.minimum, "min"), parse(self.maximum, "max")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"{self.prop.currentText()}: min {lo} is above max {hi}")
        return engine.Constraint(self.prop.currentText(), lo, hi, self.enabled.isChecked())


class _ObjectiveRow(QFrame):
    removed = Signal(object)
    _SHAPES = (("Higher is better", "higher"), ("Lower is better", "lower"),
               ("Target range", "range"))

    def __init__(self, columns, suggest):
        super().__init__()
        self._suggest = suggest
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.enabled = QCheckBox()
        self.enabled.setChecked(True)
        self.prop = NoScrollComboBox()
        self.prop.addItems(columns)
        self.shape = NoScrollComboBox()
        for text, key in self._SHAPES:
            self.shape.addItem(text, key)
        self.edits = {k: QLineEdit() for k in "abcd"}
        tips = {"a": "score 0 at or below this", "b": "score 1 from this value",
                "c": "score 1 up to this value", "d": "score 0 at or above this"}
        for k, edit in self.edits.items():
            edit.setMaximumWidth(86)
            edit.setToolTip(tips[k])
        self.weight = NoScrollDoubleSpinBox()
        self.weight.setRange(0.0, 100.0)
        self.weight.setDecimals(2)
        self.weight.setSingleStep(0.5)
        self.weight.setValue(1.0)
        self.weight.setMaximumWidth(80)
        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self.removed.emit(self))
        row.addWidget(_cap("On", self.enabled))
        row.addWidget(_cap("Property", self.prop), 3)
        row.addWidget(_cap("Direction", self.shape), 2)
        captions = {"a": "0 at ≤ (a)", "b": "1 from (b)", "c": "1 until (c)", "d": "0 at ≥ (d)"}
        for k in "abcd":
            row.addWidget(_cap(captions[k], self.edits[k]))
        row.addWidget(_cap("Weight", self.weight))
        row.addWidget(remove, 0, Qt.AlignmentFlag.AlignBottom)
        self.prop.currentTextChanged.connect(self._autofill)
        self.shape.currentIndexChanged.connect(self._autofill)
        self._autofill()

    def key(self) -> str:
        return self.shape.currentData()

    def _autofill(self, *_):
        """Suggest sensible points from the data (10th / 90th percentile) and grey unused ones."""
        key = self.key()
        values = self._suggest(self.prop.currentText(), key)
        for k, edit in self.edits.items():
            used = {"higher": "ab", "lower": "cd", "range": "abcd"}[key]
            edit.setEnabled(k in used)
            edit.setText(values.get(k, "") if k in used else "")

    def to_objective(self) -> engine.Objective:
        key = self.key()

        def num(k):
            text = self.edits[k].text().strip()
            try:
                return float(text)
            except ValueError:
                raise ValueError(f"{self.prop.currentText()}: '{k}' needs a number (got {text!r})")

        col, w = self.prop.currentText(), self.weight.value()
        if key == "higher":
            obj = engine.Objective.higher(col, num("a"), num("b"), w)
        elif key == "lower":
            obj = engine.Objective.lower(col, num("c"), num("d"), w)
        else:
            obj = engine.Objective.window(col, num("a"), num("b"), num("c"), num("d"), w)
        obj.enabled = self.enabled.isChecked()
        obj.validate()
        return obj


# --------------------------------------------------------------------------- the page


class CompoundSelectionPage(QWidget):
    def __init__(self, console=None, parent=None):
        super().__init__(parent)
        self.console = console
        self.df: pd.DataFrame | None = None
        self.pass_mask: np.ndarray | None = None          # stage 1 survivors (None = not run)
        self.objectives_used: list[engine.Objective] = []
        self.constraints_used: list[engine.Constraint] = []
        self.selection: pd.DataFrame | None = None
        self.extra_columns: list[str] = []
        self.hidden_columns: set[str] = set()      # columns hidden from the tables
        self.result_columns: list[str] = []        # extra columns chosen for the result table
        self.selection_key = "MPO"
        self.selected: int | None = None
        self.file_cols: set[str] = set()           # columns that came from the file itself
        self.isolate: int | None = None            # cluster isolated from the legend
        self.cluster_top: list[int] = []           # coloured clusters, largest first
        self._chips: dict[int, QPushButton] = {}
        self._tokens = 0
        self._pending: dict[int, tuple] = {}
        self._threads: dict[int, tuple] = {}
        self._busy = False
        self._pose_dir: Path | None = None
        self.con_rows: list[_ConstraintRow] = []
        self.obj_rows: list[_ObjectiveRow] = []

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(34, 28, 34, 34)
        layout.setSpacing(18)
        layout.addWidget(PageHeader(
            "Compound prioritization", "Prioritize compounds",
            "Load a compound file, remove compounds outside your sweet spot (stage 1), rank the rest "
            "with a weighted multi-parameter score (stage 2), inspect them on a map, and export "
            "the final selection."))
        self.status = QLabel("Load a compound file to begin.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        top = QHBoxLayout()
        top.setSpacing(18)
        top.addWidget(self._load_card(), 2)           # step 1 left, step 2 (predict) right
        top.addWidget(self._predict_card(), 3)
        layout.addLayout(top)
        stages = QHBoxLayout()
        stages.setSpacing(18)
        stages.addWidget(self._stage1_card(), 2)      # stage 1 left, stage 2 right
        stages.addWidget(self._stage2_card(), 3)
        layout.addLayout(stages)
        layout.addWidget(self._workspace_card())
        layout.addWidget(self._workflow_card())
        layout.addWidget(self._result_card())
        layout.addStretch()

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._update_enabled()

    # ------------------------------------------------------------------ cards

    def _load_card(self) -> Card:
        card = Card("1 · Load poses (SDF) and receptor (PDB)",
                    "The SDF supplies the structures, the 3D poses (needed for PyMOL) and every property "
                    "stored in it. CSV / TSV / SMI / Parquet also work if they have a SMILES column. "
                    "The receptor PDB is only used to show the pose in PyMOL.")
        self.input_file = PathField("Pose SDF (or CSV / TSV / SMI / Parquet)")
        self.receptor = PathField("Receptor PDB (optional)")
        self.load_button = action_button("Load")
        self.load_button.clicked.connect(self._load)
        row = QHBoxLayout()
        row.addWidget(field("Poses / compounds", self.input_file), 1)
        row.addWidget(self.load_button, 0, Qt.AlignmentFlag.AlignBottom)   # Load: same row, right
        card.body.addLayout(row)
        card.body.addWidget(field("Receptor PDB", self.receptor))
        self.loaded_label = QLabel("")
        self.loaded_label.setObjectName("Muted")
        self.loaded_label.setWordWrap(True)      # long property lists must wrap, not widen the page
        card.body.addWidget(self.loaded_label)
        return card

    _DESCRIPTORS = (
        ("MW", "MW"), ("cLogP", "cLogP (Crippen)"), ("TPSA", "TPSA"), ("HBD", "H-bond donors"),
        ("HBA", "H-bond acceptors"), ("RotBonds", "Rotatable bonds"), ("Rings", "Rings"),
        ("AromRings", "Aromatic rings"), ("HeavyAtoms", "Heavy atoms"), ("Fsp3", "Fsp3"),
        ("Charge", "Formal charge"), ("StereoCenters", "Stereocentres"), ("QED", "QED"))

    def _predict_card(self) -> Card:
        card = Card("2 · Predict properties",
                    "Tick the properties you want, then calculate. They are added as columns that "
                    "stage 1 can filter on and stage 2 can score. A file property with the same "
                    "name is never overwritten.")
        # ADMET (model predictions)
        self.admet_boxes = {
            "LOGD": QCheckBox("LogD"),
            "SOLUBILITY": QCheckBox("Kinetic LogS"),
            "THERMODYNAMIC_SOLUBILITY": QCheckBox("Thermodynamic LogS"),
        }
        admet = QVBoxLayout()
        title = QLabel("ADMET (bundled models)")
        title.setStyleSheet("font-weight: 600;")
        admet.addWidget(title)
        for box in self.admet_boxes.values():
            admet.addWidget(box)
        self.admet_domain = QCheckBox("Applicability-domain flags")
        admet.addWidget(self.admet_domain)
        self.admet_scope = NoScrollComboBox()
        self.admet_scope.addItem("Predict for all compounds", "all")
        self.admet_scope.addItem("Predict only compounds passing stage 1", "stage1")
        admet.addWidget(self.admet_scope)
        admet.addStretch()
        # structure descriptors
        self.desc_boxes = {}
        grid = QGridLayout()
        grid.setSpacing(4)
        for k, (key, label) in enumerate(self._DESCRIPTORS):
            box = QCheckBox(label)
            box.setChecked(key in ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"))
            self.desc_boxes[key] = box
            grid.addWidget(box, k // 3, k % 3)
        desc = QVBoxLayout()
        title2 = QLabel("Structure properties (calculated from the molecule)")
        title2.setStyleSheet("font-weight: 600;")
        desc.addWidget(title2)
        desc.addLayout(grid)
        pick = QHBoxLayout()
        all_btn, none_btn = QPushButton("Select all"), QPushButton("Select none")
        all_btn.clicked.connect(lambda: [b.setChecked(True) for b in self.desc_boxes.values()])
        none_btn.clicked.connect(lambda: [b.setChecked(False) for b in self.desc_boxes.values()])
        pick.addWidget(all_btn)
        pick.addWidget(none_btn)
        self.strain_box = QCheckBox("Torsion strain (TEU)")
        self.strain_box.setToolTip(
            "Conformational strain of the DOCKED POSE, by the torsion-library "
            "method of Gu et al. (JCIM 2021): a compound that scores well only "
            "by twisting into an impossible conformer is a known docking false "
            "positive.\n"
            "Adds strain_local_kcal and strain_pass: the pose is relaxed with "
            "its heavy atoms held, then freely, and the difference is the "
            "strain. Over ~5 kcal/mol is worth a look (Perola & Charifson 2004 "
            "found 60% of crystal ligands below that).\n"
            "Runs on RDKit alone — nothing to install. Needs a table "
            "loaded from an SDF of poses; a CSV of SMILES has no conformer to "
            "measure.")
        pick.addWidget(self.strain_box)
        self.alerts_box = QCheckBox("PAINS / Brenk alerts")
        self.alerts_box.setToolTip(
            "Substructure alerts, reported in two separate columns because they "
            "mean different things.\n"
            "PAINS (Baell & Holloway) are frequent hitters — substructures that "
            "come up active in assay after assay, often by interference. A match "
            "is a reason to plan a counter-screen, not proof the compound is bad.\n"
            "Brenk (ChemMedChem 2008) is medicinal chemistry you would have to "
            "engineer away later. Brenk_class splits it: 'reactive' (acid halide, "
            "aldehyde, Michael acceptor, epoxide, quinone, thiol ...) threatens "
            "the measurement and is worth removing; 'flag' (aniline, nitro, "
            "catechol, long chain) is a developability note worth keeping at the "
            "hit stage — in catalogue space, removing every Brenk match deletes a "
            "third of the library over anilines alone.\n"
            "Also adds the Bemis-Murcko scaffold. Works from SMILES; no poses "
            "needed.")
        pick.addWidget(self.alerts_box)
        pick.addStretch()
        desc.addLayout(pick)
        desc.addStretch()
        cols = QHBoxLayout()
        cols.setSpacing(30)
        cols.addLayout(admet, 2)
        cols.addLayout(desc, 4)
        card.body.addLayout(cols)
        self.predict_button = action_button("Calculate selected properties")
        self.predict_button.clicked.connect(self._predict_selected)
        card.body.addWidget(self.predict_button)
        return card

    def _stage1_card(self) -> Card:
        card = Card("3 · Stage 1 — hard constraints (sweet spot)",
                    "Every property (from the file and step 2) is listed with its data range. Type a minimum and/or "
                    "maximum for the ones you care about; rows left blank are ignored. A compound "
                    "must satisfy EVERY limit you set. A compound with no value for a limited "
                    "property fails it.")
        self.con_box = QVBoxLayout()
        self.con_box.setContentsMargins(0, 0, 6, 0)
        self.con_box.setSpacing(6)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addLayout(self.con_box)
        holder_layout.addStretch()
        self.con_scroll = QScrollArea()
        self.con_scroll.setWidgetResizable(True)
        self.con_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.con_scroll.setMinimumHeight(150)
        self.con_scroll.setMaximumHeight(340)
        self.con_scroll.setWidget(holder)
        card.body.addWidget(self.con_scroll)
        row = QHBoxLayout()
        add = QPushButton("+ Add another range")
        add.setToolTip("A second range on a property already listed")
        add.clicked.connect(self._add_constraint)
        clear = QPushButton("Clear all limits")
        clear.clicked.connect(self._clear_limits)
        self.apply1_button = action_button("Apply stage 1")
        self.apply1_button.clicked.connect(self._apply_stage1)
        row.addWidget(add)
        row.addWidget(clear)
        row.addStretch()
        row.addWidget(self.apply1_button)
        card.body.addLayout(row)
        self.stage1_label = QLabel("")
        self.stage1_label.setWordWrap(True)
        self.stage1_label.setObjectName("Muted")
        card.body.addWidget(self.stage1_label)
        return card

    def _stage2_card(self) -> Card:
        card = Card("4 · Stage 2 — multi-parameter optimisation (MPO)",
                    "Each property becomes a 0–1 score from four points: 0 at or beyond a / d, 1 "
                    "between b and c, linear between. Higher-is-better uses a, b; lower-is-better "
                    "uses c, d; a target range uses all four. The MPO is the weighted average "
                    "(0–1). Points are pre-filled from the data (10th–90th percentile) — edit them.")
        head = QLabel("")
        head.hide()
        card.body.addWidget(head)
        self.obj_box = QVBoxLayout()
        card.body.addLayout(self.obj_box)
        row = QHBoxLayout()
        add = QPushButton("+ Add property")
        add.clicked.connect(self._add_objective)
        self.apply2_button = action_button("Score (stage 2)")
        self.apply2_button.clicked.connect(self._apply_stage2)
        row.addWidget(add)
        row.addStretch()
        row.addWidget(self.apply2_button)
        card.body.addLayout(row)
        self.stage2_label = QLabel("")
        self.stage2_label.setWordWrap(True)
        self.stage2_label.setObjectName("Muted")
        card.body.addWidget(self.stage2_label)
        return card

    def _workflow_card(self) -> Card:
        """Hit / lead prioritisation: the same YAML workflow the CLI runs.

        The cards above are the interactive route — look at the data, set
        constraints by hand, inspect the map. This card is the reproducible
        one: pick a mode, and the gates, the four-tier budget and the
        diversity rules come from the shipped preset, which you can save as
        YAML, edit, and re-run headless with
        ``chemflow com_sel hit --config …``.
        """
        card = Card("6 · Prioritisation workflow (hit / lead)",
                    "One engine, two presets. Hit selection uses a wide window and buys "
                    "coverage; lead selection tightens the window, drops fragments and "
                    "spends more of the budget where two scores agree. Everything is a "
                    "number in the YAML — save it, edit it, run it again.")

        row = QHBoxLayout()
        self.workflow_mode = NoScrollComboBox()
        self.workflow_mode.addItem("Hit selection", "hit")
        self.workflow_mode.addItem("Lead selection", "lead")
        self.workflow_mode.currentIndexChanged.connect(self._workflow_mode_changed)
        self.workflow_n = NoScrollSpinBox()
        self.workflow_n.setRange(1, 100000)
        self.workflow_n.setValue(200)
        self.workflow_n.setToolTip("How many compounds the budget buys")
        self.workflow_figures = QCheckBox("Write figures")
        self.workflow_figures.setChecked(True)
        self.workflow_figures.setToolTip(
            "Property panels (pool against picks: scores, size, cLogP, strain, "
            "scaffold occupancy) and the chemical-space map with cluster coverage.")
        self.workflow_out = QLineEdit("prioritization")
        self.workflow_out.setToolTip("Folder for the tables, poses, figures and report")
        row.addWidget(field("Mode", self.workflow_mode))
        row.addWidget(field("Compounds", self.workflow_n))
        row.addWidget(field("Output folder", self.workflow_out), 2)
        row.addWidget(self.workflow_figures)
        row.addStretch()
        card.body.addLayout(row)

        self.workflow_summary = QLabel("")
        self.workflow_summary.setWordWrap(True)
        self.workflow_summary.setStyleSheet("color: #64748b;")
        card.body.addWidget(self.workflow_summary)

        buttons = QHBoxLayout()
        load_btn = QPushButton("Load YAML…")
        load_btn.clicked.connect(self._workflow_load_yaml)
        save_btn = QPushButton("Save YAML…")
        save_btn.clicked.connect(self._workflow_save_yaml)
        self.workflow_button = action_button("Run prioritisation")
        self.workflow_button.clicked.connect(self._workflow_run)
        buttons.addWidget(load_btn)
        buttons.addWidget(save_btn)
        buttons.addStretch()
        buttons.addWidget(self.workflow_button)
        card.body.addLayout(buttons)
        self._workflow_config = None          # a loaded YAML, if there is one
        self._workflow_mode_changed()
        return card

    # ------------------------------------------------------- workflow card
    def _workflow_cfg(self) -> dict:
        """Preset (or loaded file) plus whatever the three widgets say."""
        from chemflow.selection.prioritize import config as prioritize_config

        mode = self.workflow_mode.currentData() or "hit"
        base = self._workflow_config or prioritize_config.preset(mode)
        cfg = prioritize_config.load(None, mode=mode, overrides=base) \
            if self._workflow_config else base
        cfg["input"]["poses"] = self.input_file.text()
        cfg["selection"]["n"] = int(self.workflow_n.value())
        cfg["figures"]["enabled"] = bool(self.workflow_figures.isChecked())
        cfg["output"]["dir"] = self.workflow_out.text() or "prioritization"
        return cfg

    def _workflow_mode_changed(self, *_args) -> None:
        try:
            cfg = self._workflow_cfg()
        except Exception as exc:                 # never let a combo break the page
            self.workflow_summary.setText(str(exc))
            return
        gates, sel = cfg["gates"], cfg["selection"]
        if not self._workflow_config:
            self.workflow_n.setValue(int(sel["n"]))
        shares = ", ".join(f"{k} {int(round(v * 100))}%" for k, v in sel["shares"].items())
        self.workflow_summary.setText(
            f"Gates — CNNscore ≥ {gates['min_cnnscore']}, strain ≤ {gates['max_strain']}, "
            f"MW ≤ {gates['max_mw']}, cLogP ≤ {gates['max_clogp']}, "
            f"TPSA ≤ {gates['max_tpsa']}"
            + (f", QED ≥ {gates['min_qed']}" if gates.get("min_qed") else "")
            + f".   Budget — {shares}.   Diversity — Tanimoto ≤ "
            f"{sel['max_similarity']}, at most {sel['max_per_scaffold']} per scaffold.")

    def _workflow_load_yaml(self) -> None:
        from chemflow.selection.prioritize import config as prioritize_config

        path, _filter = QFileDialog.getOpenFileName(
            self, "Open a prioritisation workflow", "", "YAML (*.yaml *.yml)")
        if not path:
            return
        try:
            cfg = prioritize_config.load(path)
        except Exception as exc:
            self._say(f"Could not read {Path(path).name}: {exc}")
            return
        self._workflow_config = cfg
        index = self.workflow_mode.findData(cfg.get("mode", "hit"))
        if index >= 0:
            self.workflow_mode.setCurrentIndex(index)
        self.workflow_n.setValue(int(cfg["selection"]["n"]))
        self.workflow_figures.setChecked(bool(cfg["figures"]["enabled"]))
        self.workflow_out.setText(str(cfg["output"]["dir"]))
        if cfg["input"].get("poses") and not self.input_file.text():
            self.input_file.setText(str(cfg["input"]["poses"]))
        self._workflow_mode_changed()
        self._say(f"Loaded {Path(path).name}")

    def _workflow_save_yaml(self) -> None:
        from chemflow.selection.prioritize import config as prioritize_config

        path, _filter = QFileDialog.getSaveFileName(
            self, "Save the workflow", "com_sel.yaml", "YAML (*.yaml *.yml)")
        if not path:
            return
        try:
            cfg = self._workflow_cfg()
            Path(path).write_text(prioritize_config.to_yaml(cfg, commented=True),
                                  encoding="utf-8")
        except Exception as exc:
            self._say(f"Could not write {Path(path).name}: {exc}")
            return
        mode = cfg["mode"]
        self._say(f"Saved {Path(path).name} — run it with "
                  f"chemflow com_sel {mode} --config {path}")

    def _workflow_run(self) -> None:
        if not self.input_file.text():
            self._say("Choose a compound file first — the workflow reads it from disk.")
            return
        try:
            cfg = self._workflow_cfg()
        except Exception as exc:
            self._say(f"Configuration error: {exc}")
            return

        def work():
            from chemflow.selection.prioritize import run as run_workflow

            lines: list[str] = []
            result = run_workflow(cfg, log=lines.append)
            return result, "\n".join(lines)

        self._async(f"Running {cfg['mode']} selection", work, self._workflow_done)

    def _workflow_done(self, result) -> None:
        outcome, log = result
        outputs = "\n".join(f"{name}: {path}" for name, path in outcome.outputs.items())
        self.workflow_summary.setText(outcome.text.replace("\n", "<br>")
                                      .replace("  ", "&nbsp;&nbsp;"))
        self.result_summary.setText(outcome.text + "\n\n" + outputs)
        self._say(f"{len(outcome.picked):,} compounds selected — written to "
                  f"{outcome.cfg['output']['dir']}")

    def _workspace_card(self) -> Card:
        """Map, table, structure and radar plot in ONE card so they can be read together:

        left  = clustering map (top) over the compound table (bottom, drag the splitter)
        right = 2D structure, MPO score + radar plot, property list, PyMOL button
        """
        card = Card("5 · Review workspace",
                    "Click a map point, a cluster chip or a table row — the inspector on the right "
                    "follows. Clusters use ONLY the Morgan fingerprint (Butina + t-SNE). Faint grey "
                    "= failed stage 1; black ring = in the final selection. Drag the dividers to "
                    "resize.")

        # ---- map controls
        controls = QHBoxLayout()
        self.cluster_cutoff = NoScrollDoubleSpinBox()
        self.cluster_cutoff.setRange(0.05, 0.95)
        self.cluster_cutoff.setSingleStep(0.05)
        self.cluster_cutoff.setValue(0.6)
        self.cluster_cutoff.setToolTip("Tanimoto DISTANCE cutoff: lower = tighter, more clusters")
        self.perplexity = NoScrollSpinBox()
        self.perplexity.setRange(2, 200)
        self.perplexity.setValue(30)
        self.color_by = NoScrollComboBox()
        self.color_by.addItem("Cluster")
        self.color_by.currentTextChanged.connect(self._recolor)
        self.cluster_button = action_button("Cluster & map")
        self.cluster_button.clicked.connect(self._cluster)
        controls.addWidget(field("Distance cutoff", self.cluster_cutoff))
        controls.addWidget(field("t-SNE perplexity", self.perplexity))
        controls.addWidget(field("Colour by", self.color_by), 1)
        self.save_fig_button = QPushButton("Save figure…")
        self.save_fig_button.setToolTip("Write the map to PNG / SVG with its cluster legend")
        self.save_fig_button.clicked.connect(self._save_figure)
        controls.addWidget(self.cluster_button, 0, Qt.AlignmentFlag.AlignBottom)
        controls.addWidget(self.save_fig_button, 0, Qt.AlignmentFlag.AlignBottom)

        # ---- map + chips
        self.scatter = ScatterWidget()
        self.scatter.setMinimumSize(360, 190)
        self.scatter.clicked.connect(lambda i: self._select(i, "map"))
        self.legend_box = QWidget()
        self.legend_grid = QGridLayout(self.legend_box)
        self.legend_grid.setContentsMargins(0, 0, 0, 0)
        self.legend_grid.setSpacing(5)
        self.legend_scroll = QScrollArea()
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.legend_scroll.setMaximumHeight(62)
        self.legend_scroll.setWidget(self.legend_box)
        self.legend_scroll.setVisible(False)      # only after 'Cluster & map' has run
        self.map_legend = QLabel("")
        self.map_legend.setObjectName("Muted")
        self.map_legend.setWordWrap(True)
        self.map_legend.setVisible(False)
        map_block = QWidget()
        mv = QVBoxLayout(map_block)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(6)
        mv.addLayout(controls)
        mv.addWidget(self.scatter, 1)
        mv.addWidget(self.legend_scroll)
        mv.addWidget(self.map_legend)

        # ---- table
        row = QHBoxLayout()
        self.view_mode = NoScrollComboBox()
        self.view_mode.addItem("Stage 2 ranking", "ranked")
        self.view_mode.addItem("Passed stage 1", "stage1")
        self.view_mode.addItem("All loaded", "all")
        self.view_mode.setCurrentIndex(2)
        self.view_mode.currentIndexChanged.connect(self._refresh_table)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("filter by ID or SMILES")
        self.filter_edit.textChanged.connect(self._refresh_table)
        columns_button = QPushButton("Columns…")
        columns_button.clicked.connect(self._choose_columns)
        row.addWidget(field("Show", self.view_mode), 1)
        row.addWidget(field("Filter", self.filter_edit), 2)
        row.addWidget(columns_button, 0, Qt.AlignmentFlag.AlignBottom)
        self.table = self._make_table()
        self.table.setMinimumHeight(200)
        self.table.itemSelectionChanged.connect(lambda: self._table_selected(self.table))
        self.table_label = QLabel("")
        self.table_label.setObjectName("Muted")
        self.table_label.setWordWrap(True)
        table_block = QWidget()
        tv = QVBoxLayout(table_block)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(6)
        tv.addLayout(row)
        tv.addWidget(self.table, 1)
        tv.addWidget(self.table_label)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(map_block)
        left.addWidget(table_block)
        left.setStretchFactor(0, 4)
        left.setStretchFactor(1, 5)
        left.setChildrenCollapsible(False)
        left.setSizes([330, 430])

        # ---- right column: structure, score, radar, properties
        self.preview = _StructurePreview()
        self.score_title = QLabel("Select a compound to see its MPO score.")
        self.score_title.setTextFormat(Qt.TextFormat.RichText)
        self.score_title.setWordWrap(True)
        self.radar = RadarWidget()
        self.radar.setMinimumSize(240, 215)
        self.score_detail = QLabel("")
        self.score_detail.setTextFormat(Qt.TextFormat.RichText)
        self.score_detail.setWordWrap(True)
        self.detail = QLabel("Click a compound.")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        info = QWidget()
        iv = QVBoxLayout(info)
        iv.setContentsMargins(0, 0, 6, 0)
        iv.addWidget(self.score_detail)
        iv.addWidget(self.detail)
        iv.addStretch()
        info_scroll = QScrollArea()
        info_scroll.setWidgetResizable(True)
        info_scroll.setFrameShape(QFrame.Shape.NoFrame)
        info_scroll.setMinimumHeight(90)
        info_scroll.setWidget(info)
        self.pymol_button = QPushButton("Open in PyMOL")
        self.pymol_button.clicked.connect(self._open_selected_in_pymol)
        self.pymol_status = QLabel("")
        self.pymol_status.setObjectName("Muted")
        self.pymol_status.setWordWrap(True)
        right = QWidget()
        right.setMinimumWidth(470)
        right.setMaximumWidth(760)            # still leaves the map and table the most width
        rv = QVBoxLayout(right)
        rv.setContentsMargins(10, 0, 0, 0)
        rv.setSpacing(6)
        shapes = QHBoxLayout()                # radar on the left, structure on the right
        shapes.setSpacing(8)
        shapes.addWidget(self.radar, 1)
        shapes.addWidget(self.preview, 1)
        rv.addWidget(self.score_title)
        rv.addLayout(shapes, 1)
        rv.addWidget(info_scroll)
        rv.addWidget(self.pymol_button)
        rv.addWidget(self.pymol_status)

        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setStretchFactor(0, 1)           # the map/table side absorbs all extra width
        main.setStretchFactor(1, 0)
        main.setChildrenCollapsible(False)
        main.setMinimumHeight(660)
        main.setSizes([1250, 560])
        card.body.addWidget(main)
        return card

    def _result_card(self) -> Card:
        card = Card("6 · Selection result",
                    "Rank the compounds that passed stage 1 by the MPO score or by any single "
                    "property, take the top N, and optionally keep at most K per cluster so the list "
                    "is diverse (needs the map). Choose which columns the result shows.")
        row = QHBoxLayout()
        self.rank_by = NoScrollComboBox()
        self.rank_by.addItem("MPO score", "MPO")
        self.rank_dir = NoScrollComboBox()
        self.rank_dir.addItem("Highest first", "desc")
        self.rank_dir.addItem("Lowest first", "asc")
        self.top_n = NoScrollSpinBox()
        self.top_n.setRange(1, 100000)
        self.top_n.setValue(50)
        self.diversity = QCheckBox("Then cluster: limit per cluster")
        self.per_cluster = NoScrollSpinBox()
        self.per_cluster.setRange(1, 100)
        self.per_cluster.setValue(1)
        result_cols = QPushButton("Result columns…")
        result_cols.clicked.connect(self._choose_result_columns)
        build = action_button("Build selection")
        build.clicked.connect(self._build_selection)
        row.addWidget(field("Rank by", self.rank_by), 2)
        row.addWidget(field("Order", self.rank_dir), 1)
        row.addWidget(field("Number to select", self.top_n))
        row.addWidget(self.diversity, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(field("Max per cluster", self.per_cluster))
        row.addWidget(result_cols, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(build, 0, Qt.AlignmentFlag.AlignBottom)
        card.body.addLayout(row)
        self.result_summary = QLabel("")
        self.result_summary.setWordWrap(True)
        card.body.addWidget(self.result_summary)
        self.result_table = self._make_table()
        self.result_table.itemSelectionChanged.connect(
            lambda: self._table_selected(self.result_table))
        card.body.addWidget(self.result_table)
        out = QHBoxLayout()
        self.export_csv_button = QPushButton("Export CSV…")
        self.export_csv_button.clicked.connect(lambda: self._export("csv"))
        self.export_sdf_button = QPushButton("Export SDF…")
        self.export_sdf_button.clicked.connect(lambda: self._export("sdf"))
        self.send_n = NoScrollSpinBox()
        self.send_n.setRange(1, 500)
        self.send_n.setValue(10)
        self.send_button = QPushButton("Send top to PyMOL")
        self.send_button.clicked.connect(self._send_selection_to_pymol)
        out.addWidget(self.export_csv_button)
        out.addWidget(self.export_sdf_button)
        out.addStretch()
        out.addWidget(QLabel("number:"))
        out.addWidget(self.send_n)
        out.addWidget(self.send_button)
        card.body.addLayout(out)
        return card

    def _make_table(self) -> QTableWidget:
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(360)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    # ------------------------------------------------------------------ async + status

    def _say(self, text: str) -> None:
        self.status.setText(text)

    def _async(self, label: str, fn, on_done) -> None:
        if self._busy:
            self._say("Another task is still running — wait for it to finish.")
            return
        self._tokens += 1
        token = self._tokens
        self._busy = True
        self._update_enabled()
        self._say(f"{label}…")
        thread = QThread(self)
        worker = _Worker(token, fn)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._on_async_done)
        worker.failed.connect(self._on_async_failed)
        self._pending[token] = (on_done, label)
        self._threads[token] = (thread, worker)
        thread.start()

    def _release(self, token: int):
        thread, _worker = self._threads.pop(token)
        thread.quit()
        thread.wait()
        self._busy = False
        self._update_enabled()
        return self._pending.pop(token)

    @Slot(int, object)
    def _on_async_done(self, token: int, result) -> None:
        on_done, _label = self._release(token)
        try:
            on_done(result)
        except Exception as exc:
            traceback.print_exc()
            self._say(f"Error: {type(exc).__name__}: {exc}")

    @Slot(int, str)
    def _on_async_failed(self, token: int, message: str) -> None:
        _on_done, label = self._release(token)
        self._say(f"{label} failed — {message}")

    def _update_enabled(self) -> None:
        has = self.df is not None
        idle = not self._busy
        self.load_button.setEnabled(idle)
        for w in (self.predict_button, self.apply1_button, self.apply2_button,
                  self.cluster_button):
            w.setEnabled(has and idle)

    # ------------------------------------------------------------------ load

    def _load(self) -> None:
        path = self.input_file.text()
        if not path:
            self._say("Choose a compound file first.")
            return

        def work():
            return engine.load_table(path), ""

        self._async("Loading " + Path(path).name, work, self._loaded)

    def _loaded(self, result) -> None:
        frame, note = result
        self.df = frame.reset_index(drop=True)
        self.file_cols = set(self.df.columns)
        self.pass_mask = None
        self.selection = None
        self.selected = None
        self.extra_columns = []
        self.objectives_used, self.constraints_used = [], []
        self.stage1_label.setText("")
        self.stage2_label.setText("")
        self.result_summary.setText("")
        self.result_table.setRowCount(0)
        self.scatter.set_data(np.zeros((0, 2)), [], [])
        self.scatter.set_selected(None)
        self.scatter.set_emphasis([])
        self.detail.setText("Click a compound.")
        self.preview.set_smiles("")
        self._update_score()
        for row in list(self.con_rows):
            self._remove_row(row, self.con_rows, self.con_box)
        for row in list(self.obj_rows):
            self._remove_row(row, self.obj_rows, self.obj_box)
        self._on_columns_changed()
        self._sync_constraint_rows()
        n3d = len(self.df.attrs.get(engine.MOLBLOCK_ATTR, {}))
        props = engine.numeric_columns(self.df)
        text_cols = [c for c in self.df.columns
                     if c not in (engine.ID_COL, engine.SMILES_COL) and c not in props]
        # show every file property in the table from the start (bookkeeping tags stay hidden)
        hidden = ("s_m_subgroup", "b_m_subgroup")
        self.extra_columns = [c for c in self.df.columns
                              if c not in (engine.ID_COL, engine.SMILES_COL)
                              and not c.startswith(hidden)][:12]
        skipped = self.df.attrs.get("skipped_records", 0)
        self.loaded_label.setText(
            f"{len(self.df)} compounds · {len(props)} numeric properties"
            + (f": {', '.join(props[:12])}{' …' if len(props) > 12 else ''}" if props else "")
            + (f" · text properties (not filterable): {', '.join(text_cols[:8])}"
               if text_cols else "")
            + (" · 3D poses available" if n3d else " · no 3D poses (CSV): PyMOL needs an SDF")
            + (f" · {skipped} unreadable SDF record(s) skipped" if skipped else "")
            + (f" · {note}" if note else ""))
        self._say(f"Loaded {len(self.df)} compounds.")
        self.view_mode.setCurrentIndex(2)
        self._refresh_table()
        self._update_enabled()

    def _property_columns(self) -> list[str]:
        if self.df is None:
            return []
        return [c for c in engine.numeric_columns(self.df) if _is_property(self.df, c)]

    def _on_columns_changed(self) -> None:
        """Refresh every property dropdown after columns appeared (load / ADMET / clustering)."""
        cols = self._property_columns()
        ranges = self._ranges()
        for row in self.con_rows:
            keep = row.prop.currentText()
            row._ranges = ranges
            row.prop.blockSignals(True)
            row.prop.clear()
            row.prop.addItems(cols)
            if keep in cols:
                row.prop.setCurrentText(keep)
            row.prop.blockSignals(False)
            row._hint()
        for row in self.obj_rows:
            keep = row.prop.currentText()
            row.prop.blockSignals(True)
            row.prop.clear()
            row.prop.addItems(cols)
            if keep in cols:
                row.prop.setCurrentText(keep)
            row.prop.blockSignals(False)
        keep = self.color_by.currentText()
        self.color_by.blockSignals(True)
        self.color_by.clear()
        self.color_by.addItem("Cluster")
        if self.df is not None and "MPO" in self.df.columns:
            self.color_by.addItem("MPO")
        idx = self.color_by.findText(keep)
        self.color_by.setCurrentIndex(max(0, idx))
        self.color_by.blockSignals(False)
        keep_rank = self.rank_by.currentData() or "MPO"
        self.rank_by.blockSignals(True)
        self.rank_by.clear()
        self.rank_by.addItem("MPO score", "MPO")
        for col in cols:
            self.rank_by.addItem(col, col)
        pos = self.rank_by.findData(keep_rank)
        self.rank_by.setCurrentIndex(max(0, pos))
        self.rank_by.blockSignals(False)

    def _ranges(self) -> dict:
        out = {}
        if self.df is not None:
            for c in self._property_columns():
                s = self.df[c].dropna()
                out[c] = (float(s.min()), float(s.max())) if len(s) else (None, None)
        return out

    # ------------------------------------------------------------------ ADMET

    def _predict_selected(self) -> None:
        admet = [k for k, box in self.admet_boxes.items() if box.isChecked()]
        desc = [k for k, box in self.desc_boxes.items() if box.isChecked()]
        want_strain = self.strain_box.isChecked()
        want_alerts = self.alerts_box.isChecked()
        if want_strain and not engine.has_poses(self.df):
            self._say("Torsion strain needs 3D poses — load the SDF the docking "
                      "wrote, not a CSV of SMILES.")
            return
        if not admet and not desc and not want_strain and not want_alerts:
            self._say("Tick at least one property to calculate.")
            return
        scope = self.admet_scope.currentData()
        if admet and scope == "stage1" and self.pass_mask is None:
            self._say("Apply stage 1 first, or choose 'Predict for all compounds'.")
            return
        mask = np.ones(len(self.df), bool) if scope == "all" or self.pass_mask is None \
            else self.pass_mask.copy()
        all_smiles = self.df[engine.SMILES_COL].tolist()
        sub_smiles = self.df.loc[mask, engine.SMILES_COL].tolist()
        domain = self.admet_domain.isChecked()

        frame = self.df

        def work():
            out = {"mask": mask, "admet": None, "desc": None, "note": ""}
            if want_strain:
                try:
                    strain = engine.torsion_strain(frame)
                    out["desc"] = (strain if out["desc"] is None
                                   else out["desc"].join(strain))
                except Exception as exc:
                    out["note"] = f"Torsion strain failed: {exc}"
            if desc:
                table = engine.rdkit_properties(all_smiles)
                out["desc"] = (table[desc] if out["desc"] is None
                               else out["desc"].join(table[desc]))
            if want_alerts:
                try:
                    alerts = engine.substructure_alerts(all_smiles)
                    out["desc"] = (alerts if out["desc"] is None
                                   else out["desc"].join(alerts))
                except Exception as exc:
                    out["note"] = f"Substructure alerts failed: {exc}"
            if admet:
                try:
                    out["admet"] = engine.predict_admet(sub_smiles, admet, domain=domain)
                except Exception as exc:        # keep the structure properties already computed
                    out["note"] = f"ADMET failed: {type(exc).__name__}: {exc}"
            return out

        n_props = len(admet) + len(desc) + (1 if want_strain else 0) + (1 if want_alerts else 0)
        self._async(f"Calculating {n_props} propert"
                    f"{'y' if n_props == 1 else 'ies'}", work, self._predict_done)

    def _predict_done(self, result) -> None:
        out = self.df.copy()
        out.attrs.update(self.df.attrs)
        added, skipped = [], []
        desc = result["desc"]
        if desc is not None:
            for col in desc.columns:
                if col in self.file_cols:
                    skipped.append(col)          # never overwrite the file's own column
                    continue
                out[col] = desc[col].to_numpy()
                added.append(col)
        pred, mask = result["admet"], result["mask"]
        if pred is not None:
            for col in pred.columns:
                values = pred[col].to_numpy()
                if pred[col].dtype == object:
                    full = pd.Series([None] * len(out), index=out.index, dtype=object)
                    full[mask] = values
                else:
                    full = pd.Series(np.nan, index=out.index, dtype=float)
                    full[mask] = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()
                out[col] = full
                added.append(col)
        self.df = out
        self._on_columns_changed()
        self._sync_constraint_rows()
        self._refresh_table()
        message = f"Added {len(added)} column(s): " + ", ".join(added[:8]) \
            + (" …" if len(added) > 8 else "") + "."
        if skipped:
            message += f" Kept the file's own {', '.join(skipped)}."
        if result["note"]:
            message += " " + result["note"]
        self._say(message)

    # ------------------------------------------------------------------ rule rows

    def _remove_row(self, row, rows, box) -> None:
        if row in rows:
            rows.remove(row)
        box.removeWidget(row)
        row.setParent(None)
        row.deleteLater()

    def _sync_constraint_rows(self) -> None:
        """One row per numeric property, so every loaded property is available as a limit."""
        have = {r.prop.currentText() for r in self.con_rows}
        ranges = self._ranges()
        for col in self._property_columns():
            if col in have:
                continue
            row = _ConstraintRow(self._property_columns(), ranges)
            row.prop.setCurrentText(col)
            row.removed.connect(lambda r: self._remove_row(r, self.con_rows, self.con_box))
            self.con_rows.append(row)
            self.con_box.addWidget(row)

    def _clear_limits(self) -> None:
        for row in self.con_rows:
            row.minimum.clear()
            row.maximum.clear()

    def _add_constraint(self) -> None:
        if self.df is None:
            self._say("Load compounds first.")
            return
        cols = self._property_columns()
        if not cols:
            self._say("The file has no numeric properties to constrain — predict ADMET first.")
            return
        row = _ConstraintRow(cols, self._ranges())
        row.removed.connect(lambda r: self._remove_row(r, self.con_rows, self.con_box))
        self.con_rows.append(row)
        self.con_box.addWidget(row)

    def _suggest(self, column: str, key: str) -> dict:
        if self.df is None or column not in self.df.columns:
            return {}
        s = self.df[column].dropna()
        if len(s) == 0:
            return {}
        q = lambda p: f"{float(np.percentile(s, p)):.4g}"  # noqa: E731
        if key == "higher":
            return {"a": q(10), "b": q(90)}
        if key == "lower":
            return {"c": q(10), "d": q(90)}
        return {"a": q(5), "b": q(25), "c": q(75), "d": q(95)}

    def _add_objective(self) -> None:
        if self.df is None:
            self._say("Load compounds first.")
            return
        cols = self._property_columns()
        if not cols:
            self._say("The file has no numeric properties to score — predict ADMET first.")
            return
        row = _ObjectiveRow(cols, self._suggest)
        row.removed.connect(lambda r: self._remove_row(r, self.obj_rows, self.obj_box))
        self.obj_rows.append(row)
        self.obj_box.addWidget(row)

    # ------------------------------------------------------------------ stages

    def _drop_scores(self) -> None:
        drop = [c for c in self.df.columns if c in ("MPO", "Rank") or c.startswith("d_")]
        if drop:
            self.df = self.df.drop(columns=drop)
        self.selection = None
        self.scatter.set_emphasis([])
        self.result_table.setRowCount(0)
        self.result_summary.setText("")

    def _apply_stage1(self) -> None:
        try:
            constraints = [r.to_constraint() for r in self.con_rows]
            constraints = [c for c in constraints
                           if c.minimum is not None or c.maximum is not None]   # blank = ignored
            passed, report = engine.apply_constraints(self.df, constraints)
        except (ValueError, KeyError) as exc:
            self._say(f"Stage 1: {exc}")
            return
        attrs = dict(self.df.attrs)
        self._drop_scores()
        self.df.attrs.update(attrs)
        self.constraints_used = constraints
        self.pass_mask = self.df.index.isin(passed.index)
        lines = [f"<b>{int(self.pass_mask.sum())} of {len(self.df)}</b> compounds pass stage 1."]
        for _, r in report.iterrows():
            lo = "" if pd.isna(r["minimum"]) else f"≥ {r['minimum']:g}"
            hi = "" if pd.isna(r["maximum"]) else f"≤ {r['maximum']:g}"
            lines.append(f"{r['property']} {lo} {hi}".strip()
                         + f": rejects {int(r['fails_alone'])} on its own, {int(r['remaining'])} left")
        self.stage1_label.setText("<br>".join(lines))
        self.stage1_label.setTextFormat(Qt.TextFormat.RichText)
        self.stage2_label.setText("Stage 1 changed — run stage 2 again.")
        self._on_columns_changed()
        self.view_mode.setCurrentIndex(1)
        self._recolor()
        self._refresh_table()
        self._update_score()
        self._say(f"Stage 1: {int(self.pass_mask.sum())} of {len(self.df)} compounds pass.")

    def _apply_stage2(self) -> None:
        if not self.obj_rows:
            self._say("Add at least one property to score.")
            return
        try:
            objectives = [r.to_objective() for r in self.obj_rows]
            score_cols = [c for c in self.df.columns if c in ("MPO", "Rank") or c.startswith("d_")]
            base = self.df.drop(columns=score_cols)       # never feed old scores back in
            if self.pass_mask is not None:
                base = base[self.pass_mask]
            base = base.copy()
            base.attrs.update(self.df.attrs)
            scored = engine.score_mpo(base, objectives)
        except (ValueError, KeyError) as exc:
            self._say(f"Stage 2: {exc}")
            return
        attrs = dict(self.df.attrs)
        self._drop_scores()
        self.df.attrs.update(attrs)
        new_cols = ["Rank", "MPO"] + [c for c in scored.columns if c.startswith("d_")]
        for col in new_cols:
            self.df[col] = scored[col].reindex(self.df.index)
        self.objectives_used = objectives
        n = int(scored["MPO"].notna().sum())
        top = scored.iloc[0]
        self.stage2_label.setText(
            f"Scored {n} compounds. Best: <b>{top[engine.ID_COL]}</b> (MPO {top['MPO']:.3f}); "
            f"median {scored['MPO'].median():.3f}.")
        self.stage2_label.setTextFormat(Qt.TextFormat.RichText)
        self._on_columns_changed()
        self.view_mode.setCurrentIndex(0)
        self._recolor()
        self._refresh_table()
        self._update_score()
        self._say(f"Stage 2 scored {n} compounds. Build the selection below when ready.")

    # ------------------------------------------------------------------ clustering / map

    def _cluster(self) -> None:
        smiles = self.df[engine.SMILES_COL].tolist()
        cutoff, perplexity = self.cluster_cutoff.value(), float(self.perplexity.value())

        def work():
            return engine.cluster_and_embed(smiles, cutoff=cutoff, perplexity=perplexity)

        self._async(f"Clustering {len(smiles)} compounds", work, self._clustered)

    def _clustered(self, result) -> None:
        labels, xy = result
        self.df["Cluster"] = labels
        self.df["tSNE_x"], self.df["tSNE_y"] = xy[:, 0], xy[:, 1]
        self.selection = None
        self.isolate = None
        self.scatter.set_emphasis([])
        self._build_cluster_legend()
        self._recolor()
        self._refresh_table()
        self._say(f"{int(labels.max()) + 1} clusters (cutoff {self.cluster_cutoff.value():g}).")

    def _build_cluster_legend(self) -> None:
        while self.legend_grid.count():
            w = self.legend_grid.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.cluster_top, self._chips = [], {}
        if self.df is None or "Cluster" not in self.df.columns:
            self.legend_scroll.setVisible(False)
            return
        self.legend_scroll.setVisible(True)
        sizes = self.df["Cluster"].value_counts()
        self.cluster_top = [int(c) for c in sizes.index if sizes[c] > 1][:20]
        for k, c in enumerate(self.cluster_top):
            chip = QPushButton(f"C{c} ({int(sizes[c])})")
            chip.setCheckable(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setStyleSheet(
                f"QPushButton{{text-align:left;padding:3px 9px;border:1px solid #ccc;"
                f"border-left:10px solid {_PALETTE[k % len(_PALETTE)]};border-radius:4px;"
                f"background:#ffffff;color:#111111;}}"
                f"QPushButton:hover{{background:#eef3fb;color:#111111;}}"
                f"QPushButton:checked{{font-weight:600;background:#dde6f5;color:#000000;"
                f"border-color:#ffffff;border-left:10px solid {_PALETTE[k % len(_PALETTE)]};}}")
            chip.setMaximumWidth(150)
            chip.clicked.connect(lambda _checked=False, cl=c: self._isolate(cl))
            self.legend_grid.addWidget(chip, k // 5, k % 5)
            self._chips[c] = chip

    def _isolate(self, cluster: int) -> None:
        self.isolate = None if self.isolate == cluster else cluster
        for c, chip in self._chips.items():
            chip.setChecked(c == self.isolate)
        self._recolor()
        self._refresh_table()

    def _active_mask(self):
        if self.df is None:
            return None
        mask = None if self.pass_mask is None else self.pass_mask.copy()
        if self.isolate is not None and "Cluster" in self.df.columns:
            iso = (self.df["Cluster"] == self.isolate).to_numpy()
            mask = iso if mask is None else (mask & iso)
        return mask

    def _save_figure(self) -> None:
        if self.df is None or "tSNE_x" not in self.df.columns:
            self._say("Run 'Cluster & map' before saving the figure.")
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save the compound map", "compound_map.png",
            "PNG image (*.png);;SVG vector (*.svg);;JPEG image (*.jpg)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".png"
        legend = []
        if (self.color_by.currentText() or "Cluster") == "Cluster":
            sizes = self.df["Cluster"].value_counts()
            legend = [(f"C{c} ({int(sizes[c])})", QColor(_PALETTE[k % len(_PALETTE)]))
                      for k, c in enumerate(self.cluster_top)]
        caption = self.map_legend.text()
        if self.pass_mask is not None:
            caption += f"  ·  faint grey = failed stage 1 ({int((~self.pass_mask).sum())})"
        if self.isolate is not None:
            caption += f"  ·  showing cluster C{self.isolate} only"
        title = f"{len(self.df)} compounds · Butina clusters on Morgan fingerprints + t-SNE"
        try:
            self.scatter.save_figure(path, legend=legend, caption=caption, title=title)
        except Exception as exc:
            self._say(f"Could not save the figure: {type(exc).__name__}: {exc}")
            return
        self._say(f"Figure written to {path}")

    def _recolor(self, *_):
        if self.df is None or "tSNE_x" not in self.df.columns:
            return
        mode = self.color_by.currentText() or "Cluster"
        if mode == "MPO" and "MPO" in self.df.columns:
            vals = pd.to_numeric(self.df["MPO"], errors="coerce")
            ok = vals.dropna()
            lo = float(np.percentile(ok, 2)) if len(ok) else 0.0
            hi = float(np.percentile(ok, 98)) if len(ok) else 1.0
            span = (hi - lo) or 1.0
            colors = [QColor("#b0b0b0") if pd.isna(v) else _ramp((v - lo) / span) for v in vals]
            self.map_legend.setText(f"Colour: MPO, {lo:.3g} (purple) → {hi:.3g} (yellow); "
                                    "grey = not scored")
            self.map_legend.setVisible(True)
        else:
            index = {c: k for k, c in enumerate(self.cluster_top)}
            colors = [QColor(_PALETTE[index[int(c)] % len(_PALETTE)]) if int(c) in index
                      else QColor("#b0b0b0") for c in self.df["Cluster"]]
            self.map_legend.setText(
                f"Colour: Butina cluster ({int(self.df['Cluster'].max()) + 1} clusters; the "
                f"{len(self.cluster_top)} largest are coloured, singletons grey). "
                "Click a chip to isolate a cluster.")
            self.map_legend.setVisible(True)
        self.scatter.set_data(self.df[["tSNE_x", "tSNE_y"]].to_numpy(), colors,
                              self.df[engine.ID_COL].tolist(), self._active_mask())
        self.scatter.set_selected(self.selected)

    # ------------------------------------------------------------------ table

    def _display_columns(self, scored_view: bool) -> list[str]:
        cols = [engine.ID_COL, engine.SMILES_COL]
        if "MPO" in self.df.columns:
            cols += ["Rank", "MPO"]
        if "Cluster" in self.df.columns:
            cols.append("Cluster")
        wanted = list(self.extra_columns)
        wanted += [c.column for c in self.constraints_used if c.enabled]
        wanted += [o.column for o in self.objectives_used if o.enabled]
        for c in wanted:
            if c in self.df.columns and c not in cols:
                cols.append(c)
        if scored_view:
            cols += [c for c in self.df.columns if c.startswith("d_") and c not in cols]
        # ID is the row key (it carries the row index), so it can never be hidden
        return [c for c in cols if c == engine.ID_COL or c not in self.hidden_columns]

    def _fill(self, table: QTableWidget, frame: pd.DataFrame, columns: list[str]) -> int:
        shown = frame.iloc[:MAX_TABLE_ROWS]
        table.setSortingEnabled(False)
        table.setUpdatesEnabled(False)
        table.clear()
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.setRowCount(len(shown))
        for r, (idx, row) in enumerate(shown.iterrows()):
            for c, col in enumerate(columns):
                value = row[col]
                key = None if (value is None or (isinstance(value, float) and math.isnan(value))) \
                    else (float(value) if isinstance(value, (int, float, np.integer, np.floating))
                          and not isinstance(value, bool) else str(value))
                item = _SortItem(_fmt(value), key)
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, int(idx))
                if isinstance(key, float):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(r, c, item)
        table.setSortingEnabled(True)
        table.setUpdatesEnabled(True)
        table.resizeColumnsToContents()
        if engine.SMILES_COL in columns:
            k = columns.index(engine.SMILES_COL)
            table.setColumnWidth(k, min(table.columnWidth(k), 260))
        return len(frame)

    def _refresh_table(self, *_):
        if self.df is None:
            self.table.setRowCount(0)
            return
        mode = self.view_mode.currentData()
        frame = self.df
        if mode == "stage1":
            frame = frame if self.pass_mask is None else frame[self.pass_mask]
        elif mode == "ranked":
            if "MPO" in frame.columns:
                frame = frame[frame["MPO"].notna()].sort_values("Rank")
            else:
                frame = frame.iloc[0:0]
        if self.isolate is not None and "Cluster" in frame.columns:
            frame = frame[frame["Cluster"] == self.isolate]
        text = self.filter_edit.text().strip().lower()
        if text:
            hit = (frame[engine.ID_COL].astype(str).str.lower().str.contains(text, regex=False)
                   | frame[engine.SMILES_COL].astype(str).str.lower().str.contains(text, regex=False))
            frame = frame[hit]
        total = self._fill(self.table, frame, self._display_columns(False))
        extra = f" (showing the first {MAX_TABLE_ROWS})" if total > MAX_TABLE_ROWS else ""
        note = "" if mode != "ranked" or "MPO" in self.df.columns \
            else " — run stage 2 to rank compounds"
        self.table_label.setText(f"{total} compounds{extra}{note}")

    def _choose_columns(self) -> None:
        """Tick a column to show it, untick to hide it — including SMILES, MPO, Cluster and the
        properties used in your rules. ID always stays (it identifies the row)."""
        if self.df is None:
            return
        showing = set(self._display_columns(True))
        choices = [c for c in self.df.columns if c != engine.ID_COL]
        dialog = QDialog(self)
        dialog.setWindowTitle("Table columns")
        lay = QVBoxLayout(dialog)
        lay.addWidget(QLabel("Tick the columns to show in the compound table and the selection "
                             "result. Untick any to hide it. (ID always stays.)"))
        lst = QListWidget()
        for col in choices:
            item = QListWidgetItem(col)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if col in showing
                               else Qt.CheckState.Unchecked)
            lst.addItem(item)
        lay.addWidget(lst)
        pick = QHBoxLayout()
        all_btn, none_btn = QPushButton("Show all"), QPushButton("Hide all")
        all_btn.clicked.connect(lambda: [lst.item(i).setCheckState(Qt.CheckState.Checked)
                                         for i in range(lst.count())])
        none_btn.clicked.connect(lambda: [lst.item(i).setCheckState(Qt.CheckState.Unchecked)
                                          for i in range(lst.count())])
        pick.addWidget(all_btn)
        pick.addWidget(none_btn)
        pick.addStretch()
        lay.addLayout(pick)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        dialog.resize(420, 560)
        if not dialog.exec():
            return
        checked = [lst.item(i).text() for i in range(lst.count())
                   if lst.item(i).checkState() == Qt.CheckState.Checked]
        self.hidden_columns = {c for c in choices if c not in checked}
        self.extra_columns = [c for c in checked if not c.startswith("d_")]
        self._refresh_table()
        if self.selection is not None:
            self._show_selection_table()

    # ------------------------------------------------------------------ selection of a compound

    def _table_selected(self, table: QTableWidget) -> None:
        rows = table.selectionModel().selectedRows()
        if not rows:
            return
        item = table.item(rows[0].row(), 0)
        if item is not None:
            self._select(int(item.data(Qt.ItemDataRole.UserRole)),
                         "main" if table is self.table else "result")

    def _update_score(self) -> None:
        """MPO score, rank and radar plot for the selected compound."""
        if self.df is None or self.selected is None or self.selected not in self.df.index:
            self.score_title.setText("Select a compound to see its MPO score.")
            self.radar.set_data([], [])
            self.score_detail.setText("")
            return
        row = self.df.loc[self.selected]
        ident = row[engine.ID_COL]
        seen, objs = set(), []
        for o in self.objectives_used:
            if o.enabled and o.weight > 0 and o.column not in seen \
                    and f"d_{o.column}" in self.df.columns:
                seen.add(o.column)
                objs.append(o)
        if "MPO" not in self.df.columns or not objs:
            self.score_title.setText(f"<b>{ident}</b><br>Run stage 2 to see the MPO score.")
            self.radar.set_data([], [])
            self.score_detail.setText("")
            return
        if pd.isna(row["MPO"]):
            self.score_title.setText(f"<b>{ident}</b><br>Not scored (it failed stage 1).")
            self.radar.set_data([], [])
            self.score_detail.setText("")
            return
        total = int(self.df["MPO"].notna().sum())
        self.score_title.setText(
            f"<b>{ident}</b><br><span style='font-size:20px'><b>MPO {row['MPO']:.3f}</b></span>"
            f" &nbsp; rank {int(row['Rank'])} of {total}")
        self.radar.set_data([o.column for o in objs], [row[f"d_{o.column}"] for o in objs])
        lines = []
        for o in objs:
            d = row[f"d_{o.column}"]
            lines.append(f"{o.column}: {_fmt(row[o.column]) or 'n/a'} → score {d:.2f} "
                         f"(weight {o.weight:g})")
        self.score_detail.setText("<br>".join(lines))

    def _select_in(self, table: QTableWidget, index: int) -> None:
        for r in range(table.rowCount()):
            item = table.item(r, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == index:
                table.blockSignals(True)
                table.selectRow(r)
                table.blockSignals(False)
                table.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
                return

    def _select(self, index: int, source: str) -> None:
        if self.df is None or not (0 <= index < len(self.df)):
            return
        self.selected = index
        row = self.df.loc[index]
        self.scatter.set_selected(index)
        if source != "main":
            self._select_in(self.table, index)
        if source != "result":
            self._select_in(self.result_table, index)
        self.preview.set_smiles(str(row[engine.SMILES_COL]))
        lines = [f"<b>{row[engine.ID_COL]}</b>"]
        for col in self._display_columns(True):
            if col in (engine.ID_COL, engine.SMILES_COL):
                continue
            text = _fmt(row[col])
            if text:
                lines.append(f"{col}: {text}")
        if self.pass_mask is not None and not self.pass_mask[index]:
            lines.append("<i>failed stage 1</i>")
        self.detail.setText("<br>".join(lines[:22]))
        self._update_score()
        has_pose = engine.pose_molblock(self.df, row[engine.ID_COL]) is not None
        self.pymol_button.setEnabled(True)
        self.pymol_status.setText("" if has_pose else
                                  "No 3D pose in this file (not an SDF) — PyMOL will not open.")

    # ------------------------------------------------------------------ selection result

    def _build_selection(self) -> None:
        if self.df is None:
            self._say("Load compounds first.")
            return
        key = self.rank_by.currentData() or "MPO"
        descending = self.rank_dir.currentData() == "desc"
        if key == "MPO":
            if "MPO" not in self.df.columns:
                self._say("Run stage 2 first, or choose a property to rank by.")
                return
            descending = True                      # a higher MPO is always better
        if key not in self.df.columns:
            self._say(f"{key} is not in the table.")
            return
        base = self.df if self.pass_mask is None else self.df[self.pass_mask]
        ranked = base[base[key].notna()].sort_values(key, ascending=not descending,
                                                     kind="mergesort")
        ranked.attrs.update(self.df.attrs)
        if ranked.empty:
            self._say(f"No compounds with a value for {key} (after stage 1).")
            return
        n = self.top_n.value()
        try:
            if self.diversity.isChecked():
                if "Cluster" not in ranked.columns:
                    self._say("Limiting per cluster needs clusters — click 'Cluster & map' first.")
                    return
                picked = engine.diversity_pick(ranked, n, per_cluster=self.per_cluster.value())
                picked = picked.sort_values(key, ascending=not descending, kind="mergesort")
            else:
                picked = ranked.head(n)
        except (ValueError, KeyError) as exc:
            self._say(f"Selection: {exc}")
            return
        picked = picked.drop(columns=["Sel"], errors="ignore").copy()
        picked.insert(0, "Sel", np.arange(1, len(picked) + 1))
        picked.attrs.update(self.df.attrs)
        self.selection = picked
        self.selection_key = key
        self._show_selection_table()
        self.scatter.set_emphasis(picked.index)
        clusters = picked["Cluster"].nunique() if "Cluster" in picked.columns else None
        label = "MPO score" if key == "MPO" else key
        self.result_summary.setText(
            f"<b>{len(picked)}</b> selected from {len(ranked)} compounds ranked by {label} "
            f"({'highest' if descending else 'lowest'} first)"
            + (f" · {clusters} clusters represented" if clusters is not None else "")
            + f" · {label} {picked[key].min():.4g} – {picked[key].max():.4g}")
        self.result_summary.setTextFormat(Qt.TextFormat.RichText)
        self._say(f"Selected {len(picked)} compounds.")

    def _result_display_columns(self) -> list[str]:
        """Sel, ID, SMILES, MPO and Cluster when available, the property ranked by, then your picks."""
        cols = ["Sel", engine.ID_COL, engine.SMILES_COL]
        frame = self.selection
        if "MPO" in frame.columns:
            cols.append("MPO")
        if "Cluster" in frame.columns:
            cols.append("Cluster")
        key = getattr(self, "selection_key", "MPO")
        for c in [key] + list(self.result_columns):
            if c in frame.columns and c not in cols:
                cols.append(c)
        return [c for c in cols if c in ("Sel", engine.ID_COL)
                or c not in self.hidden_columns]

    def _choose_result_columns(self) -> None:
        if self.df is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Result columns")
        lay = QVBoxLayout(dialog)
        lay.addWidget(QLabel("Extra columns to show in the selection result (Sel, ID, SMILES, "
                             "MPO, Cluster and the property you rank by are always shown):"))
        lst = QListWidget()
        for col in self.df.columns:
            if col in (engine.ID_COL, engine.SMILES_COL, "MPO", "Cluster", "tSNE_x", "tSNE_y"):
                continue
            item = QListWidgetItem(col)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if col in self.result_columns
                               else Qt.CheckState.Unchecked)
            lst.addItem(item)
        lay.addWidget(lst)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        dialog.resize(420, 520)
        if dialog.exec():
            self.result_columns = [lst.item(i).text() for i in range(lst.count())
                                   if lst.item(i).checkState() == Qt.CheckState.Checked]
            if self.selection is not None:
                self._show_selection_table()

    def _show_selection_table(self) -> None:
        self._fill(self.result_table, self.selection, self._result_display_columns())

    def _export(self, kind: str) -> None:
        if self.selection is None or self.selection.empty:
            self._say("Build a selection first.")
            return
        if kind == "csv":
            path, _ = QFileDialog.getSaveFileName(self, "Export selection", "selection.csv",
                                                  "CSV (*.csv)")
            if path:
                self.selection.to_csv(path, index=False)
                self._say(f"Wrote {len(self.selection)} compounds to {path}")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export selection", "selection.sdf",
                                                  "SDF (*.sdf)")
            if path:
                try:
                    n = engine.write_sdf(self.selection, path)
                except Exception as exc:
                    self._say(f"SDF export failed: {exc}")
                    return
                self._say(f"Wrote {n} compounds to {path}")

    # ------------------------------------------------------------------ PyMOL

    def _pose_file(self, ident: str) -> Path | None:
        block = engine.pose_molblock(self.df, ident)
        if block is None:
            return None
        if self._pose_dir is None:
            self._pose_dir = Path(tempfile.mkdtemp(prefix="chemflow_selection_"))
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(ident))
        path = self._pose_dir / f"{safe}.sdf"
        path.write_text(block + "\n$$$$\n", encoding="utf-8")
        return path

    def _to_pymol(self, ids, reset_first: bool) -> None:
        receptor = self.receptor.text() or None
        if receptor and not Path(receptor).expanduser().is_file():
            self.pymol_status.setText(f"Receptor not found: {receptor}")
            return
        try:
            from chemflow.viz import pymol_link
        except Exception as exc:
            self.pymol_status.setText(f"PyMOL link unavailable: {exc}")
            return
        sent, notes = 0, []
        for k, ident in enumerate(ids):
            pose = self._pose_file(ident)
            if pose is None:
                notes.append(f"{ident}: no 3D pose in this file")
                continue
            try:
                notes += pymol_link.show_pose(pose, receptor=receptor,
                                              reset=(reset_first and sent == 0), label=str(ident))
                sent += 1
            except Exception as exc:
                self.pymol_status.setText(f"PyMOL could not be opened: {exc}")
                return
        tail = f" ({len(ids) - sent} skipped)" if sent < len(ids) else ""
        self.pymol_status.setText(f"{sent} compound(s) sent to PyMOL{tail}. "
                                  + (notes[-1] if notes else ""))

    def _open_selected_in_pymol(self) -> None:
        if self.selected is None:
            self.pymol_status.setText("Select a compound first.")
            return
        self._to_pymol([self.df.loc[self.selected, engine.ID_COL]], reset_first=False)

    def _send_selection_to_pymol(self) -> None:
        if self.selection is None or self.selection.empty:
            self.pymol_status.setText("Build a selection first.")
            return
        ids = self.selection[engine.ID_COL].head(self.send_n.value()).tolist()
        if len(ids) > 25:
            ok = QMessageBox.question(self, "Send to PyMOL",
                                      f"Load {len(ids)} poses into PyMOL? Many objects slow it down.")
            if ok != QMessageBox.StandardButton.Yes:
                return
        self._to_pymol(ids, reset_first=True)
