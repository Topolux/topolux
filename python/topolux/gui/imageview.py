"""Zoomable image view for previews."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class ImageView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._fit = True

    def show_file(self, path) -> bool:
        pm = QPixmap(str(path))
        if pm.isNull():
            self.clear()
            return False
        self.item.setPixmap(pm)
        self.scene().setSceneRect(self.item.boundingRect())
        self._fit = True
        self.fit()
        return True

    def clear(self):
        self.item.setPixmap(QPixmap())

    def fit(self):
        if not self.item.pixmap().isNull():
            self.fitInView(self.item, Qt.KeepAspectRatio)

    def resizeEvent(self, ev):  # noqa: N802 - Qt naming
        super().resizeEvent(ev)
        if self._fit:
            self.fit()

    def wheelEvent(self, ev):  # noqa: N802
        self._fit = False
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        self._fit = True
        self.fit()
