from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QWidget


class CameraPreview(QWidget):
    picked = Signal(float, float)
    extended = Signal(float, float)
    reduced = Signal(object)
    boxed = Signal(object)
    selection_started = Signal()

    def __init__(self):
        super().__init__()
        self.frame = QImage()
        self.selectable = False
        self.selection = None
        self.selection_box = None
        self.drag_start = None
        self.modifiers = Qt.KeyboardModifier.NoModifier
        self.setMinimumSize(150, 120)
        self.setStyleSheet('background: #0d1724;')

    def set_frame(self, rgb):
        if rgb is None:
            self.frame = QImage()
        else:
            height, width = rgb.shape[:2]
            self.frame = QImage(
                rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888,
            ).copy()
        self.update()

    def image_rect(self):
        size = self.frame.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(
            (self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
            size.width(), size.height(),
        )

    def set_selectable(self, selectable):
        self.selectable = selectable
        self.setCursor(Qt.CursorShape.CrossCursor if selectable else Qt.CursorShape.ArrowCursor)
        if not selectable:
            self.clear_selection()
        self.update()

    def clear_selection(self):
        self.selection = self.selection_box = self.drag_start = None
        self.update()

    def image_coordinates(self, point):
        rect = self.image_rect()
        relative_x = (point.x() - rect.x()) / rect.width()
        relative_y = (point.y() - rect.y()) / rect.height()
        return max(0., min(1., relative_x)), max(0., min(1., relative_y))

    def mousePressEvent(self, event):
        if not self.selectable or self.frame.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        if self.image_rect().contains(event.position().toPoint()):
            self.modifiers = event.modifiers()
            self.clear_selection()
            self.drag_start = self.image_coordinates(event.position())
            self.selection_started.emit()

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            self.selection_box = (*self.drag_start, *self.image_coordinates(event.position()))
            self.update()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drag_start is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        start_x, start_y = self.drag_start
        end_x, end_y = self.image_coordinates(event.position())
        rect = self.image_rect()
        distance = QApplication.startDragDistance()
        dragged = min(abs(end_x - start_x) * rect.width(), abs(end_y - start_y) * rect.height()) >= distance
        if self.modifiers & Qt.KeyboardModifier.ControlModifier:
            if dragged:
                self.selection_box = (min(start_x, end_x), min(start_y, end_y), max(start_x, end_x), max(start_y, end_y))
                self.reduced.emit(self.selection_box)
            else:
                self.selection_box = None
                self.selection = (start_x, start_y)
                self.reduced.emit(self.selection)
        elif self.modifiers & Qt.KeyboardModifier.ShiftModifier:
            self.selection_box = None
            self.selection = (start_x, start_y)
            self.extended.emit(*self.selection)
        elif dragged:
            self.selection_box = (min(start_x, end_x), min(start_y, end_y), max(start_x, end_x), max(start_y, end_y))
            self.boxed.emit(self.selection_box)
        else:
            self.selection_box = None
            self.selection = (start_x, start_y)
            self.picked.emit(*self.selection)
        self.drag_start = None
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), '#0d1724')
            if self.frame.isNull():
                painter.setPen('#9bb4c7')
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, '等待画面')
                return
            destination = self.image_rect()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(destination, self.frame)
            if self.selection_box is not None:
                left, top, right, bottom = self.selection_box
                first = QPointF(destination.x() + left * destination.width(), destination.y() + top * destination.height())
                second = QPointF(destination.x() + right * destination.width(), destination.y() + bottom * destination.height())
                painter.setPen('#85f3e4')
                painter.drawRect(QRectF(first, second).normalized())
            if self.selection is not None:
                relative_x, relative_y = self.selection
                x = destination.x() + relative_x * destination.width()
                y = destination.y() + relative_y * destination.height()
                painter.setPen('#85f3e4')
                painter.drawEllipse(QPointF(x, y), 5., 5.)
