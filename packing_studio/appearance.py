from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF


STYLE = """
QMainWindow, QWidget#workspace { background: #eef2f8; }
QWidget { color: #182338; font-family: "Inter", "Microsoft YaHei UI"; font-size: 13px; }
QFrame#header { background: white; border-bottom: 1px solid #e1e8f2; }
QFrame[panel="true"] { background: white; border: 1px solid #dce5f0; border-radius: 16px; }
QFrame#viewerFrame { background: #eff4fb; border: 1px solid #e3ebf5; border-radius: 10px; }
QFrame#feedback { background: #f1f6fd; border: 1px solid #e1ebf9; border-radius: 10px; }
QLabel[role="title"] { font-size: 21px; font-weight: 700; }
QLabel[role="heading"] { font-size: 17px; font-weight: 700; }
QLabel[role="section"] { font-size: 13px; font-weight: 700; }
QLabel[role="hint"] { color: #53647b; }
QLabel[role="count"] {
    color: #185baa; background: #ebf3ff; font-weight: 700;
    border-radius: 11px; padding: 2px 8px;
}
QTabBar { background: #edf2f8; border: 1px solid #e3eaf4; border-radius: 11px; }
QTabBar::tab {
    background: transparent; color: #53647b; padding: 7px 14px; margin: 3px;
    border: 1px solid transparent; border-radius: 8px; font-weight: 600;
}
QTabBar::tab:hover { color: #17579e; background: #e6eef9; }
QTabBar::tab:selected { color: #075ebc; background: white; border-color: #dbe6f3; }
QTabBar::tab:focus { border-color: #438ce8; }
QTabBar::tab:disabled { color: #66758a; }
QPushButton, QToolButton {
    background: #f3f6fb; color: #30445f; border: 1px solid #e1e8f2;
    border-radius: 9px; padding: 6px 10px; min-height: 19px; font-weight: 600;
}
QPushButton:hover, QToolButton:hover { background: #eaf2fe; border-color: #cbdcf5; }
QPushButton:pressed, QToolButton:pressed { background: #dceaff; }
QPushButton:focus, QToolButton:focus { border-color: #438ce8; }
QPushButton:checked { color: #075ebc; background: #e7f1ff; border-color: #c5dcfa; }
QPushButton[primary="true"] {
    color: white; background: #0869dc; border-color: #0869dc; min-height: 25px; font-weight: 700;
}
QPushButton[primary="true"]:hover { background: #065bc1; border-color: #065bc1; }
QPushButton[primary="true"]:focus { border-color: #103f82; }
QPushButton[destructive="true"] { color: #ae3440; background: #fff5f5; border-color: #f7e1e4; }
QPushButton[destructive="true"]:hover { background: #ffe9eb; border-color: #f2c7cd; }
QPushButton[stepper="true"] { padding: 0; min-height: 26px; border-radius: 7px; font-size: 16px; }
QPushButton:disabled, QToolButton:disabled, QPushButton[primary="true"]:disabled,
QPushButton[destructive="true"]:disabled {
    color: #718199; background: #f3f5f9; border-color: #e8edf4;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #f7f9fc; color: #223651; border: 1px solid #dde6f2; border-radius: 8px;
    min-height: 18px; padding: 6px 8px; selection-background-color: #cee4ff; selection-color: #143e75;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #438ce8; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #718199; }
QSpinBox[stepper="true"] { background: white; padding: 4px; }
QComboBox QAbstractItemView {
    background: white; border: 1px solid #dce5f0; padding: 4px;
    selection-background-color: #e6f1ff; selection-color: #075ebc;
}
QComboBox::drop-down { border: 0; width: 22px; }
QListWidget {
    background: #f7f9fc; border: 1px solid #e5ebf3; border-radius: 10px; padding: 4px; outline: none;
}
QListWidget:focus { border-color: #438ce8; }
QListWidget#library { background: transparent; border-color: transparent; padding: 0; }
QListWidget#library:focus { border-color: #438ce8; }
QListWidget::item { border-radius: 8px; padding: 5px 8px; margin-bottom: 2px; }
QListWidget#library::item { padding: 6px 7px; }
QListWidget#library::item:hover { background: #eff4fb; }
QListWidget#library::item:selected { background: #e7f1ff; color: #075ebc; }
QScrollArea { background: white; border: 0; }
QWidget#taskFields { background: white; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #cad6e6; border-radius: 3px; min-height: 22px; margin: 1px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: #e7eef8; border: 0; border-radius: 4px; max-height: 7px; }
QProgressBar::chunk { background: #0b73ef; border-radius: 4px; }
QMenu, QDialog, QMessageBox { background: white; }
QMenu { border: 1px solid #dce5f0; }
QStatusBar { background: #eef2f8; color: #53647b; }
QStatusBar::item { border: 0; }
"""


def icon(name, color='#4d6b91', size=18, background=None):
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(size / 24, size / 24)
        if background:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(background))
            painter.drawRoundedRect(QRectF(0, 0, 24, 24), 6, 6)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.translate(3, 3)
            painter.scale(.75, .75)
        painter.setPen(QPen(QColor(color), 1.65, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

        def line(*points):
            painter.drawPolyline(QPolygonF([QPointF(*point) for point in points]))

        if name == 'box':
            line((12, 3), (20, 7.5), (20, 16.5), (12, 21), (4, 16.5), (4, 7.5), (12, 3))
            line((4, 7.5), (12, 12), (20, 7.5))
            line((12, 12), (12, 21))
        elif name == 'scan' or name == 'fit':
            for x, y, sx, sy in ((4, 4, 1, 1), (20, 4, -1, 1), (4, 20, 1, -1), (20, 20, -1, -1)):
                line((x, y + sy * 4), (x, y), (x + sx * 4, y))
            if name == 'scan':
                line((3, 12), (21, 12))
            else:
                painter.drawEllipse(QPointF(12, 12), 2.5, 2.5)
        elif name == 'container':
            painter.drawRoundedRect(QRectF(2.5, 5.5, 19, 13), 2, 2)
            for x in (7, 12, 17):
                line((x, 9), (x, 15))
    return QIcon(pixmap)
