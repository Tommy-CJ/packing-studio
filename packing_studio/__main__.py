import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='异形货物扫描与装箱工作台')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    options = parser.parse_args()
    os.environ.setdefault('QT_API', 'pyside6')
    os.environ.setdefault('OMP_NUM_THREADS', '4')

    from PySide6.QtWidgets import QApplication

    from .window import PackingWindow

    application = QApplication(sys.argv[:1])
    application.setStyle('Fusion')
    application.setApplicationName('异形货物装箱工作台')
    window = PackingWindow(options.data_dir.resolve())
    window.show()
    return application.exec()


if __name__ == '__main__':
    raise SystemExit(main())
