"""Start with: python -m knitwear [design.knit]"""
import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from .ui.mainwindow import MainWindow
    app = QApplication(sys.argv)
    app.setApplicationName("Knitwear designer")
    w = MainWindow()
    if len(sys.argv) > 1:
        w.open_path(sys.argv[1])
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
