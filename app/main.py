import sys
import os
from PySide6 import QtWidgets

import config
from database import init_db
from ui import MainWindow


def main():
    os.makedirs(config.VIDEOS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    init_db()

    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
