from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402

config.prepare_process_cwd()

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from app.ui.main_window import MainWindow  # noqa: E402
from app.ui.theme import STYLE  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setOrganizationName("GuangYin")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyleSheet(STYLE)

    try:
        config.require_models()
    except Exception as exc:
        QMessageBox.critical(None, "缺少模型", str(exc))
        return 1

    window = MainWindow()
    window.show()
    if "--smoke-test" in sys.argv:
        # 打包后自检：确认模型、68 点模型和内置 ffmpeg 能从 _MEIPASS 正确加载。
        try:
            import subprocess

            from app.core.engine import FaceEngine

            ffmpeg = config.ffmpeg_path()
            if not ffmpeg or not Path(ffmpeg).is_file():
                raise RuntimeError("内置 ffmpeg 缺失")
            subprocess.run(
                [ffmpeg, "-version"],
                capture_output=True,
                check=True,
                timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            engine = FaceEngine()
            engine._ensure_lbf()
        except Exception as exc:
            (config.APP_DIR / "smoke_error.txt").write_text(
                repr(exc), encoding="utf-8"
            )
            return 2
        QTimer.singleShot(1200, app.quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
