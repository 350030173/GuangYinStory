"""应用级常量与路径。

注意：OpenCV 在 Windows 上无法打开包含中文的绝对路径（ONNX 模型加载会失败），
因此程序启动时会把工作目录切到项目根目录，并始终使用 ASCII 相对路径加载模型。
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_NAME = "光阴的故事"
APP_TITLE = "光阴的故事 · 人脸成长视频"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

MODEL_YUNET = "models/face_detection_yunet_2023mar.onnx"
MODEL_SFACE = "models/face_recognition_sface_2021dec.onnx"
MODEL_LBF = "models/lbfmodel.yaml"

DEFAULT_MATCH_THRESHOLD = 0.60
DEFAULT_CLUSTER_THRESHOLD = 0.60

VIDEO_SIZE = 512
WHOLE_VIDEO_SIZE = (1280, 720)  # 整张照片模式：与 face-movie demo 一致的 16:9
VIDEO_FPS = 30
DEFAULT_HOLD_SECONDS = 0.2
DEFAULT_TRANSITION_SECONDS = 2.0

# 形变质量参数：颜色向序列中位数靠拢，过渡帧轻度锐化。
MORPH_COLOR_STRENGTH = 0.5
MORPH_UNSHARP_AMOUNT = 0.25

DETECT_MAX_SIDE = 1600


def _app_dir() -> Path:
    """可写的应用目录（输出、设置）。打包后是 exe 所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resource_dir() -> Path:
    """只读资源目录（模型、内置 ffmpeg）。"""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


FROZEN = getattr(sys, "frozen", False)
APP_DIR = _app_dir()
RESOURCE_DIR = _resource_dir()
BASE_DIR = APP_DIR  # 兼容旧代码
MODELS_DIR = RESOURCE_DIR / "models"

# 打包后：设置、缓存、输出统一放在 exe 旁边的 GuangYinStory_data。
# 源码运行：仍放在项目根目录（output/、app_settings.ini、analysis_cache.db）。
DATA_DIR = (APP_DIR / "GuangYinStory_data") if FROZEN else APP_DIR
OUTPUT_DIR = DATA_DIR / "output"
SETTINGS_PATH = DATA_DIR / "app_settings.ini"
CACHE_DB = DATA_DIR / "analysis_cache.db"


def prepare_process_cwd() -> None:
    """切到资源目录，使 ``models/xxx.onnx`` 这类相对路径不含中文。"""
    os.chdir(RESOURCE_DIR)
    if FROZEN:
        DATA_DIR.mkdir(parents=True, exist_ok=True)


def model_path(rel: str) -> str:
    """返回相对路径；调用前需先执行 :func:`prepare_process_cwd`。"""
    return rel.replace("\\", "/")


def ffmpeg_path() -> str | None:
    local = RESOURCE_DIR / "bin" / "ffmpeg.exe"
    if local.is_file():
        return str(local)
    return shutil.which("ffmpeg")


def require_models() -> None:
    missing = [
        name for name in (MODEL_YUNET, MODEL_SFACE) if not (RESOURCE_DIR / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "缺少模型文件：\n"
            + "\n".join(str(RESOURCE_DIR / m) for m in missing)
            + "\n请重新获取 models 目录。"
        )
