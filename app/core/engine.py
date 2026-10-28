"""基于 OpenCV YuNet + SFace 的人脸检测与特征提取。"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import config
from .morph import similarity_transform
from .quality import face_quality
from .types import Face, Photo

# 本地照片是可信输入：解除 Pillow 默认的 1.79 亿像素“解压炸弹”限制。
# 真正的内存保护由 load_image 里的显式上限 + JPEG draft 降采样负责。
Image.MAX_IMAGE_PIXELS = None

_MAX_PIXELS = 600_000_000  # 6 亿像素，超过则跳过并提示

# 对齐模板：512x512 人脸特写画布上的五官位置。
_TEMPLATE = np.array(
    [
        [0.31, 0.37],
        [0.69, 0.37],
        [0.50, 0.55],
        [0.38, 0.71],
        [0.62, 0.71],
    ],
    dtype=np.float32,
)

# 整张照片模式：16:9 画布上的五官位置，脸部约占画面 1/4，保留身体和背景。
# 与 face-movie 的 daniel demo 类似：脸固定在相同位置，身体随照片变化。
_WHOLE_TEMPLATE = np.array(
    [
        [0.46, 0.29],
        [0.54, 0.29],
        [0.50, 0.36],
        [0.465, 0.42],
        [0.535, 0.42],
    ],
    dtype=np.float32,
)


def list_images(folder: str | Path) -> list[str]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    paths: list[str] = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            if Path(name).suffix.lower() in config.IMAGE_EXTS:
                paths.append(str(Path(root) / name))
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return paths


class FaceEngine:
    def __init__(self, detect_threshold: float = 0.55) -> None:
        config.require_models()
        self._detect_threshold = detect_threshold
        self._detector = cv2.FaceDetectorYN.create(
            config.model_path(config.MODEL_YUNET),
            "",
            (320, 320),
            detect_threshold,
            0.3,
            5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(
            config.model_path(config.MODEL_SFACE), ""
        )
        self._lbf = None

    # ---------- 图片读取 ----------

    @staticmethod
    def load_image(path: str, max_side: int = config.DETECT_MAX_SIDE) -> np.ndarray:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > _MAX_PIXELS:
                raise ValueError(
                    f"图片像素过大（{w}×{h}），请先压缩到 6 亿像素以内：{path}"
                )
            if max(w, h) > max_side:
                # JPEG 可以在解码阶段直接按 DCT 降采样，避免为超大图分配整块内存。
                try:
                    im.draft("RGB", (max_side, max_side))
                except Exception:
                    pass
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb = np.asarray(im)
        return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)

    # ---------- 检测与特征 ----------

    def _detect_raw(self, img: np.ndarray) -> list[np.ndarray]:
        h, w = img.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(img)
        if faces is None:
            return []
        raw = [np.asarray(f, dtype=np.float32) for f in faces]
        raw.sort(key=lambda f: float(f[2] * f[3]), reverse=True)
        return raw[:20]

    def analyze(self, path: str) -> Photo:
        img = self.load_image(path)
        h, w = img.shape[:2]
        photo = Photo(path=path, width=w, height=h)
        for raw in self._detect_raw(img):
            x, y, bw, bh = (float(v) for v in raw[:4])
            if bw < 24 or bh < 24:
                continue
            pts_raw = raw[4:14].reshape(5, 2)
            eyes = sorted([pts_raw[0], pts_raw[1]], key=lambda p: float(p[0]))
            mouth = sorted([pts_raw[3], pts_raw[4]], key=lambda p: float(p[0]))
            pts_sorted = np.asarray(
                [eyes[0], eyes[1], pts_raw[2], mouth[0], mouth[1]], dtype=np.float32
            )

            aligned = self._recognizer.alignCrop(img, raw)
            feat = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm > 1e-6:
                feat /= norm

            face = Face(
                bbox=(x, y, bw, bh),
                points5=pts_sorted,
                points5_raw=pts_raw.astype(np.float32),
                score=float(raw[14]),
                embedding=feat,
                width=w,
                height=h,
            )
            face.quality, face.sharpness, face.area_ratio, face.roll_deg = face_quality(
                aligned, face
            )
            photo.faces.append(face)
        try:
            st = os.stat(path)
            photo.mtime = st.st_mtime
            photo.size_bytes = st.st_size
        except OSError:
            pass
        return photo

    def embedding_for_image(self, path: str) -> np.ndarray | None:
        """参考照片用：取图中面积最大的脸。"""
        photo = self.analyze(path)
        if not photo.faces:
            return None
        return max(photo.faces, key=lambda f: f.area).embedding

    # ---------- 对齐与 68 点 ----------

    def _ensure_lbf(self):
        if self._lbf is None:
            model = config.RESOURCE_DIR / config.MODEL_LBF
            if not model.is_file():
                return None
            facemark = cv2.face.createFacemarkLBF()
            facemark.loadModel(config.model_path(config.MODEL_LBF))
            self._lbf = facemark
        return self._lbf

    def landmarks68(self, img: np.ndarray, bbox: tuple[float, float, float, float]):
        facemark = self._ensure_lbf()
        if facemark is None:
            return None
        h, w = img.shape[:2]
        x, y, bw, bh = bbox
        pad = 0.12
        x0 = max(0, int(x - bw * pad))
        y0 = max(0, int(y - bh * pad))
        x1 = min(w - 1, int(x + bw * (1 + pad)))
        y1 = min(h - 1, int(y + bh * (1 + pad)))
        rect = np.array([[x0, y0, x1 - x0, y1 - y0]], dtype=np.int32)
        try:
            ok, marks = facemark.fit(img, rect)
        except cv2.error:
            return None
        if not ok or marks is None or len(marks) == 0:
            return None
        pts = np.asarray(marks[0], dtype=np.float32)
        if pts.ndim == 3:
            pts = pts[0]
        if pts.shape != (68, 2) or not np.isfinite(pts).all():
            return None
        return pts

    @staticmethod
    def _matrix_for(face: Face, template: np.ndarray) -> np.ndarray:
        """双眼中心 → 模板的相似变换。

        只用两只眼睛：它们决定人脸的旋转和缩放，而且不随笑容、嘴型变化。
        嘴角、鼻尖的位置容易受表情/年龄影响，放进对齐会让每张脸的
        缩放和角度抖动；鼻尖/嘴角交给后面的 68 点形变去对齐。
        """
        src = face.points5[:2].astype(np.float32)
        dst = template[:2].astype(np.float32)
        matrix = similarity_transform(src, dst)
        if matrix is None:
            matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if matrix is None:
            matrix, _ = cv2.estimateAffine2D(src, dst)
        if matrix is None:
            # 极端兜底：平移，让脸落到模板中心附近。
            x, y, w, h = face.bbox
            src_center = np.array([x + w / 2, y + h / 2], dtype=np.float32)
            dst_center = dst.mean(axis=0)
            matrix = np.array(
                [
                    [1, 0, dst_center[0] - src_center[0]],
                    [0, 1, dst_center[1] - src_center[1]],
                ],
                dtype=np.float64,
            )
        return matrix

    @staticmethod
    def alignment_matrix(face: Face, size: int) -> np.ndarray:
        """人脸特写模式的变换矩阵。"""
        return FaceEngine._matrix_for(face, _TEMPLATE * float(size))

    def align_face(
        self, img: np.ndarray, face: Face, size: int = config.VIDEO_SIZE
    ):
        matrix = self.alignment_matrix(face, size)
        aligned = cv2.warpAffine(
            img,
            matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, matrix

    def align_whole(
        self, img: np.ndarray, face: Face, size=config.WHOLE_VIDEO_SIZE
    ):
        """整张照片模式：把整张图按人脸对齐到 16:9 画布，保留身体和背景。"""
        w, h = int(size[0]), int(size[1])
        template = _WHOLE_TEMPLATE * np.array([w, h], dtype=np.float32)
        matrix = self._matrix_for(face, template)
        aligned = cv2.warpAffine(
            img,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        return aligned, matrix

    def align_with_landmarks(
        self,
        img: np.ndarray,
        face: Face,
        size=config.VIDEO_SIZE,
        whole: bool = False,
    ):
        if whole:
            w, h = int(size[0]), int(size[1])
            aligned, matrix = self.align_whole(img, face, (w, h))
        else:
            w = h = int(size)
            aligned, matrix = self.align_face(img, face, w)
        pts68 = self.landmarks68(img, face.bbox)
        if pts68 is not None:
            pts68 = cv2.transform(pts68.reshape(1, -1, 2), matrix).reshape(-1, 2)
            pts68[:, 0] = np.clip(pts68[:, 0], 0, w - 1)
            pts68[:, 1] = np.clip(pts68[:, 1], 0, h - 1)
        return aligned, pts68
