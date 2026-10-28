"""人脸对齐、Delaunay 形变、交叉溶解与 ffmpeg 视频输出。"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Callable
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import config
from .engine import FaceEngine
from .morph import (
    extend_landmarks,
    landmarks_plausible,
    normalize_colors,
    unsharp_mask,
)
from .types import SequenceItem

_HW_ENCODER: tuple[str, list[str]] | None = None
_HW_PROBED = False


def detect_hw_encoder() -> tuple[str, list[str]] | None:
    """探测能真正工作的硬件 H.264 编码器（NVENC / QSV / AMF）。"""
    global _HW_ENCODER, _HW_PROBED
    if _HW_PROBED:
        return _HW_ENCODER
    _HW_PROBED = True
    ffmpeg = config.ffmpeg_path()
    if not ffmpeg:
        return None
    candidates = [
        ("h264_nvenc", ["-preset", "p5", "-cq", "20"]),
        ("h264_qsv", ["-global_quality", "20"]),
        ("h264_amf", ["-quality", "balanced", "-qp_i", "20", "-qp_p", "20"]),
    ]
    try:
        probe_dir = tempfile.mkdtemp(prefix="gy_probe_", dir=str(config.DATA_DIR))
    except Exception:
        probe_dir = tempfile.mkdtemp(prefix="gy_probe_")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        for codec, args in candidates:
            out = os.path.join(probe_dir, f"probe_{codec}.mp4")
            try:
                cmd = [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=256x256:rate=25:duration=0.2",
                    "-frames:v",
                    "1",
                    "-c:v",
                    codec,
                    *args,
                    "-pix_fmt",
                    "yuv420p",
                    out,
                ]
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=25,
                    creationflags=flags,
                )
                if (
                    proc.returncode == 0
                    and os.path.isfile(out)
                    and os.path.getsize(out) > 0
                ):
                    _HW_ENCODER = (codec, args)
                    return _HW_ENCODER
            except Exception:
                continue
        return None
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


def resolve_encoder(encode_mode: str) -> tuple[str, list[str]]:
    """返回 (编码器, 质量参数)。auto 优先硬件编码，CPU 用 libx264。"""
    if encode_mode not in ("auto", "cpu", "gpu"):
        raise ValueError(f"未知的编码方式：{encode_mode}")
    if encode_mode == "cpu":
        return "libx264", ["-preset", "medium", "-crf", "20"]
    hw = detect_hw_encoder()
    if encode_mode == "gpu":
        if hw is None:
            raise RuntimeError(
                "未检测到可用的 GPU 视频编码器（NVENC/QSV/AMF）。\n"
                "请改选 CPU，或检查显卡驱动；内置 ffmpeg 已兼容 NVIDIA 旧驱动。"
            )
        return hw
    if hw is not None:
        return hw
    return "libx264", ["-preset", "medium", "-crf", "20"]


def build_triangles(points: np.ndarray, w: int, h: int) -> np.ndarray:
    subdiv = cv2.Subdiv2D((0, 0, w, h))
    for x, y in points:
        try:
            subdiv.insert((float(x), float(y)))
        except cv2.error:
            pass
    triangles: list[list[int]] = []
    for t in subdiv.getTriangleList():
        tri = t.reshape(3, 2)
        idx: list[int] = []
        for q in tri:
            d = np.linalg.norm(points - q, axis=1)
            j = int(np.argmin(d))
            if d[j] > 1.5:
                idx = []
                break
            idx.append(j)
        if len(idx) == 3 and len(set(idx)) == 3:
            triangles.append(idx)
    return np.asarray(triangles, dtype=np.int32)


def _paste_triangle(
    src: np.ndarray,
    src_tri: np.ndarray,
    dst_tri: np.ndarray,
    out: np.ndarray,
) -> None:
    """按 face-movie 的方式：抗锯齿 float 三角蒙版 + 羽化混合。

    src/out 都是 float32；三角边缘用 cv2.LINE_AA，和原图混合，
    避免硬写入造成三角形碎片/锯齿。
    """
    out_h, out_w = out.shape[:2]
    sr = cv2.boundingRect(np.float32([src_tri]))
    dr = cv2.boundingRect(np.float32([dst_tri]))
    if sr[2] <= 0 or sr[3] <= 0 or dr[2] <= 0 or dr[3] <= 0:
        return
    # 裁剪到画布
    x0, y0 = max(0, dr[0]), max(0, dr[1])
    x1, y1 = min(out_w, dr[0] + dr[2]), min(out_h, dr[1] + dr[3])
    if x1 <= x0 or y1 <= y0:
        return
    dst_local = dst_tri - np.array([dr[0], dr[1]], dtype=np.float32)
    src_local = src_tri - np.array([sr[0], sr[1]], dtype=np.float32)
    matrix = cv2.getAffineTransform(
        np.float32(src_local), np.float32(dst_local)
    )
    warped = cv2.warpAffine(
        src[sr[1] : sr[1] + sr[3], sr[0] : sr[0] + sr[2]],
        matrix,
        (dr[2], dr[3]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    tri_mask = np.zeros((dr[3], dr[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(
        tri_mask,
        np.round(dst_local).astype(np.int32),
        (1.0, 1.0, 1.0),
        lineType=cv2.LINE_AA,
    )
    # 计算在输出画布中的实际区域
    rx0, ry0 = x0, y0
    rx1, ry1 = x1, y1
    # 相对于 dr 的偏移（裁剪时）
    ox = rx0 - dr[0]
    oy = ry0 - dr[1]
    rh = ry1 - ry0
    rw = rx1 - rx0
    region = out[ry0:ry1, rx0:rx1]
    m = tri_mask[oy : oy + rh, ox : ox + rw]
    w = warped[oy : oy + rh, ox : ox + rw]
    out[ry0:ry1, rx0:rx1] = region * (1.0 - m) + w * m


def morph_frame(
    img_a: np.ndarray,
    img_b: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
    triangles: np.ndarray,
    t: float,
) -> np.ndarray:
    """face-movie 风格：68 点三角剖分 + 抗锯齿羽化蒙版形变。

    凸包内的人脸做三角剖分形变；凸包外的身体/背景保持原图。
    两个 warped 结果按 t 混合，因此凸包外就是交叉溶解。
    """
    mean = points_a * (1.0 - t) + points_b * t
    a_f = img_a.astype(np.float32)
    b_f = img_b.astype(np.float32)

    warped_a = a_f.copy()
    warped_b = b_f.copy()
    for tri in triangles:
        dst = mean[tri]
        _paste_triangle(a_f, points_a[tri], dst, warped_a)
        _paste_triangle(b_f, points_b[tri], dst, warped_b)

    out = warped_a * (1.0 - t) + warped_b * t
    return np.clip(out, 0, 255).astype(np.uint8)


def _build_morph_map(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    triangles: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """构建“目标像素 → 源像素”的稠密坐标图（分段仿射）。"""
    map_x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    map_y = np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))
    for tri in triangles:
        src = src_pts[tri].astype(np.float32)
        dst = dst_pts[tri].astype(np.float32)
        x, y, w, h = cv2.boundingRect(dst)
        if w <= 0 or h <= 0:
            continue
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        matrix = cv2.getAffineTransform(dst, src)
        gx, gy = np.meshgrid(
            np.arange(x0, x1, dtype=np.float32),
            np.arange(y0, y1, dtype=np.float32),
        )
        sx = matrix[0, 0] * gx + matrix[0, 1] * gy + matrix[0, 2]
        sy = matrix[1, 0] * gx + matrix[1, 1] * gy + matrix[1, 2]
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        local = dst - np.array([x0, y0], dtype=np.float32)
        cv2.fillConvexPoly(mask, np.round(local).astype(np.int32), 255)
        inside = mask > 0
        map_x[y0:y1, x0:x1][inside] = sx[inside]
        map_y[y0:y1, x0:x1][inside] = sy[inside]
    return map_x, map_y


class MorphRenderer:
    """一段过渡的快速形变器。

    每个三角形网格只构建一次稠密坐标图；中间帧在“恒等图”和端点图之间
    线性插值，再用两次 ``cv2.remap`` 完成，比逐三角形 warpAffine 快一个数量级。
    """

    def __init__(
        self,
        img_a: np.ndarray,
        img_b: np.ndarray,
        points_a: np.ndarray,
        points_b: np.ndarray,
        triangles: np.ndarray,
    ) -> None:
        self.a = np.ascontiguousarray(img_a)
        self.b = np.ascontiguousarray(img_b)
        height, width = img_a.shape[:2]
        # A 在 t=1 时被拉到 B 的形状：目标 = B，源 = A
        self.map_a_x, self.map_a_y = _build_morph_map(
            points_a, points_b, triangles, width, height
        )
        # B 在 t=0 时被拉到 A 的形状：目标 = A，源 = B
        self.map_b_x, self.map_b_y = _build_morph_map(
            points_b, points_a, triangles, width, height
        )
        self.id_x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
        self.id_y = np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))

    def frame(self, t: float) -> np.ndarray:
        a = 1.0 - t
        mx = cv2.addWeighted(self.id_x, a, self.map_a_x, t, 0.0)
        my = cv2.addWeighted(self.id_y, a, self.map_a_y, t, 0.0)
        warped_a = cv2.remap(
            self.a, mx, my, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mx = cv2.addWeighted(self.map_b_x, a, self.id_x, t, 0.0)
        my = cv2.addWeighted(self.map_b_y, a, self.id_y, t, 0.0)
        warped_b = cv2.remap(
            self.b, mx, my, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return cv2.addWeighted(warped_a, a, warped_b, t, 0)


def _zoom_frame(frame: np.ndarray, factor: float) -> np.ndarray:
    """中心缓慢推近：factor=1 原图，1.06 放大 6%。"""
    if factor <= 1.0:
        return frame.copy()
    h, w = frame.shape[:2]
    nw = max(2, int(round(w / factor)))
    nh = max(2, int(round(h / factor)))
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    crop = frame[y0 : y0 + nh, x0 : x0 + nw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _wipe_frame(img_a: np.ndarray, img_b: np.ndarray, t: float) -> np.ndarray:
    """从左向右擦除：t=0 全是 A，t=1 全是 B。"""
    h, w = img_a.shape[:2]
    feather = max(2.0, w * 0.02)
    xs = np.arange(w, dtype=np.float32)[None, :, None]
    mask = np.clip((w * t - xs) / feather + 0.5, 0.0, 1.0)
    out = (
        img_a.astype(np.float32) * (1.0 - mask)
        + img_b.astype(np.float32) * mask
    )
    return out.astype(np.uint8)


def draw_date_label(frame: np.ndarray, text: str) -> None:
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75 * max(1.0, min(w, h) / 512.0)
    thickness = max(2, int(round(scale * 2.2)))
    margin = max(16, int(min(w, h) * 0.035))
    pad = max(10, int(12 * scale))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = margin, h - margin
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - pad, y - th - pad),
        (x + tw + pad, y + pad),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv2.putText(
        frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}
_FONT_PATHS = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def _label_font(size: int):
    """文件名可能是中文；OpenCV 的 Hershey 字体不支持，改用系统字体。"""
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    font = None
    for path in _FONT_PATHS:
        if os.path.isfile(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size)
        except TypeError:
            # Pillow < 9.2 的 load_default 不接受尺寸参数。
            font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _fit_label(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    stem, ext = os.path.splitext(text)
    if not stem:
        stem, ext = text, ""
    candidate = text
    while stem and draw.textlength(candidate, font=font) > max_width:
        stem = stem[:-1]
        candidate = stem + "…" + ext
    return candidate


def draw_name_label(frame: np.ndarray, text: str) -> None:
    """左上角画文件名（支持中文，超长自动截断）。"""
    h, w = frame.shape[:2]
    size = max(14, int(round(min(w, h) * 0.03)))
    font = _label_font(size)
    margin = max(12, int(min(w, h) * 0.03))
    pad = max(6, int(size * 0.45))
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(image)
    text = _fit_label(draw, text, font, int(w * 0.72))
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = margin, margin
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle(
        (x - pad, y - pad, x + tw + pad, y + th + pad * 2),
        fill=(0, 0, 0, 110),
    )
    od.text((x, y), text, font=font, fill=(255, 255, 255, 255), anchor="lt")
    composed = Image.alpha_composite(image, overlay).convert("RGB")
    frame[:] = cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


class FFmpegWriter:
    """把 BGR 帧通过管道写给 ffmpeg。

    输出目录可能是中文路径：ffmpeg 进程的 cwd 设为目录，传入的文件名保持纯 ASCII，
    结束时再用 Python 的 os.replace 改成用户要的中文文件名，绕开 Windows 路径编码问题。
    """

    def __init__(
        self,
        output_path: str,
        size,
        fps: int,
        encoder: tuple[str, list[str]] | None = None,
    ) -> None:
        if isinstance(size, int):
            out_w = out_h = size
        else:
            out_w, out_h = int(size[0]), int(size[1])
        codec, codec_args = encoder or resolve_encoder("auto")
        self.encoder = codec
        ffmpeg = config.ffmpeg_path()
        if not ffmpeg:
            raise RuntimeError(
                "未找到 ffmpeg：请把 ffmpeg.exe 放到 bin/ 目录，"
                "或安装 ffmpeg 并加入 PATH。"
            )
        self.output_path = os.path.abspath(output_path)
        out_dir = os.path.dirname(self.output_path)
        os.makedirs(out_dir, exist_ok=True)
        self._tmp_name = f".gytmp_{uuid.uuid4().hex}.mp4"
        self._tmp_path = os.path.join(out_dir, self._tmp_name)
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            codec,
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            self._tmp_name,
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            cwd=out_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
        self._closed = False

    def write(self, frame: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("ffmpeg 管道已关闭")
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> str:
        if self._closed:
            return self.output_path
        self._closed = True
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr = b""
        if self._proc.stderr is not None:
            stderr = self._proc.stderr.read()
        code = self._proc.wait()
        if code != 0:
            try:
                os.remove(self._tmp_path)
            except OSError:
                pass
            message = stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg 编码失败（{code}）：\n{message}")
        os.replace(self._tmp_path, self.output_path)
        return self.output_path

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        self._proc.terminate()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        try:
            os.remove(self._tmp_path)
        except OSError:
            pass


def render_video(
    items: list[SequenceItem],
    output_path: str,
    *,
    effect: str = "morph",
    frame_mode: str = "whole",
    encode_mode: str = "auto",
    fps: int = config.VIDEO_FPS,
    hold_seconds: float = config.DEFAULT_HOLD_SECONDS,
    transition_seconds: float = config.DEFAULT_TRANSITION_SECONDS,
    show_date: bool = True,
    show_filename: bool = False,
    size: int | tuple[int, int] | None = None,
    progress: Callable[[int, str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    engine: FaceEngine | None = None,
) -> dict:
    if not items:
        raise ValueError("没有可用的照片，无法生成视频。")
    if effect not in ("morph", "fade", "zoom", "wipe", "average"):
        raise ValueError(f"未知的视频效果：{effect}")
    if frame_mode not in ("whole", "whole_overlay", "face"):
        raise ValueError(f"未知的画面范围：{frame_mode}")
    encoder = resolve_encoder(encode_mode)

    if frame_mode in ("whole", "whole_overlay"):
        canvas = (int(config.WHOLE_VIDEO_SIZE[0]), int(config.WHOLE_VIDEO_SIZE[1]))
        whole = True
    else:
        side = int(size or config.VIDEO_SIZE)
        canvas = (side, side)
        whole = False
    overlay = frame_mode == "whole_overlay"

    engine = engine or FaceEngine()
    want_morph = effect == "morph"
    is_average = effect == "average"

    # 第一阶段：每张照片独立对齐，顺便算 68 点和（叠加式）有效区域。
    # 先不叠加，是为了能对整段序列统一做肤色归一化。
    total_prep = len(items)
    frames: list[np.ndarray] = []
    masks: list[np.ndarray | None] = []
    landmarks: list[np.ndarray | None] = []
    for i, item in enumerate(items):
        if cancel and cancel():
            raise InterruptedError("已取消")
        img = engine.load_image(item.photo.path)
        if whole:
            frame, matrix = engine.align_whole(img, item.face, size=canvas)
        else:
            frame, matrix = engine.align_face(img, item.face, size=canvas[0])

        mask = None
        if overlay:
            mask = cv2.warpAffine(
                np.ones(img.shape[:2], dtype=np.float32),
                matrix,
                (canvas[0], canvas[1]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            # 用 uint8 存有效区域：叠加式照片多时能省 3/4 内存。
            mask = np.round(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)

        pts68 = None
        if want_morph:
            pts68 = engine.landmarks68(img, item.face.bbox)
            if pts68 is not None:
                pts68 = cv2.transform(
                    pts68.reshape(1, -1, 2), matrix
                ).reshape(-1, 2)
                pts68[:, 0] = np.clip(pts68[:, 0], 0, canvas[0] - 1)
                pts68[:, 1] = np.clip(pts68[:, 1], 0, canvas[1] - 1)
                pts68 = pts68.astype(np.float32)
                if not landmarks_plausible(pts68):
                    pts68 = None
        frames.append(frame)
        masks.append(mask)
        landmarks.append(pts68)
        if progress:
            progress(
                int((i + 1) / total_prep * 15),
                f"对齐人脸 {i + 1}/{total_prep}",
            )

    # 肤色归一化：把每张脸的颜色向序列中位数靠拢，过渡时不会一帧亮一帧暗。
    if want_morph:
        valid = [i for i, pts in enumerate(landmarks) if pts is not None]
        if len(valid) >= 2:
            normalized = normalize_colors(
                [frames[i] for i in valid],
                [landmarks[i] for i in valid],
                strength=config.MORPH_COLOR_STRENGTH,
            )
            for i, frame in zip(valid, normalized):
                frames[i] = frame

    # 第二阶段（叠加式）：新照片贴在上一次的对齐合成图上，
    # 只覆盖新照片自身的区域，周围保留之前照片。
    aligned = frames
    if overlay:
        aligned = []
        overlay_prev: np.ndarray | None = None
        for frame, mask in zip(frames, masks):
            if overlay_prev is not None and mask is not None:
                w = mask.astype(np.float32) / 255.0
                frame = cv2.blendLinear(frame, overlay_prev, w, 1.0 - w)
                # 给新照片加一圈白边，接近 face-movie 的 -border 效果。
                inner = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
                ring = (mask > 0) & (inner == 0)
                frame[ring] = (255, 255, 255)
            aligned.append(frame)
            overlay_prev = frame
        del frames

    hold_frames = max(1, int(round(hold_seconds * fps)))
    trans_frames = max(2, int(round(transition_seconds * fps)))
    avg_hold_frames = max(hold_frames, fps * 2)
    n = len(items)
    total_frames = n * hold_frames + (n - 1) * trans_frames
    if n == 1:
        total_frames = max(total_frames, fps * 2)
    if is_average:
        total_frames += trans_frames + avg_hold_frames

    writer = FFmpegWriter(output_path, canvas, fps, encoder=encoder)
    written = 0
    morph_pairs = 0
    fade_pairs = 0

    def emit() -> None:
        if progress:
            pct = 15 + int(written / max(total_frames, 1) * 85)
            progress(min(pct, 100), f"渲染 {written}/{total_frames} 帧")

    try:
        for i, item in enumerate(items):
            repeats = max(hold_frames, fps * 2) if n == 1 else hold_frames
            if effect == "zoom":
                for k in range(repeats):
                    if cancel and cancel():
                        raise InterruptedError("已取消")
                    factor = 1.0 + 0.06 * (k / max(repeats - 1, 1))
                    frame = _zoom_frame(aligned[i], factor)
                    if show_date:
                        draw_date_label(frame, item.date_label)
                    if show_filename:
                        draw_name_label(frame, os.path.basename(item.photo.path))
                    writer.write(frame)
                    written += 1
                    if written % 5 == 0:
                        emit()
            else:
                held = aligned[i].copy()
                if show_date:
                    draw_date_label(held, item.date_label)
                if show_filename:
                    draw_name_label(held, os.path.basename(item.photo.path))
                for _ in range(repeats):
                    if cancel and cancel():
                        raise InterruptedError("已取消")
                    writer.write(held)
                    written += 1
                    if written % 5 == 0:
                        emit()

            if i >= n - 1:
                continue

            pts_a = landmarks[i]
            pts_b = landmarks[i + 1]
            use_morph = want_morph and pts_a is not None and pts_b is not None
            if use_morph:
                # face-movie 风格：68 点 + 8 个画面锚点做三角剖分形变。
                # 锚点让背景/身体跟着脸一起形变，避免凸包外的交叉溶解重影。
                pa = extend_landmarks(pts_a, canvas[0], canvas[1])
                pb = extend_landmarks(pts_b, canvas[0], canvas[1])
                triangles = build_triangles(
                    (pa + pb) / 2.0, canvas[0], canvas[1]
                )
                use_morph = len(triangles) > 16
            if use_morph:
                morph_pairs += 1
                renderer = MorphRenderer(
                    aligned[i], aligned[i + 1], pa, pb, triangles
                )
            else:
                fade_pairs += 1

            overlay_w = overlay_w_inv = None
            if overlay and use_morph and masks[i + 1] is not None:
                # 权重只算一次；逐帧用 cv2.blendLinear（比 numpy 逐像素混合快十几倍）。
                overlay_w = masks[i + 1].astype(np.float32) / 255.0
                overlay_w_inv = 1.0 - overlay_w

            for k in range(1, trans_frames + 1):
                if cancel and cancel():
                    raise InterruptedError("已取消")
                t = k / (trans_frames + 1)
                if use_morph:
                    frame = renderer.frame(t)
                    if overlay_w is not None:
                        # 叠加式：只在下一张照片覆盖的区域做形变，
                        # 其余部分保持已经累积的背景，避免整幅画面半透明重影。
                        frame = cv2.blendLinear(
                            frame, aligned[i], overlay_w, overlay_w_inv
                        )
                    # 过渡帧轻微模糊，弱化两张脸叠加的硬边/重影；再锐化找回细节。
                    sigma = max(0.5, min(frame.shape[:2]) * 0.0011)
                    frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma)
                    frame = unsharp_mask(frame, config.MORPH_UNSHARP_AMOUNT)
                elif effect == "wipe":
                    frame = _wipe_frame(aligned[i], aligned[i + 1], t)
                else:
                    frame = cv2.addWeighted(aligned[i], 1.0 - t, aligned[i + 1], t, 0)
                writer.write(frame)
                written += 1
                if written % 5 == 0:
                    emit()

        if is_average:
            if cancel and cancel():
                raise InterruptedError("已取消")
            average = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.uint8)
            for k in range(1, trans_frames + 1):
                if cancel and cancel():
                    raise InterruptedError("已取消")
                t = k / (trans_frames + 1)
                frame = cv2.addWeighted(aligned[-1], 1.0 - t, average, t, 0)
                writer.write(frame)
                written += 1
                if written % 5 == 0:
                    emit()
            avg_frame = average.copy()
            if show_date:
                draw_date_label(avg_frame, "AVERAGE")
            for _ in range(avg_hold_frames):
                if cancel and cancel():
                    raise InterruptedError("已取消")
                writer.write(avg_frame)
                written += 1
                if written % 5 == 0:
                    emit()
            fade_pairs += 1
        out = writer.close()
    except BaseException:
        writer.abort()
        raise

    if progress:
        progress(100, "视频生成完成")
    return {
        "frames": written,
        "photos": n,
        "morph_pairs": morph_pairs,
        "fade_pairs": fade_pairs,
        "seconds": round(written / fps, 2),
        "output": out,
        "frame_mode": frame_mode,
        "size": f"{canvas[0]}x{canvas[1]}",
        "encoder": writer.encoder,
        "encode_mode": encode_mode,
        "effect": effect,
    }
