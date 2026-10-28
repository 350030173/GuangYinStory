"""形变预处理：相似变换、全画面三角剖分点、光照归一化与锐化。

这里只放与 UI / ffmpeg 无关的纯图像函数，方便单元测试。
"""

from __future__ import annotations

import cv2
import numpy as np


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """最小二乘相似变换（缩放 + 旋转 + 平移），返回 2x3 矩阵。

    与 ``cv2.estimateAffinePartial2D`` 等价，但用 Procrustes 直接求解：
    点很少（3 个）时更稳定，也不会因为 LMEDS 随机采样而抖动。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or len(src) < 2:
        return None
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    s_src = np.sqrt(((src - c_src) ** 2).sum(axis=1).mean())
    s_dst = np.sqrt(((dst - c_dst) ** 2).sum(axis=1).mean())
    if s_src < 1e-6 or s_dst < 1e-6:
        return None
    a = (src - c_src) / s_src
    b = (dst - c_dst) / s_dst
    u, _, vt = np.linalg.svd(a.T @ b)
    # 行向量约定下 b ≈ a @ r；OpenCV 用列向量，转置后才是 warpAffine 的矩阵。
    r = (u @ vt).T
    if np.linalg.det(r) < 0:
        # 点集里混入了镜像/误检：翻转最后一个奇异向量，避免出现镜像变换。
        vt[-1, :] *= -1.0
        r = (u @ vt).T
    scale = s_dst / s_src
    matrix = np.empty((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * r
    matrix[:, 2] = c_dst - scale * (r @ c_src)
    return matrix


def boundary_points(width: int, height: int) -> np.ndarray:
    """画面的 8 个锚点：四角 + 四边中点。

    和 face-movie 一样，把它们加进三角剖分，让背景跟着脸一起形变，
    而不是只在脸凸包里形变、凸包外做交叉溶解（那样会出现重影和硬边）。
    """
    w = max(int(width), 3)
    h = max(int(height), 3)
    return np.array(
        [
            (1, 1),
            (w - 2, 1),
            (1, h - 2),
            (w - 2, h - 2),
            ((w - 1) // 2, 1),
            (1, (h - 1) // 2),
            ((w - 1) // 2, h - 2),
            ((w - 1) // 2, (h - 1) // 2),
        ],
        dtype=np.float32,
    )


def extend_landmarks(pts68: np.ndarray, width: int, height: int) -> np.ndarray:
    """68 点 + 8 个画面锚点，共 76 个形变控制点。"""
    pts = np.asarray(pts68, dtype=np.float32).reshape(-1, 2)
    return np.vstack([pts, boundary_points(width, height)])


def landmarks_plausible(pts68: np.ndarray, min_eye_dist: float = 6.0) -> bool:
    """粗略检查 68 点是否像一张正脸。

    LBF 在侧脸/低分辨率上偶尔会给出完全错位的点；这种帧做形变会撕裂画面，
    不如直接回退成淡入淡出。这里只做很保守的几何检查，尽量不误杀。
    """
    pts = np.asarray(pts68, dtype=np.float64)
    if pts.shape != (68, 2) or not np.isfinite(pts).all():
        return False
    eye_l = pts[[36, 37, 38, 39, 40, 41]].mean(axis=0)
    eye_r = pts[[42, 43, 44, 45, 46, 47]].mean(axis=0)
    nose = pts[30]
    mouth = pts[48:68].mean(axis=0)
    eye_vec = eye_r - eye_l
    d2 = float(eye_vec @ eye_vec)
    if d2 < min_eye_dist * min_eye_dist:
        return False
    # 图像坐标 y 向下：鼻子、嘴应依次在两眼连线的下方。
    def cross(v: np.ndarray) -> float:
        return float(eye_vec[0] * v[1] - eye_vec[1] * v[0])

    nose_cross = cross(nose - eye_l)
    mouth_cross = cross(mouth - eye_l)
    return nose_cross > 0.02 * d2 and mouth_cross > nose_cross


def face_mask(shape, pts68: np.ndarray, dilate_ratio: float = 0.03) -> np.ndarray:
    """68 点凸包（稍微外扩）作为肤色统计区域。"""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(np.asarray(pts68, dtype=np.int32).reshape(-1, 1, 2))
    cv2.fillConvexPoly(mask, hull, 255)
    k = int(max(h, w) * dilate_ratio) * 2 + 1
    if k > 1:
        mask = cv2.dilate(mask, np.ones((k, k), dtype=np.uint8))
    return mask


def _lab_stats(img: np.ndarray, mask: np.ndarray):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    pixels = lab[mask > 0]
    if pixels.size == 0:
        return None
    return pixels.mean(axis=0), pixels.std(axis=0)


def normalize_colors(
    frames: list[np.ndarray],
    points: list[np.ndarray],
    strength: float = 0.5,
) -> list[np.ndarray]:
    """把每张对齐图的人脸肤色向序列中位数靠拢（Reinhard LAB 颜色迁移）。

    只在人脸凸包附近做局部迁移，背景保持原样；strength 控制迁移强度。
    """
    if strength <= 0 or len(frames) < 2:
        return frames
    masks = [face_mask(f.shape, p) for f, p in zip(frames, points)]
    stats = []
    for frame, mask in zip(frames, masks):
        s = _lab_stats(frame, mask)
        if s is None:
            return frames
        stats.append(s)

    ref_mean = np.median(np.stack([s[0] for s in stats]), axis=0)
    ref_std = np.median(np.stack([s[1] for s in stats]), axis=0)

    out = []
    for frame, mask in zip(frames, masks):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_mean, src_std = _lab_stats(frame, mask)
        ratio = np.clip(ref_std / np.maximum(src_std, 1e-3), 0.75, 1.33)
        scale = 1.0 + strength * (ratio - 1.0)
        target = (lab - src_mean) * scale + ref_mean
        soft = cv2.GaussianBlur(
            mask.astype(np.float32) / 255.0,
            (0, 0),
            max(2.0, min(frame.shape[:2]) * 0.01),
        )
        soft = (soft * strength)[..., None]
        blended = lab * (1.0 - soft) + target * soft
        out.append(
            cv2.cvtColor(
                np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
            )
        )
    return out


def unsharp_mask(img: np.ndarray, amount: float = 0.25, radius: float = 1.1) -> np.ndarray:
    """轻度锐化，找回形变重采样丢掉的细节。"""
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
