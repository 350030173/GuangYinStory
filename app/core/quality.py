"""人脸质量评分：越清晰、越大、越正脸，分数越高。

“同一天只保留一张”用它来挑最好的一张，权重最大的是清晰度。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .types import Face


def face_quality(aligned_bgr: np.ndarray, face: Face) -> tuple[float, float, float, float]:
    """返回 (综合质量 0~1, 清晰度, 面积占比, 滚转角)。"""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if face.width and face.height:
        area_ratio = float(face.bbox[2] * face.bbox[3] / (face.width * face.height))
    else:
        area_ratio = 0.0

    p = face.points5
    eye_l, eye_r, nose = p[0], p[1], p[2]
    eye_vec = eye_r - eye_l
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6
    roll = math.degrees(math.atan2(float(eye_vec[1]), float(eye_vec[0])))
    eye_mid = (eye_l + eye_r) / 2.0
    yaw = abs(float(nose[0] - eye_mid[0])) / eye_dist

    frontality = max(0.0, 1.0 - abs(roll) / 35.0) * max(
        0.0, 1.0 - min(yaw / 0.35, 1.0)
    )

    sharp_n = min(math.log1p(max(sharpness, 0.0)) / math.log1p(2500.0), 1.0)
    size_n = min(area_ratio / 0.06, 1.0)
    score_n = max(0.0, min((face.score - 0.5) / 0.5, 1.0))

    quality = (
        0.45 * sharp_n
        + 0.25 * size_n
        + 0.15 * score_n
        + 0.15 * frontality
    )
    return float(max(0.0, min(quality, 1.0))), sharpness, area_ratio, roll
