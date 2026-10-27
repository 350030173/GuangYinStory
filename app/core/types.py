from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class Face:
    """一张照片里的某张脸。"""

    bbox: tuple[float, float, float, float]  # x, y, w, h（检测图坐标）
    points5: np.ndarray  # 5x2：左眼、右眼、鼻尖、左嘴角、右嘴角（按 x 排序）
    points5_raw: np.ndarray  # 5x2：YuNet 原始顺序（右眼、左眼、鼻、右嘴角、左嘴角）
    score: float
    embedding: np.ndarray  # 128 维，已归一化
    width: int = 0  # 检测图尺寸，用于面积占比
    height: int = 0
    quality: float = 0.0
    sharpness: float = 0.0
    area_ratio: float = 0.0
    roll_deg: float = 0.0
    cluster_id: int = -1

    @property
    def area(self) -> float:
        return float(self.bbox[2] * self.bbox[3])


@dataclass
class Photo:
    path: str
    width: int
    height: int
    faces: list[Face] = field(default_factory=list)
    date: datetime | None = None
    date_source: str = ""
    date_granularity: str = "day"  # day | month | year
    mtime: float = 0.0
    size_bytes: int = 0


@dataclass
class SequenceItem:
    photo: Photo
    face: Face
    quality: float

    @property
    def date(self) -> datetime | None:
        return self.photo.date

    @property
    def date_source(self) -> str:
        return self.photo.date_source

    @property
    def granularity(self) -> str:
        return self.photo.date_granularity

    @property
    def date_label(self) -> str:
        d = self.date
        if d is None:
            return "日期未知"
        if self.granularity == "year":
            return f"{d.year}"
        if self.granularity == "month":
            return f"{d.year}-{d.month:02d}"
        return f"{d.year}-{d.month:02d}-{d.day:02d}"

    @property
    def date_key(self) -> tuple[int, ...] | None:
        d = self.date
        if d is None:
            return None
        if self.granularity == "year":
            return (d.year,)
        if self.granularity == "month":
            return (d.year, d.month)
        return (d.year, d.month, d.day)


@dataclass
class ClusterInfo:
    id: int
    photo_count: int
    face_count: int
    representative_face: Face | None
    representative_photo: Photo | None
    avg_quality: float
