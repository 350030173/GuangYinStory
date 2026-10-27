"""选片：参考照片匹配、按人物聚类筛选、日期排序与同日去重。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .dates import resolve_date
from .types import Face, Photo, SequenceItem


@lru_cache(maxsize=100_000)
def _resolve_cached(path: str, method: str):
    return resolve_date(path, method)


def assign_dates(photos: list[Photo], method: str = "smart") -> None:
    for photo in photos:
        photo.date, photo.date_source, photo.date_granularity = _resolve_cached(
            photo.path, method
        )


def match_reference(
    photos: list[Photo], ref_embeddings: list[np.ndarray], threshold: float
) -> list[SequenceItem]:
    """每张照片取与参考照片最像的那张脸；多张参考照片取最大相似度。"""
    if not ref_embeddings:
        return []
    refs = np.asarray(ref_embeddings)
    items: list[SequenceItem] = []
    for photo in photos:
        best_face: Face | None = None
        best_sim = -1.0
        for face in photo.faces:
            sim = float(np.max(refs @ face.embedding))
            if sim > best_sim:
                best_sim = sim
                best_face = face
        if best_face is not None and best_sim >= threshold:
            items.append(
                SequenceItem(photo=photo, face=best_face, quality=best_face.quality)
            )
    return items


def match_cluster(photos: list[Photo], cluster_id: int) -> list[SequenceItem]:
    items: list[SequenceItem] = []
    for photo in photos:
        faces = [f for f in photo.faces if f.cluster_id == cluster_id]
        if not faces:
            continue
        best = max(faces, key=lambda f: f.quality)
        items.append(SequenceItem(photo=photo, face=best, quality=best.quality))
    return items


PERIOD_LABELS = {
    "none": "不去重",
    "day": "同一天只保留最清晰的一张",
    "week": "同一周只保留最清晰的一张",
    "month": "同一月只保留最清晰的一张",
    "season": "同一季只保留最清晰的一张",
    "year": "同一年只保留最清晰的一张",
}

PERIOD_SHORT = {
    "none": "",
    "day": "同日",
    "week": "同周",
    "month": "同月",
    "season": "同季",
    "year": "同年",
}


def _period_key(item: SequenceItem, period: str):
    """返回该照片在指定粒度下的分组键；日期精度不够时返回 None（不参与去重）。"""
    d = item.date
    if d is None:
        return None
    g = item.granularity
    if period == "day":
        if g != "day":
            return None
        return ("day", d.year, d.month, d.day)
    if period == "week":
        # ISO 周（周一到周日）；只有精确到日才能判断周。
        if g != "day":
            return None
        iso = d.isocalendar()
        return ("week", iso.year, iso.week)
    if period == "month":
        if g not in ("day", "month"):
            return None
        return ("month", d.year, d.month)
    if period == "season":
        # 一季度：1-3 月，二季度：4-6 月，三季度：7-9 月，四季度：10-12 月。
        if g not in ("day", "month"):
            return None
        return ("season", d.year, (d.month - 1) // 3)
    if period == "year":
        return ("year", d.year)
    return None


def dedupe_period(
    items: list[SequenceItem], period: str = "day"
) -> tuple[list[SequenceItem], int]:
    """按指定粒度（天/周/月/季/年）只留质量最高的一张。

    日期精度不足以判断该粒度时（例如文件名只有年份却要求“同一周”），照片保持原样。
    “日期未知”的照片也全部保留。
    """
    if period in ("", None, "none"):
        return items, 0
    best: dict[tuple, SequenceItem] = {}
    kept: list[SequenceItem] = []
    for item in items:
        key = _period_key(item, period)
        if key is None:
            kept.append(item)
            continue
        prev = best.get(key)
        if prev is None or (item.quality, item.face.area) > (
            prev.quality,
            prev.face.area,
        ):
            best[key] = item
    removed = len(items) - len(kept) - len(best)
    return kept + list(best.values()), removed


def dedupe_same_day(items: list[SequenceItem]) -> tuple[list[SequenceItem], int]:
    """兼容旧调用：按天去重。"""
    return dedupe_period(items, "day")


def sort_items(items: list[SequenceItem]) -> list[SequenceItem]:
    return sorted(
        items,
        key=lambda it: (
            it.date is None,
            it.date,
            it.photo.path.lower(),
        ),
    )


def build_sequence(
    photos: list[Photo],
    *,
    date_method: str = "smart",
    mode: str = "reference",
    ref_embeddings: list[np.ndarray] | None = None,
    match_threshold: float = 0.36,
    cluster_id: int | None = None,
    dedupe: str | bool = "day",
) -> tuple[list[SequenceItem], int]:
    """返回 (按时间排序的照片序列, 去重掉的数量)。

    ``dedupe`` 可以是 ``none`` / ``day`` / ``week`` / ``month`` / ``season`` / ``year``；
    为了兼容旧调用，``True`` 等同 ``day``，``False`` 等同 ``none``。
    """
    assign_dates(photos, date_method)
    if mode == "cluster":
        if cluster_id is None:
            return [], 0
        items = match_cluster(photos, cluster_id)
    else:
        items = match_reference(photos, ref_embeddings or [], match_threshold)

    if dedupe is True:
        period = "day"
    elif dedupe is False or dedupe is None:
        period = "none"
    else:
        period = str(dedupe)
    if period not in PERIOD_LABELS:
        period = "day"

    removed = 0
    if period != "none":
        items, removed = dedupe_period(items, period)
    return sort_items(items), removed
