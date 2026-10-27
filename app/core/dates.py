"""从文件名、EXIF、文件时间推断照片日期。

日期精度会保留为 day / month / year，"同一天只保留一张" 会按这个精度分组：
文件名只有年月时，就按年月去重，不会误把不同月份合并。
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image

_YEAR = r"(?P<year>19\d{2}|20\d{2})"
_MONTH = r"(?P<month>0?[1-9]|1[0-2])"
_DAY = r"(?P<day>0?[1-9]|[12]\d|3[01])"

_FULL_RE = re.compile(
    rf"(?<![0-9A-Za-z]){_YEAR}(?:[-_.:/ ]?{_MONTH}(?:[-_.:/ ]?{_DAY})?)?(?![0-9A-Za-z])"
)
_YEAR_ONLY_RE = re.compile(r"(?<![0-9A-Za-z])(?P<year>19\d{2}|20\d{2})(?![0-9A-Za-z])")

METHODS: list[tuple[str, str]] = [
    ("smart", "智能（文件名 → EXIF → 修改时间）"),
    ("filename", "文件名中的日期"),
    ("exif", "EXIF 拍摄时间"),
    ("ctime", "文件创建时间"),
    ("mtime", "文件修改时间"),
]

_SOURCE_LABEL = {
    "filename": "文件名",
    "exif": "EXIF",
    "ctime": "文件创建",
    "mtime": "文件修改",
}


def parse_filename_date(name: str) -> tuple[datetime, str] | None:
    stem = Path(name).stem
    m = _FULL_RE.search(stem)
    if not m:
        m = _YEAR_ONLY_RE.search(stem)
        if not m:
            return None
        return datetime(int(m.group("year")), 1, 1), "year"

    year = int(m.group("year"))
    month_s = m.group("month")
    day_s = m.group("day")
    if not month_s:
        return datetime(year, 1, 1), "year"
    month = int(month_s)
    if not day_s:
        return datetime(year, month, 1), "month"
    day = int(day_s)
    try:
        return datetime(year, month, day), "day"
    except ValueError:
        # 例如 2 月 30 日：退回到月份精度。
        return datetime(year, month, 1), "month"


def _parse_exif_value(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    text = str(value).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def exif_datetime(path: str | Path) -> datetime | None:
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            candidates: list[object] = []
            ifd = {}
            try:
                ifd = exif.get_ifd(ExifTags.IFD.Exif)
            except Exception:
                pass
            for tag in (36867, 36868):  # DateTimeOriginal / DateTimeDigitized
                candidates.append(ifd.get(tag))
            for tag in (36867, 36868, 306):
                candidates.append(exif.get(tag))
            for value in candidates:
                dt = _parse_exif_value(value)
                if dt is not None:
                    return dt
    except Exception:
        return None
    return None


def _file_time(path: str, creation: bool) -> datetime | None:
    try:
        st = os.stat(path)
        ts = st.st_ctime if creation else st.st_mtime
        return datetime.fromtimestamp(ts)
    except OSError:
        return None


def resolve_date(path: str, method: str = "smart") -> tuple[datetime | None, str, str]:
    """返回 (日期, 来源标签, 精度)。精度为 day / month / year。"""
    chains = {
        "smart": ["filename", "exif", "mtime", "ctime"],
        "filename": ["filename", "exif", "mtime", "ctime"],
        "exif": ["exif", "filename", "mtime", "ctime"],
        "ctime": ["ctime", "mtime", "filename", "exif"],
        "mtime": ["mtime", "ctime", "filename", "exif"],
    }

    for source in chains.get(method, chains["smart"]):
        if source == "filename":
            parsed = parse_filename_date(os.path.basename(path))
            if parsed is not None:
                return parsed[0], _SOURCE_LABEL["filename"], parsed[1]
        elif source == "exif":
            dt = exif_datetime(path)
            if dt is not None:
                return dt, _SOURCE_LABEL["exif"], "day"
        elif source == "ctime":
            dt = _file_time(path, creation=True)
            if dt is not None:
                return dt, _SOURCE_LABEL["ctime"], "day"
        elif source == "mtime":
            dt = _file_time(path, creation=False)
            if dt is not None:
                return dt, _SOURCE_LABEL["mtime"], "day"
    return None, "未知", "day"
