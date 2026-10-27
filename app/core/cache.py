"""分析结果持久化：SQLite + 压缩 JSON。

每个文件夹一张表记录，照片以 (folder, path) 为主键；重新分析时只 upsert
新增/变化的照片。人脸特征、5 点、质量分都会保存，下次打开无需重新检测。
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import zlib
from datetime import datetime

import numpy as np

from .. import config
from .types import Face, Photo

CACHE_VERSION = 1
DB_PATH = config.CACHE_DB


def folder_key(folder: str) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _face_to_dict(face: Face) -> dict:
    return {
        "bbox": [float(v) for v in face.bbox],
        "points5": np.asarray(face.points5, dtype=np.float32).tolist(),
        "points5_raw": np.asarray(face.points5_raw, dtype=np.float32).tolist(),
        "score": float(face.score),
        "embedding": np.asarray(face.embedding, dtype=np.float32).tolist(),
        "width": int(face.width),
        "height": int(face.height),
        "quality": float(face.quality),
        "sharpness": float(face.sharpness),
        "area_ratio": float(face.area_ratio),
        "roll_deg": float(face.roll_deg),
    }


def _face_from_dict(data: dict) -> Face:
    embedding = np.asarray(data["embedding"], dtype=np.float32).reshape(-1)
    if embedding.size != 128:
        raise ValueError("缓存中的人脸特征维度不正确")
    points5 = np.asarray(data["points5"], dtype=np.float32).reshape(5, 2)
    points5_raw = np.asarray(data["points5_raw"], dtype=np.float32).reshape(5, 2)
    bbox = tuple(float(v) for v in data["bbox"])
    if len(bbox) != 4:
        raise ValueError("缓存中的人脸框不正确")
    return Face(
        bbox=bbox,  # type: ignore[arg-type]
        points5=points5,
        points5_raw=points5_raw,
        score=float(data.get("score", 0.0)),
        embedding=embedding,
        width=int(data.get("width", 0)),
        height=int(data.get("height", 0)),
        quality=float(data.get("quality", 0.0)),
        sharpness=float(data.get("sharpness", 0.0)),
        area_ratio=float(data.get("area_ratio", 0.0)),
        roll_deg=float(data.get("roll_deg", 0.0)),
    )


def photo_to_payload(photo: Photo) -> bytes:
    data = {
        "width": int(photo.width),
        "height": int(photo.height),
        "date": photo.date.isoformat() if photo.date else None,
        "date_source": photo.date_source,
        "date_granularity": photo.date_granularity,
        "faces": [_face_to_dict(f) for f in photo.faces],
    }
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return zlib.compress(raw, 6)


def photo_from_payload(path: str, blob: bytes) -> Photo:
    data = json.loads(zlib.decompress(blob).decode("utf-8"))
    date = (
        datetime.fromisoformat(data["date"]) if data.get("date") else None
    )
    return Photo(
        path=path,
        width=int(data.get("width", 0)),
        height=int(data.get("height", 0)),
        faces=[_face_from_dict(f) for f in data.get("faces", [])],
        date=date,
        date_source=str(data.get("date_source", "")),
        date_granularity=str(data.get("date_granularity", "day")),
    )


class AnalysisCache:
    def __init__(self, db_path: str | os.PathLike | None = None) -> None:
        self.db_path = str(db_path or DB_PATH)
        parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS photos (
                folder TEXT NOT NULL,
                path TEXT NOT NULL,
                mtime REAL NOT NULL,
                size_bytes INTEGER NOT NULL,
                payload BLOB NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (folder, path)
            );
            CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder);
            """
        )
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key='version'"
        ).fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES('version', ?)",
                (str(CACHE_VERSION),),
            )
        elif row[0] != str(CACHE_VERSION):
            # 结构或算法变化：旧缓存整体作废，下次重新分析。
            self.conn.execute("DELETE FROM photos")
            self.conn.execute(
                "UPDATE meta SET value=? WHERE key='version'",
                (str(CACHE_VERSION),),
            )
        self.conn.commit()

    def load(self, folder: str) -> list[Photo]:
        key = folder_key(folder)
        rows = self.conn.execute(
            "SELECT path, mtime, size_bytes, payload FROM photos WHERE folder=?",
            (key,),
        ).fetchall()
        photos: list[Photo] = []
        bad: list[str] = []
        for path, mtime, size_bytes, blob in rows:
            try:
                photo = photo_from_payload(path, blob)
                photo.mtime = float(mtime)
                photo.size_bytes = int(size_bytes)
                photos.append(photo)
            except Exception:
                bad.append(path)
        if bad:
            self.conn.executemany(
                "DELETE FROM photos WHERE folder=? AND path=?",
                [(key, p) for p in bad],
            )
            self.conn.commit()
        return photos

    def entries(self, folder: str) -> dict[str, tuple[float, int]]:
        key = folder_key(folder)
        rows = self.conn.execute(
            "SELECT path, mtime, size_bytes FROM photos WHERE folder=?", (key,)
        )
        return {p: (float(m), int(s)) for p, m, s in rows}

    def save(self, folder: str, photos: list[Photo]) -> int:
        key = folder_key(folder)
        now = time.time()
        rows = []
        for photo in photos:
            try:
                st = os.stat(photo.path)
            except OSError:
                continue
            rows.append(
                (
                    key,
                    photo.path,
                    float(st.st_mtime),
                    int(st.st_size),
                    photo_to_payload(photo),
                    now,
                )
            )
        if rows:
            self.conn.executemany(
                """
                INSERT INTO photos(folder, path, mtime, size_bytes, payload, updated_at)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(folder, path) DO UPDATE SET
                    mtime=excluded.mtime,
                    size_bytes=excluded.size_bytes,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
            self.conn.commit()
        return len(rows)

    def remove_missing(self, folder: str, existing_paths: set[str]) -> int:
        key = folder_key(folder)
        rows = self.conn.execute(
            "SELECT path FROM photos WHERE folder=?", (key,)
        ).fetchall()
        missing = [(key, p) for (p,) in rows if p not in existing_paths]
        if missing:
            self.conn.executemany(
                "DELETE FROM photos WHERE folder=? AND path=?", missing
            )
            self.conn.commit()
        return len(missing)

    def clear(self, folder: str) -> None:
        self.conn.execute("DELETE FROM photos WHERE folder=?", (folder_key(folder),))
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def __enter__(self) -> "AnalysisCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
