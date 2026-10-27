from datetime import datetime

import numpy as np

from app.core.cache import AnalysisCache
from app.core.clustering import cluster_faces
from app.core.dates import parse_filename_date
from app.core.selection import dedupe_period, dedupe_same_day, sort_items
from app.core.types import Face, Photo, SequenceItem


def make_item(name, date, granularity, quality):
    face = Face(
        bbox=(0, 0, 10, 10),
        points5=np.zeros((5, 2), np.float32),
        points5_raw=np.zeros((5, 2), np.float32),
        score=0.9,
        embedding=np.zeros(128, np.float32),
        quality=quality,
    )
    photo = Photo(
        path=name,
        width=100,
        height=100,
        faces=[face],
        date=date,
        date_source="测试",
        date_granularity=granularity,
    )
    return SequenceItem(photo=photo, face=face, quality=quality)


def test_parse_filename_date():
    cases = {
        "2000_01.jpg": (datetime(2000, 1, 1), "month"),
        "2001:05.jpg": (datetime(2001, 5, 1), "month"),
        "2002.jpg": (datetime(2002, 1, 1), "year"),
        "IMG_20200102_123456.jpg": (datetime(2020, 1, 2), "day"),
        "2017-02-01.png": (datetime(2017, 2, 1), "day"),
        "DSC_2019.2.3.JPG": (datetime(2019, 2, 3), "day"),
        "2019-02-30.jpg": (datetime(2019, 2, 1), "month"),
    }
    for name, expected in cases.items():
        assert parse_filename_date(name) == expected, name

    for name in ("001_03.jpg", "1920x1080.jpg", "DSC0001.jpg", "abc.jpg"):
        assert parse_filename_date(name) is None, name


def test_dedupe_same_day_keeps_sharpest():
    items = [
        make_item("a.jpg", datetime(2020, 1, 1), "day", 0.5),
        make_item("b.jpg", datetime(2020, 1, 1), "day", 0.9),
        make_item("c.jpg", datetime(2020, 1, 2), "day", 0.6),
        make_item("d.jpg", datetime(2020, 2, 1), "month", 0.4),
        make_item("e.jpg", datetime(2020, 2, 1), "month", 0.8),
        make_item("f.jpg", None, "day", 0.3),
        make_item("g.jpg", None, "day", 0.7),
    ]
    kept, removed = dedupe_same_day(items)
    assert removed == 1
    names = {item.photo.path for item in kept}
    assert "b.jpg" in names and "a.jpg" not in names
    assert {"c.jpg", "d.jpg", "e.jpg", "f.jpg", "g.jpg"} <= names
    assert len(kept) == 6


def test_dedupe_week_month_season_year():
    week = [
        make_item("mon.jpg", datetime(2020, 1, 6), "day", 0.5),
        make_item("wed.jpg", datetime(2020, 1, 8), "day", 0.9),
        make_item("next.jpg", datetime(2020, 1, 13), "day", 0.6),
    ]
    kept, removed = dedupe_period(week, "week")
    names = {it.photo.path for it in kept}
    assert removed == 1 and "wed.jpg" in names and "mon.jpg" not in names

    month = [
        make_item("jan1.jpg", datetime(2020, 1, 5), "day", 0.5),
        make_item("jan2.jpg", datetime(2020, 1, 20), "day", 0.8),
        make_item("feb.jpg", datetime(2020, 2, 1), "day", 0.6),
    ]
    kept, removed = dedupe_period(month, "month")
    names = {it.photo.path for it in kept}
    assert removed == 1 and "jan2.jpg" in names and "jan1.jpg" not in names
    assert "feb.jpg" in names

    season = [
        make_item("q1a.jpg", datetime(2020, 1, 5), "day", 0.5),
        make_item("q1b.jpg", datetime(2020, 3, 5), "day", 0.9),
        make_item("q2.jpg", datetime(2020, 4, 5), "day", 0.8),
        make_item("q4.jpg", datetime(2020, 10, 5), "day", 0.7),
    ]
    kept, removed = dedupe_period(season, "season")
    names = {it.photo.path for it in kept}
    assert removed == 1 and "q1b.jpg" in names and "q1a.jpg" not in names
    assert {"q2.jpg", "q4.jpg"} <= names

    year = [
        make_item("y2020a.jpg", datetime(2020, 1, 5), "day", 0.5),
        make_item("y2020b.jpg", datetime(2020, 12, 5), "day", 0.9),
        make_item("y2021.jpg", datetime(2021, 1, 5), "day", 0.8),
    ]
    kept, removed = dedupe_period(year, "year")
    names = {it.photo.path for it in kept}
    assert removed == 1 and "y2020b.jpg" in names and "y2020a.jpg" not in names
    assert "y2021.jpg" in names


def test_dedupe_needs_enough_date_precision():
    items = [
        make_item("a.jpg", datetime(2020, 1, 1), "month", 0.5),
        make_item("b.jpg", datetime(2020, 1, 1), "month", 0.9),
    ]
    # 只有年月，无法判断“同一周”：两张都保留
    kept, removed = dedupe_period(items, "week")
    assert removed == 0 and len(kept) == 2
    # 同一月：保留质量高的
    kept, removed = dedupe_period(items, "month")
    assert removed == 1 and kept[0].photo.path == "b.jpg"


def test_sort_items_ascending_and_unknown_last():
    items = [
        make_item("late.jpg", datetime(2020, 1, 1), "day", 0.5),
        make_item("early.jpg", datetime(2000, 1, 1), "day", 0.5),
        make_item("unknown.jpg", None, "day", 0.5),
    ]
    ordered = sort_items(items)
    assert [it.photo.path for it in ordered] == ["early.jpg", "late.jpg", "unknown.jpg"]


def _face(embedding, quality=0.5):
    e = np.asarray(embedding, np.float32)
    e /= np.linalg.norm(e)
    return Face(
        bbox=(0, 0, 10, 10),
        points5=np.zeros((5, 2), np.float32),
        points5_raw=np.zeros((5, 2), np.float32),
        score=0.9,
        embedding=e,
        quality=quality,
    )


def test_cache_roundtrip_and_remove_missing(tmp_path):
    photo_path = tmp_path / "p.jpg"
    photo_path.write_bytes(b"abc")
    embedding = np.zeros(128, np.float32)
    embedding[0] = 1.0
    face = Face(
        bbox=(0, 0, 10, 10),
        points5=np.zeros((5, 2), np.float32),
        points5_raw=np.zeros((5, 2), np.float32),
        score=0.9,
        embedding=embedding,
        quality=0.77,
        sharpness=123.0,
        area_ratio=0.05,
        roll_deg=2.5,
    )
    photo = Photo(
        path=str(photo_path),
        width=640,
        height=480,
        faces=[face],
        date=datetime(2020, 1, 2),
        date_source="文件名",
        date_granularity="day",
    )
    db = tmp_path / "cache.db"
    folder = str(tmp_path)
    with AnalysisCache(db) as cache:
        assert cache.save(folder, [photo]) == 1
        loaded = cache.load(folder)
        assert len(loaded) == 1
        got = loaded[0]
        assert got.path == str(photo_path)
        assert got.width == 640 and got.height == 480
        assert got.date == datetime(2020, 1, 2)
        assert got.date_source == "文件名"
        assert got.mtime > 0 and got.size_bytes == 3
        assert len(got.faces) == 1
        assert np.allclose(got.faces[0].embedding, face.embedding)
        assert got.faces[0].quality == 0.77
        assert got.faces[0].sharpness == 123.0
        assert cache.entries(folder)[str(photo_path)][1] == 3

        photo_path.unlink()
        assert cache.remove_missing(folder, set()) == 1
        assert cache.load(folder) == []


def test_cluster_faces_groups_similar_and_assigns_every_face():
    a = _face([1, 0, 0], 0.9)
    b = _face([0.98, 0.02, 0], 0.8)
    c = _face([0, 1, 0], 0.7)
    photo1 = Photo("p1.jpg", 100, 100, faces=[a])
    photo2 = Photo("p2.jpg", 100, 100, faces=[b])
    photo3 = Photo("p3.jpg", 100, 100, faces=[c])
    clusters = cluster_faces([photo1, photo2, photo3], 0.9)
    assert len(clusters) == 2
    counts = sorted(c.photo_count for c in clusters)
    assert counts == [1, 2]
    assert all(f.cluster_id >= 0 for f in (a, b, c))
    assert a.cluster_id == b.cluster_id != c.cluster_id
