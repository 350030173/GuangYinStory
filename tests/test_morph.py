import cv2
import numpy as np

from app.core.render import MorphRenderer, draw_name_label
from app.core.morph import (
    boundary_points,
    extend_landmarks,
    face_mask,
    landmarks_plausible,
    normalize_colors,
    similarity_transform,
    unsharp_mask,
)


def _upright_face_points(flip: bool = False) -> np.ndarray:
    pts = np.zeros((68, 2), np.float64)
    pts[36:42] = [40, 40]  # 左眼
    pts[42:48] = [60, 40]  # 右眼
    pts[:, 0] += np.arange(68) * 0.0
    pts[30] = [50, 55]  # 鼻尖
    pts[48:68] = [50, 66]  # 嘴
    if flip:
        pts[:, 1] = 100 - pts[:, 1]
    return pts


def test_landmarks_plausible_accepts_upright_face():
    assert landmarks_plausible(_upright_face_points())


def test_landmarks_plausible_rejects_flipped_or_degenerate():
    assert not landmarks_plausible(_upright_face_points(flip=True))
    pts = _upright_face_points()
    pts[42:48] = [41, 40]  # 眼距太小
    assert not landmarks_plausible(pts)
    bad = _upright_face_points()
    bad[0, 0] = np.nan
    assert not landmarks_plausible(bad)


def test_similarity_transform_recovers_known_matrix():
    # 40 度旋转 + 1.5 倍缩放 + 平移
    angle = np.radians(40)
    scale = 1.5
    r = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    src = np.array([[0, 0], [100, 0], [0, 80], [50, 60]], dtype=np.float64)
    dst = (scale * src @ r.T) + np.array([30, -20])
    m = similarity_transform(src, dst)
    assert m is not None
    assert np.allclose(m[:2, :2], scale * r, atol=1e-6)
    assert np.allclose(m[:, 2], [30, -20], atol=1e-6)


def test_similarity_transform_rejects_degenerate_points():
    assert similarity_transform([[0, 0]], [[1, 1]]) is None
    same = np.zeros((3, 2))
    assert similarity_transform(same, np.array([[1, 1], [2, 2], [3, 3]])) is None


def test_boundary_and_extended_landmarks():
    pts = np.zeros((68, 2), np.float32)
    ext = extend_landmarks(pts, 640, 480)
    assert ext.shape == (76, 2)
    assert np.allclose(ext[68:], boundary_points(640, 480))
    bp = boundary_points(640, 480)
    assert bp[:, 0].min() >= 1 and bp[:, 0].max() <= 639
    assert bp[:, 1].min() >= 1 and bp[:, 1].max() <= 479


def test_face_mask_covers_hull_and_stays_in_bounds():
    pts = np.array(
        [[40, 40], [80, 40], [80, 80], [40, 80]], dtype=np.float32
    )
    # 68 点形状：用重复的四个点模拟凸包
    pts68 = np.vstack([pts, np.tile(pts[:1], (64, 1))])
    mask = face_mask((120, 120), pts68)
    assert mask[60, 60] == 255
    assert mask[0, 0] == 0
    assert mask.shape == (120, 120)


def test_normalize_colors_moves_skin_toward_mean():
    frames = []
    points = []
    for tint in (np.array([0, 0, 0]), np.array([0, 0, 60])):
        img = np.full((200, 200, 3), 120, np.uint8)
        img[:, :, 2] = np.clip(120 + tint[2], 0, 255)
        frames.append(img)
        pts = np.array(
            [[70, 70], [130, 70], [130, 130], [70, 130]], np.float32
        )
        points.append(np.vstack([pts, np.tile(pts[:1], (64, 1))]))
    out = normalize_colors(frames, points, strength=1.0)
    assert len(out) == 2
    diff_before = abs(
        int(frames[0][100:120, 100:120, 2].mean())
        - int(frames[1][100:120, 100:120, 2].mean())
    )
    diff_after = abs(
        int(out[0][100:120, 100:120, 2].mean())
        - int(out[1][100:120, 100:120, 2].mean())
    )
    assert diff_after < diff_before
    # 背景（凸包外）不应被改动
    assert np.array_equal(frames[0][:10, :10], out[0][:10, :10])


def test_unsharp_amount_zero_is_identity():
    img = np.random.randint(0, 255, (32, 32, 3), np.uint8)
    assert np.array_equal(unsharp_mask(img, amount=0.0), img)
    sharpened = unsharp_mask(img, amount=0.3)
    assert sharpened.shape == img.shape


def test_morph_renderer_hits_endpoints():
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w]
    img_a = np.dstack(
        [xx * 2 % 255, yy * 2 % 255, np.full_like(xx, 80)]
    ).astype(np.uint8)
    img_b = np.dstack(
        [np.full_like(xx, 200), xx * 2 % 255, yy * 2 % 255]
    ).astype(np.uint8)
    pa = np.array([[20, 20], [76, 20], [76, 76], [20, 76]], np.float32)
    pb = pa + np.array([6, 3], np.float32)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    renderer = MorphRenderer(img_a, img_b, pa, pb, triangles)

    start = renderer.frame(0.0)
    end = renderer.frame(1.0)
    assert np.abs(start.astype(np.int16) - img_a).max() <= 2
    assert np.abs(end.astype(np.int16) - img_b).max() <= 2
    mid = renderer.frame(0.5)
    assert mid.shape == img_a.shape and mid.dtype == np.uint8


def test_draw_name_label_supports_chinese_and_truncation():
    frame = np.zeros((160, 480, 3), np.uint8)
    draw_name_label(frame, "全家福_2004年春节正面照.jpg")
    assert frame.any()
    top = frame[:60]
    assert top.any()

    narrow = np.zeros((120, 90, 3), np.uint8)
    draw_name_label(narrow, "a_very_long_filename_that_should_be_truncated.jpg")
    assert narrow.any()
