"""用 face-movie 的 daniel demo 验证核心链路（无界面）。

用法：
    .venv\\Scripts\\python.exe tools\\smoke_demo.py [--morph]

默认只渲染淡入淡出（快）；加 --morph 会额外渲染 3 张照片的形变片段并计时。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.core.clustering import cluster_faces  # noqa: E402
from app.core.engine import FaceEngine  # noqa: E402
from app.core.render import render_video  # noqa: E402
from app.core.selection import build_sequence  # noqa: E402

DEMO = ROOT / "testdata" / "face-movie-demo" / "daniel"
OUT = ROOT / "output"


def progress(pct: int, msg: str) -> None:
    print(f"  [{pct:3d}%] {msg}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--morph", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    paths = sorted(DEMO.glob("*.jpg"))
    if args.limit:
        paths = paths[: args.limit]
    print(f"demo: {len(paths)} 张 -> {DEMO}")

    engine = FaceEngine()
    photos = []
    t0 = time.time()
    for i, path in enumerate(paths, 1):
        photo = engine.analyze(str(path))
        photos.append(photo)
        print(
            f"  {path.name:14s} faces={len(photo.faces):2d} "
            f"best_q={max((f.quality for f in photo.faces), default=0):.3f}"
        )
    print(f"分析完成：{time.time() - t0:.2f}s")

    clusters = cluster_faces(photos, 0.36)
    print("聚类：", [(c.id, c.photo_count, round(c.avg_quality, 3)) for c in clusters])
    if not clusters:
        print("没有检测到人脸")
        return 1

    biggest = max(clusters, key=lambda c: c.photo_count)
    ref_emb = [max(photos[0].faces, key=lambda f: f.area).embedding]
    for mode, kwargs in (
        ("reference", {"ref_embeddings": ref_emb, "match_threshold": 0.36}),
        ("cluster", {"cluster_id": biggest.id}),
    ):
        seq, removed = build_sequence(
            photos,
            mode=mode,
            date_method="smart",
            dedupe=True,
            **kwargs,
        )
        print(
            f"{mode}: {len(seq)} 张，去重 {removed} 张，顺序：",
            [it.date_label for it in seq],
        )

    seq, _ = build_sequence(
        photos,
        mode="cluster",
        cluster_id=biggest.id,
        date_method="smart",
        dedupe=True,
    )

    OUT.mkdir(exist_ok=True)
    fade_path = OUT / "smoke_fade_测试.mp4"
    print(f"\n渲染淡入淡出 -> {fade_path.name}")
    t0 = time.time()
    stats = render_video(
        seq,
        str(fade_path),
        effect="fade",
        hold_seconds=0.6,
        transition_seconds=0.4,
        show_date=True,
        progress=progress,
    )
    print(f"完成：{stats}，耗时 {time.time() - t0:.1f}s，大小 {fade_path.stat().st_size}")

    if args.morph:
        short = [seq[0], seq[len(seq) // 2], seq[-1]]
        morph_path = OUT / "smoke_morph.mp4"
        print(f"\n渲染形变（{len(short)} 张）-> {morph_path.name}")
        t0 = time.time()
        stats = render_video(
            short,
            str(morph_path),
            effect="morph",
            hold_seconds=0.5,
            transition_seconds=0.6,
            show_date=True,
            progress=progress,
        )
        print(
            f"完成：{stats}，耗时 {time.time() - t0:.1f}s，"
            f"大小 {morph_path.stat().st_size}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
