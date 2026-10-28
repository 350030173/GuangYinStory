from __future__ import annotations

import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from PySide6.QtCore import QThread, Signal

from ..core.cache import AnalysisCache
from ..core.clustering import cluster_faces
from ..core.engine import FaceEngine, list_images
from ..core.render import render_video
from ..core.types import Photo, SequenceItem


class AnalysisWorker(QThread):
    progress = Signal(int, str)
    # photos, clusters, refs, failed_refs, skipped[(path, reason)]
    done = Signal(object, object, object, int, object)
    failed = Signal(str)
    cancelled = Signal()
    notice = Signal(str)

    def __init__(
        self,
        folder: str,
        ref_paths: list[str],
        cluster_threshold: float,
        base_photos: list[Photo] | None = None,
        only_paths: list[str] | None = None,
        save_cache: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.folder = folder
        self.ref_paths = list(ref_paths)
        self.cluster_threshold = cluster_threshold
        self.base_photos = list(base_photos or [])
        self.only_paths = None if only_paths is None else list(only_paths)
        self.save_cache = save_cache
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def _analyze_paths(
        self, paths: list[str]
    ) -> tuple[list[Photo], list[tuple[str, str]]] | None:
        """多线程分析。每个线程一个 FaceEngine（OpenCV 的检测器/特征器不能共享）。

        返回 None 表示已取消。
        """
        total = len(paths)
        if not total:
            return [], []
        # 小批量多线程反而慢：每个线程都要重新加载一次 37MB 的 SFace 模型。
        if total < 16:
            workers = 1
        elif total < 40:
            workers = min(3, os.cpu_count() or 1)
        else:
            workers = min(6, os.cpu_count() or 1)
        results: dict[str, Photo] = {}
        skipped: list[tuple[str, str]] = []
        local = threading.local()

        def analyze_one(path: str) -> Photo:
            engine = getattr(local, "engine", None)
            if engine is None:
                engine = FaceEngine()
                local.engine = engine
            return engine.analyze(path)

        if workers == 1:
            engine = FaceEngine()
            for i, path in enumerate(paths, 1):
                if self._cancel:
                    return None
                pct = int((i - 1) / total * 90)
                try:
                    results[path] = engine.analyze(path)
                except Exception as exc:
                    # 单张坏图 / 超大图只跳过，不能让整批分析失败。
                    skipped.append((path, str(exc)))
                    self.progress.emit(
                        pct,
                        f"跳过 {i}/{total} · {os.path.basename(path)}：{str(exc)[:60]}",
                    )
                    continue
                self.progress.emit(pct, f"分析 {i}/{total} · {os.path.basename(path)}")
            return [results[p] for p in paths if p in results], skipped

        executor = ThreadPoolExecutor(max_workers=workers)
        futures = {executor.submit(analyze_one, path): path for path in paths}
        done = 0
        cancelled = False
        try:
            for future in as_completed(futures):
                if self._cancel:
                    cancelled = True
                    for f in futures:
                        f.cancel()
                    break
                path = futures[future]
                done += 1
                pct = int(done / total * 90)
                try:
                    results[path] = future.result()
                except Exception as exc:
                    skipped.append((path, str(exc)))
                    self.progress.emit(
                        pct,
                        f"跳过 {done}/{total} · {os.path.basename(path)}：{str(exc)[:60]}",
                    )
                    continue
                self.progress.emit(
                    pct, f"分析 {done}/{total} · {os.path.basename(path)}"
                )
        finally:
            executor.shutdown(wait=not cancelled, cancel_futures=cancelled)
        if cancelled:
            return None
        return [results[p] for p in paths if p in results], skipped

    def run(self) -> None:
        try:
            all_paths = list_images(self.folder)
            if not all_paths:
                self.failed.emit("这个文件夹里没有找到支持的图片（jpg/png/webp/bmp/tiff）。")
                return
            existing = set(all_paths)

            if self.only_paths is None:
                base: list[Photo] = []
                paths = all_paths
            else:
                # 只分析新增/变化的照片，其余用历史缓存。
                base = [p for p in self.base_photos if p.path in existing]
                wanted = set(self.only_paths)
                paths = [p for p in all_paths if p in wanted]

            analyzed = self._analyze_paths(paths)
            if analyzed is None:
                self.cancelled.emit()
                return
            new_photos, skipped = analyzed
            engine = FaceEngine()

            new_paths = {p.path for p in new_photos}
            merged = [p for p in base if p.path not in new_paths] + new_photos

            self.progress.emit(91, "聚合同一个人的人脸…")
            clusters = cluster_faces(merged, self.cluster_threshold)

            refs = []
            failed_refs = 0
            for i, ref_path in enumerate(self.ref_paths, 1):
                if self._cancel:
                    self.cancelled.emit()
                    return
                try:
                    emb = engine.embedding_for_image(ref_path)
                except Exception:
                    emb = None
                if emb is None:
                    failed_refs += 1
                else:
                    refs.append(emb)
                self.progress.emit(
                    91 + int(i / max(len(self.ref_paths), 1) * 9),
                    f"读取参考照片 {i}/{len(self.ref_paths)}",
                )

            cache_error = ""
            if self.save_cache:
                try:
                    with AnalysisCache() as cache:
                        cache.remove_missing(self.folder, existing)
                        if new_photos:
                            cache.save(self.folder, new_photos)
                except Exception as exc:
                    cache_error = f"分析完成，但历史记录保存失败：{exc}"

            self.done.emit(merged, clusters, refs, failed_refs, skipped)
            if cache_error:
                self.notice.emit(cache_error)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RefWorker(QThread):
    """分析完成后更换参考照片时，只重新提取参考照片的特征。"""

    done = Signal(object, int)
    failed = Signal(str)

    def __init__(self, ref_paths: list[str], parent=None) -> None:
        super().__init__(parent)
        self.ref_paths = list(ref_paths)

    def run(self) -> None:
        try:
            engine = FaceEngine()
            refs = []
            failed = 0
            for path in self.ref_paths:
                try:
                    emb = engine.embedding_for_image(path)
                except Exception:
                    emb = None
                if emb is None:
                    failed += 1
                else:
                    refs.append(emb)
            self.done.emit(refs, failed)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RenderWorker(QThread):
    progress = Signal(int, str)
    done = Signal(str, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        items: list[SequenceItem],
        output_path: str,
        effect: str,
        frame_mode: str,
        encode_mode: str,
        hold_seconds: float,
        transition_seconds: float,
        show_date: bool,
        show_filename: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.items = items
        self.output_path = output_path
        self.effect = effect
        self.frame_mode = frame_mode
        self.encode_mode = encode_mode
        self.hold_seconds = hold_seconds
        self.transition_seconds = transition_seconds
        self.show_date = show_date
        self.show_filename = show_filename
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            stats = render_video(
                self.items,
                self.output_path,
                effect=self.effect,
                frame_mode=self.frame_mode,
                encode_mode=self.encode_mode,
                hold_seconds=self.hold_seconds,
                transition_seconds=self.transition_seconds,
                show_date=self.show_date,
                show_filename=self.show_filename,
                progress=self.progress.emit,
                cancel=lambda: self._cancel,
            )
            self.done.emit(self.output_path, stats)
        except InterruptedError:
            self.cancelled.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())
