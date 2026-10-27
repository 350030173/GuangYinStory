"""把全库人脸按相似度聚成“人物”。"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .types import ClusterInfo, Face, Photo


def _union_find_merge(centroids: np.ndarray, threshold: float) -> list[int]:
    n = len(centroids)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> bool:
        ri, rj = find(i), find(j)
        if ri == rj:
            return False
        parent[rj] = ri
        return True

    if n > 1:
        sim = centroids @ centroids.T
        pairs = np.argwhere(np.triu(sim, 1) >= threshold)
        for i, j in pairs:
            union(int(i), int(j))
    return [find(i) for i in range(n)]


def cluster_faces(
    photos: list[Photo], threshold: float = 0.36
) -> list[ClusterInfo]:
    """贪心聚类 + 质心合并；会就地写入 ``Face.cluster_id``。"""
    entries: list[tuple[Photo, Face]] = [
        (photo, face) for photo in photos for face in photo.faces
    ]
    for _, face in entries:
        face.cluster_id = -1
    if not entries:
        return []

    order = sorted(
        range(len(entries)), key=lambda i: entries[i][1].quality, reverse=True
    )
    centroids: list[np.ndarray] = []
    counts: list[int] = []
    labels = [-1] * len(entries)

    for idx in order:
        emb = entries[idx][1].embedding
        if centroids:
            sims = np.asarray(centroids) @ emb
            best = int(np.argmax(sims))
            if float(sims[best]) >= threshold:
                labels[idx] = best
                counts[best] += 1
                merged = centroids[best] + (emb - centroids[best]) / counts[best]
                norm = float(np.linalg.norm(merged))
                centroids[best] = merged / norm if norm > 1e-6 else merged
                continue
        labels[idx] = len(centroids)
        centroids.append(emb.copy())
        counts.append(1)

    roots = _union_find_merge(np.asarray(centroids), threshold)
    root_to_id: dict[int, int] = {}
    for root in roots:
        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)

    groups: dict[int, list[tuple[Photo, Face]]] = defaultdict(list)
    for idx, (photo, face) in enumerate(entries):
        root = roots[labels[idx]]
        cid = root_to_id[root]
        face.cluster_id = cid
        groups[cid].append((photo, face))

    infos: list[ClusterInfo] = []
    for cid, members in groups.items():
        photo_count = len({id(photo) for photo, _ in members})
        best_photo, best_face = max(members, key=lambda t: t[1].quality)
        avg_quality = sum(f.quality for _, f in members) / len(members)
        infos.append(
            ClusterInfo(
                id=cid,
                photo_count=photo_count,
                face_count=len(members),
                representative_face=best_face,
                representative_photo=best_photo,
                avg_quality=avg_quality,
            )
        )

    infos.sort(key=lambda c: (-c.photo_count, -c.avg_quality))
    return infos
