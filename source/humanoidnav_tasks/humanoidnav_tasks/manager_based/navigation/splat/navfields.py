"""Offline navigation fields for a prepared splat scene (numpy + scipy, no Isaac).

Built once by ``scripts/splat/prepare_scene.py`` and loaded by the env, so the
simulator process never imports scipy (Isaac Sim's viewer ships its own,
incompatible copy).

Output ``<scene>/navfields.npz``:
    origin, res            coarse 0.1 m grid
    free                   cells valid for spawns / goals
    clearance              distance to the nearest obstacle [m]
    nearest_i, nearest_j   nearest walkable cell of every cell
    fields                 (G, H, W) geodesic distance in cells to each goal candidate
    goal_cells             (G, 2)
"""

from __future__ import annotations

import math
import os

import numpy as np


def build_nav_fields(scene_dir: str, num_goals: int = 384, walk_clearance: float = 0.2,
                     spawn_clearance: float = 0.45, coarse_res: float = 0.1) -> str:
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    nav = np.load(os.path.join(scene_dir, "navmap.npz"))
    fine_res = float(nav["resolution"])
    f = max(1, int(round(coarse_res / fine_res)))
    clear = nav["clearance"]
    H, W = (clear.shape[0] // f) * f, (clear.shape[1] // f) * f
    clear = clear[:H, :W].reshape(H // f, f, W // f, f).min(axis=(1, 3))
    free = nav["free"][:H, :W].reshape(H // f, f, W // f, f).all(axis=(1, 3))
    free &= clear > spawn_clearance

    walk = clear > walk_clearance
    labels, _ = ndimage.label(walk)
    walk = labels == np.bincount(labels[free & walk].ravel()).argmax()
    free &= walk

    # 8-connected grid graph over walkable cells
    Hc, Wc = walk.shape
    idx = -np.ones((Hc, Wc), dtype=np.int64)
    cells = np.argwhere(walk)
    idx[walk] = np.arange(len(cells))
    rows, cols, wts = [], [], []
    for di, dj in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        b = cells + [di, dj]
        ok = (b[:, 0] >= 0) & (b[:, 0] < Hc) & (b[:, 1] >= 0) & (b[:, 1] < Wc)
        a, b = cells[ok], b[ok]
        ok = walk[b[:, 0], b[:, 1]]
        rows.append(idx[a[ok, 0], a[ok, 1]])
        cols.append(idx[b[ok, 0], b[ok, 1]])
        wts.append(np.full(ok.sum(), math.hypot(di, dj)))
    graph = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(cells),) * 2).tocsr()

    # farthest-point sampling spreads the goal candidates over the free space
    cand = np.argwhere(free)
    rng = np.random.default_rng(0)
    chosen = [int(rng.integers(len(cand)))]
    dmin = np.linalg.norm(cand - cand[chosen[0]], axis=1)
    for _ in range(num_goals - 1):
        chosen.append(int(dmin.argmax()))
        dmin = np.minimum(dmin, np.linalg.norm(cand - cand[chosen[-1]], axis=1))
    goal_cells = cand[chosen]
    dist = dijkstra(graph, directed=False, indices=idx[goal_cells[:, 0], goal_cells[:, 1]])
    fields = np.full((num_goals, Hc, Wc), 1e3, dtype=np.float32)
    fields[:, walk] = np.where(np.isfinite(dist), dist, 1e3)

    _, nearest = ndimage.distance_transform_edt(~walk, return_indices=True)
    out = os.path.join(scene_dir, "navfields.npz")
    np.savez_compressed(
        out, origin=nav["origin"].astype(np.float32), res=np.float32(fine_res * f),
        free=free, clearance=clear.astype(np.float32),
        nearest_i=nearest[0].astype(np.int32), nearest_j=nearest[1].astype(np.int32),
        fields=fields, goal_cells=goal_cells.astype(np.int32),
    )
    print(f"[navfields] {num_goals} goals on {Hc}x{Wc} grid, {free.sum()} spawn cells -> {out}")
    return out
