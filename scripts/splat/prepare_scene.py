#!/usr/bin/env python3
"""Turn a NuRec USDZ (gaussian splat + mesh) into a training-ready scene.

The Linden warehouse export is Y-up even though its USD header says Z-up,
and its aisles run ~33 deg off the axes. This script:

  1. Estimates the floor plane and the dominant wall direction from the mesh
     and builds a rigid transform that makes the scene Z-up, floor at z = 0,
     aisles along X/Y.
  2. Builds a 2-D free-space map (floor seen, no obstacle in the robot's
     height band, clearance for the robot radius).
  3. Writes an obstacle-only collision mesh (floor removed, since training
     walks on a flat ground plane at z = 0) as a USD with a PhysX collider.
  4. Exports the gaussians in the aligned frame for the batched gsplat
     renderer used during training.

Everything is written to ``assets/scenes/<name>/``:

    alignment.json      4x4 splat->world transform, applied to the USDZ in Isaac
    navmap.npz          free-space grid, clearance (m), origin, resolution
    navmap.png          top-down view of that grid
    obstacles.usd       collision mesh in the aligned frame
    gaussians.pt        aligned, cropped gaussians (DC colour + SH rest)

Usage:
    pixi run python scripts/splat/prepare_scene.py \
        --usdz assets/scenes/Linden_Warehouse_Pallet_Racks.usdz
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import zipfile

import importlib.util
import sys

import numpy as np
from scipy import ndimage

_spec = importlib.util.spec_from_file_location("splat_navfields", os.path.join(
    os.path.dirname(__file__), "..", "..",
    "source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/splat/navfields.py"))
_navfields = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _navfields
_spec.loader.exec_module(_navfields)
build_nav_fields = _navfields.build_nav_fields

ROBOT_BAND = (0.10, 1.80)   # heights [m] that the walking G1 can hit
FLOOR_TOL = 0.06            # |z| below this counts as floor
CELL = 0.05                 # navmap resolution [m]


# ---------------------------------------------------------------------------
# Mesh loading and alignment
# ---------------------------------------------------------------------------

def load_mesh(usdz: str) -> tuple[np.ndarray, np.ndarray]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usdz)
    cache = UsdGeom.XformCache()
    all_pts, all_tris, offset = [], [], 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not np.all(counts == 3):
            raise ValueError(f"{prim.GetPath()} is not triangulated")
        X = np.asarray(cache.GetLocalToWorldTransform(prim)).T  # USD is row-vector
        pts = pts @ X[:3, :3].T + X[:3, 3]
        all_pts.append(pts)
        all_tris.append(idx.reshape(-1, 3) + offset)
        offset += len(pts)
    return np.concatenate(all_pts), np.concatenate(all_tris)


def face_normals(pts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2 * area[:, None], 1e-12)
    return n, area, (a + b + c) / 3.0


def dominant_direction(n: np.ndarray, w: np.ndarray, seed_dir: np.ndarray, cos_tol: float = 0.97) -> np.ndarray:
    """Area-weighted principal direction of the normals close to ``seed_dir``."""
    m = np.abs(n @ seed_dir) > cos_tol
    M = (n[m] * w[m, None]).T @ n[m]
    v = np.linalg.eigh(M)[1][:, -1]
    return v if v @ seed_dir > 0 else -v


def estimate_alignment(pts: np.ndarray, tris: np.ndarray, sample: int = 4_000_000) -> np.ndarray:
    rng = np.random.default_rng(0)
    sel = rng.choice(len(tris), min(sample, len(tris)), replace=False)
    n, area, cen = face_normals(pts, tris[sel])

    # Up axis: the densest horizontal-surface normal. Try every axis as a
    # seed and keep the one carrying the most area, then pick the sign
    # that puts most geometry above the floor.
    best = None
    for axis in np.eye(3):
        up = dominant_direction(n, area, axis)
        frac = area[np.abs(n @ up) > 0.97].sum()
        if best is None or frac > best[1]:
            best = (up, frac)
    up = best[0]
    horiz = np.abs(n @ up) > 0.97
    h = cen[horiz] @ up
    hist, edges = np.histogram(h, bins=400, weights=area[horiz])
    # Floor: the largest horizontal layer. If most mass sits below it, flip.
    floor_h = edges[hist.argmax()] + 0.5 * (edges[1] - edges[0])
    all_h = cen @ up
    if (all_h < floor_h).mean() > 0.5:
        up, floor_h = -up, -floor_h

    # Refine the floor plane with a least-squares fit on near-floor points.
    near = horiz & (np.abs(cen @ up - floor_h) < 0.10)
    P = cen[near]
    c0 = P.mean(0)
    coarse_up = up
    up = np.linalg.svd(P - c0, full_matrices=False)[2][-1]
    up = up if up @ coarse_up > 0 else -up
    floor_h = c0 @ up

    # Yaw: dominant vertical-surface direction, folded to 90 deg.
    vert = np.abs(n @ up) < 0.1
    e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    ang = np.arctan2(n[vert] @ e2, n[vert] @ e1)
    ang4 = np.mod(ang * 4, 2 * np.pi)
    s = (area[vert] * np.sin(ang4)).sum()
    c = (area[vert] * np.cos(ang4)).sum()
    yaw = np.arctan2(s, c) / 4
    x_axis = np.cos(yaw) * e1 + np.sin(yaw) * e2
    y_axis = np.cross(up, x_axis)

    R = np.stack([x_axis, y_axis, up])  # rows: new axes in old coords
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ (floor_h * up)
    tilt = np.degrees(np.arccos(np.clip(up @ coarse_up, -1, 1)))
    print(f"[align] up={np.round(up, 4)} floor={floor_h:.3f} m yaw={np.degrees(yaw):.2f} deg "
          f"(horizontal area share {best[1] / area.sum():.2f}, refine tilt {tilt:.3f} deg)")
    return T


# ---------------------------------------------------------------------------
# Navmap
# ---------------------------------------------------------------------------

def sample_surface(pts: np.ndarray, tris: np.ndarray, n_samples: int, rng) -> np.ndarray:
    _, area, _ = face_normals(pts, tris)
    choice = rng.choice(len(tris), n_samples, p=area / area.sum())
    u, v = rng.random((2, n_samples))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    a, b, c = pts[tris[choice, 0]], pts[tris[choice, 1]], pts[tris[choice, 2]]
    return a + u[:, None] * (b - a) + v[:, None] * (c - a)


def build_navmap(pts: np.ndarray, tris: np.ndarray, robot_radius: float) -> dict:
    rng = np.random.default_rng(1)
    z = pts[:, 2]
    tz = z[tris]
    band = (tz.max(1) > ROBOT_BAND[0]) & (tz.min(1) < ROBOT_BAND[1])
    floor = np.abs(tz).max(1) < FLOOR_TOL

    obst_pts = sample_surface(pts, tris[band], 20_000_000, rng)
    obst_pts = obst_pts[(obst_pts[:, 2] > ROBOT_BAND[0]) & (obst_pts[:, 2] < ROBOT_BAND[1])]
    floor_pts = sample_surface(pts, tris[floor], 8_000_000, rng)

    lo = np.percentile(floor_pts[:, :2], 0.05, axis=0) - 1.0
    hi = np.percentile(floor_pts[:, :2], 99.95, axis=0) + 1.0
    shape = np.ceil((hi - lo) / CELL).astype(int)

    def hist(p):
        ij = np.floor((p[:, :2] - lo) / CELL).astype(int)
        ok = (ij >= 0).all(1) & (ij < shape).all(1)
        g = np.zeros(shape, dtype=np.int32)
        np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1)
        return g

    obst_cnt, floor_cnt = hist(obst_pts), hist(floor_pts)
    # ~2e4 band samples per m^2 of surface; a real obstacle cell has hundreds.
    obstacle = obst_cnt >= 8
    obstacle = ndimage.binary_opening(obstacle, iterations=1) | (obst_cnt >= 40)
    seen_floor = ndimage.binary_closing(floor_cnt > 0, iterations=3)
    seen_floor = ndimage.binary_fill_holes(seen_floor)
    # Unseen floor counts as blocked so the robot never walks off the scan.
    blocked = obstacle | ~seen_floor
    clearance = ndimage.distance_transform_edt(~blocked) * CELL
    free = clearance > robot_radius
    labels, nlab = ndimage.label(free)
    if nlab == 0:
        raise RuntimeError("no free space found")
    sizes = ndimage.sum(free, labels, range(1, nlab + 1))
    free = labels == (1 + int(np.argmax(sizes)))
    print(f"[navmap] grid {shape} cells @ {CELL} m, free area {free.sum() * CELL**2:.1f} m^2 "
          f"(largest of {nlab} components), obstacle cells {obstacle.sum()}")
    return dict(
        origin=lo.astype(np.float32), resolution=np.float32(CELL),
        free=free, obstacle=obstacle, seen_floor=seen_floor,
        clearance=clearance.astype(np.float32), robot_radius=np.float32(robot_radius),
    )


def save_navmap_png(nav: dict, path: str) -> None:
    import imageio.v2 as imageio

    img = np.full(nav["free"].shape + (3,), 40, dtype=np.uint8)
    img[nav["seen_floor"]] = (120, 120, 120)
    img[nav["free"]] = (200, 230, 200)
    img[nav["obstacle"]] = (180, 40, 40)
    # x -> right, y -> up
    imageio.imwrite(path, np.flipud(np.transpose(img, (1, 0, 2))))


# ---------------------------------------------------------------------------
# Collision mesh
# ---------------------------------------------------------------------------

def write_obstacle_usd(pts: np.ndarray, tris: np.ndarray, nav: dict, path: str, voxel: float,
                       floor_cut: float = FLOOR_TOL) -> None:
    import open3d as o3d
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    # Only geometry the robot can reach matters: keep triangles within
    # ``reach`` of the free space.
    reach = 1.5
    res = float(nav["resolution"])
    dist_to_free = ndimage.distance_transform_edt(~nav["free"]) * res
    tz = pts[tris, 2]
    ij = np.floor((pts[tris, :2].mean(1) - nav["origin"]) / res).astype(int)
    inside = (ij >= 0).all(1) & (ij < np.array(nav["free"].shape)).all(1)
    near = np.zeros(len(tris), dtype=bool)
    near[inside] = dist_to_free[ij[inside, 0], ij[inside, 1]] < reach
    keep = (tz.max(1) > floor_cut) & (tz.min(1) < 2.2) & near
    sub = tris[keep]
    used, inv = np.unique(sub, return_inverse=True)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(pts[used]), o3d.utility.Vector3iVector(inv.reshape(-1, 3).astype(np.int32))
    )
    n0 = len(mesh.triangles)
    mesh = mesh.simplify_vertex_clustering(voxel_size=voxel)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    print(f"[collision] {n0} -> {len(f)} triangles (voxel {voxel} m)")

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Obstacles")
    stage.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(stage, "/Obstacles/mesh")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1)))
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr([Gf.Vec3f(*v.min(0).tolist()), Gf.Vec3f(*v.max(0).tolist())])
    m.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.45, 0.3)])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# Gaussians
# ---------------------------------------------------------------------------

def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2.T
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1)


def floor_height_field(pts: np.ndarray, tris: np.ndarray, cell: float = 1.0, sigma: float = 1.5):
    """Smoothed floor height z_f(x, y) from the lowest near-horizontal surface per ``cell`` [m] square.

    Scans of streets and tunnels are not flat; subtracting z_f flattens them onto the training ground plane.
    """
    n, area, cen = face_normals(pts, tris)
    m = (np.abs(n[:, 2]) > 0.95) & (np.abs(cen[:, 2]) < 0.6)
    c = cen[m]
    lo = c[:, :2].min(0) - cell
    shape = np.ceil((c[:, :2].max(0) + cell - lo) / cell).astype(int)
    ij = np.floor((c[:, :2] - lo) / cell).astype(int)
    zf = np.full(shape, np.inf)
    order = np.argsort(c[:, 2])
    cnt = np.zeros(shape, dtype=np.int32)
    for k in order:
        a, b = ij[k]
        cnt[a, b] += 1
        if cnt[a, b] == 5 and not np.isfinite(zf[a, b]):
            zf[a, b] = c[k, 2]
    have = np.isfinite(zf)
    idx = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    zf = zf[tuple(idx)]
    zf = ndimage.gaussian_filter(zf, sigma / cell, mode="nearest")
    print(f"[terrain] floor height {zf.min():+.2f}..{zf.max():+.2f} m on {shape} cells of {cell} m")

    def f(xy: np.ndarray) -> np.ndarray:
        g = np.clip(np.floor((xy - lo) / cell).astype(int), 0, np.array(shape) - 1)
        return zf[g[:, 0], g[:, 1]]
    return f


def nurec_volume_transform(usdz: str) -> np.ndarray:
    """Local-to-world 4x4 (column-vector) of the NuRec volume; some exports store the gaussians scaled."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usdz)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        a = prim.GetAttribute("omni:nurec:isNuRecVolume")
        if a and a.Get():
            G = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            print(f"[gaussians] volume transform scale {np.cbrt(np.linalg.det(G[:3, :3])):.4f}, offset {np.round(G[:3, 3], 3)}")
            return G
    return np.eye(4)


def export_gaussians(usdz: str, T: np.ndarray, nav: dict, path: str, min_opacity: float, margin: float,
                     floor_fn=None) -> None:
    import msgpack
    import torch

    with zipfile.ZipFile(usdz) as z:
        name = next(n for n in z.namelist() if n.endswith(".nurec"))
        blob = msgpack.unpackb(gzip.decompress(z.read(name)), raw=False, strict_map_key=False)
    sd = blob["nre_data"]["state_dict"] if "nre_data" in blob else blob["state_dict"]
    pre = ".gaussians_nodes.gaussians."

    def arr(key):
        shape = sd[pre + key + ".shape"]
        return np.frombuffer(sd[pre + key], dtype=np.float16).reshape(shape)

    G = nurec_volume_transform(usdz)
    s_g = float(np.cbrt(np.linalg.det(G[:3, :3])))
    R_g = G[:3, :3] / s_g
    T = T @ np.block([[R_g, G[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])
    pos = arr("positions").astype(np.float32) * s_g
    n0 = len(pos)
    pos = pos @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
    if floor_fn is not None:
        pos[:, 2] -= floor_fn(pos[:, :2]).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-arr("densities")[:, 0].astype(np.float32)))

    lo = nav["origin"] - margin
    hi = nav["origin"] + np.array(nav["free"].shape) * nav["resolution"] + margin
    keep = (
        (pos[:, :2] >= lo).all(1) & (pos[:, :2] <= hi).all(1)
        & (pos[:, 2] > -1.0) & (pos[:, 2] < 12.0)
        & (opacity > min_opacity)
    )
    q = arr("rotations")[keep].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = quat_mul_wxyz(rotmat_to_quat_wxyz(T[:3, :3]), q)
    out = {
        "means": torch.from_numpy(pos[keep]),
        "quats": torch.from_numpy(q.astype(np.float32)),
        "log_scales": torch.from_numpy(arr("scales")[keep].astype(np.float32) + np.float32(np.log(s_g))),
        "opacities": torch.from_numpy(opacity[keep]),
        "sh0": torch.from_numpy(arr("features_albedo")[keep].astype(np.float32)),
        # (N, 45) as stored by 3dgrut; the renderer reshapes it to (N, 15, 3).
        "shN": torch.from_numpy(arr("features_specular")[keep].copy()),
        "world_from_splat": torch.from_numpy(T.astype(np.float32)),
    }
    torch.save(out, path)
    print(f"[gaussians] kept {keep.sum()} / {n0} (crop + opacity > {min_opacity}) -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usdz", default="assets/scenes/Linden_Warehouse_Pallet_Racks.usdz")
    ap.add_argument("--out", default=None, help="output dir (default assets/scenes/<usdz stem>)")
    ap.add_argument("--robot_radius", type=float, default=0.35)
    ap.add_argument("--collision_voxel", type=float, default=0.03)
    ap.add_argument("--min_opacity", type=float, default=0.02)
    ap.add_argument("--margin", type=float, default=2.0, help="gaussian crop margin around the navmap [m]")
    ap.add_argument("--skip_gaussians", action="store_true")
    ap.add_argument("--terrain", action="store_true", help="flatten an uneven floor onto z = 0")
    ap.add_argument("--floor_cut", type=float, default=FLOOR_TOL,
                    help="drop collision triangles lower than this [m]; scanned floor roughness trips the walker")
    ap.add_argument("--only_navfields", action="store_true", help="rebuild navfields.npz from an existing navmap")
    args = ap.parse_args()

    out = args.out or os.path.join(os.path.dirname(args.usdz), os.path.splitext(os.path.basename(args.usdz))[0])
    os.makedirs(out, exist_ok=True)
    if args.only_navfields:
        build_nav_fields(out)
        return

    pts, tris = load_mesh(args.usdz)
    print(f"[mesh] {len(pts)} vertices, {len(tris)} triangles")
    T = estimate_alignment(pts, tris)
    pts = pts @ T[:3, :3].T + T[:3, 3]
    floor_fn = None
    if args.terrain:
        floor_fn = floor_height_field(pts, tris)
        pts[:, 2] -= floor_fn(pts[:, :2])
        with open(os.path.join(out, "terrain.json"), "w") as f:
            json.dump({"note": "mesh and gaussians shifted by -z_f(x, y); the USDZ visual is not"}, f)

    nav = build_navmap(pts, tris, args.robot_radius)
    np.savez_compressed(os.path.join(out, "navmap.npz"), **nav)
    save_navmap_png(nav, os.path.join(out, "navmap.png"))
    write_obstacle_usd(pts, tris, nav, os.path.join(out, "obstacles.usd"), args.collision_voxel,
                       args.floor_cut)
    with open(os.path.join(out, "alignment.json"), "w") as f:
        json.dump({"usdz": os.path.abspath(args.usdz), "world_from_splat": T.tolist()}, f, indent=2)
    build_nav_fields(out)
    if not args.skip_gaussians:
        del pts, tris
        export_gaussians(args.usdz, T, nav, os.path.join(out, "gaussians.pt"), args.min_opacity, args.margin, floor_fn)


if __name__ == "__main__":
    main()
