"""Bakes Isaac's stock walk loop (Biped skeleton) onto an Isaac People character (Reallusion skeleton).

The stock clips drive the Biped rig through the anim graph's runtime retargeting, which the headless
chase recorder does not run. Both rigs rest in a T-pose, so each mapped joint takes the clip's
world-space rotation change from rest; unmapped joints (twists, toes, face) follow their parent.
The root's forward travel is removed so the loop plays in place.

    pixi run isaacsim-python scripts/splat/retarget_walk.py F_Business_02 male_adult_construction_05_new
"""

import os
import subprocess
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/People"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "people")
MAP = {
    "Pelvis": "Hip", "Spine1": "Waist", "Spine2": "Spine01", "Chest": "Spine02", "Neck1": "NeckTwist01",
    "Head": "Head",
    **{f"{s}_{b}": f"{s}_{r}" for s in "LR" for b, r in (
        ("UpLeg", "Thigh"), ("LoLeg", "Calf"), ("Ankle", "Foot"), ("Ball", "ToeBase"),
        ("Clavicle", "Clavicle"), ("UpArm", "Upperarm"), ("LoArm", "Forearm"), ("Wrist", "Hand"))},
}


def fetch(rel: str) -> str:
    path = os.path.abspath(os.path.join(OUT, os.path.basename(rel)))
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        subprocess.run(["curl", "-sf", "-o", path, f"{URL}/{rel}"], check=True)
    return path


def skeleton(path: str):
    stage = Usd.Stage.Open(path)
    skel = next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    return stage, skel


def mat(m) -> np.ndarray:
    return np.array(m, dtype=np.float64).T          # USD row-vector matrices -> column-vector convention


def short(j: str) -> str:
    return j.split("/")[-1]


def parents(joints) -> list[int]:
    idx = {j: i for i, j in enumerate(joints)}
    return [idx.get(j.rsplit("/", 1)[0], -1) if "/" in j else -1 for j in joints]


def globals_from_locals(local: list[np.ndarray], par: list[int]) -> list[np.ndarray]:
    out = [None] * len(local)
    for i, m in enumerate(local):
        out[i] = m if par[i] < 0 else out[par[i]] @ m
    return out


def basis(g: dict, right_l: str, right_r: str, head: str, hip: str) -> np.ndarray:
    right = g[right_r][:3, 3] - g[right_l][:3, 3]
    up = g[head][:3, 3] - g[hip][:3, 3]
    right, up = right / np.linalg.norm(right), up / np.linalg.norm(up)
    right = right - up * (right @ up)
    right /= np.linalg.norm(right)
    fwd = np.cross(up, right)
    return np.stack([right, up, fwd], axis=1)


def trs(t, q, s) -> np.ndarray:
    m = np.eye(4)
    r = Gf.Matrix3d(Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))))
    m[:3, :3] = np.array(r, dtype=np.float64).T * np.array(s, dtype=np.float64)
    m[:3, 3] = t
    return m


def bake(character: str) -> str:
    _, bskel = skeleton(fetch("Characters/biped_demo/biped_demo_meters.usd"))
    astage = Usd.Stage.Open(fetch("Animations/stand_walk_loop.skelanim.usd"))
    anim = UsdSkel.Animation(astage.GetDefaultPrim())
    cstage, cskel = skeleton(fetch(f"Characters/{character}/{character}.usd"))

    bj, cj = list(bskel.GetJointsAttr().Get()), list(cskel.GetJointsAttr().Get())
    bpar, cpar = parents(bj), parents(cj)
    b_rest = {short(j): mat(m) for j, m in zip(bj, bskel.GetBindTransformsAttr().Get())}
    c_bind = [mat(m) for m in cskel.GetBindTransformsAttr().Get()]
    c_rest_local = [mat(m) for m in cskel.GetRestTransformsAttr().Get()]
    c_rest = {short(j): m for j, m in zip(cj, c_bind)}

    C = basis(c_rest, "L_Upperarm", "R_Upperarm", "Head", "Hip") @ basis(b_rest, "L_UpArm", "R_UpArm", "Head", "Pelvis").T
    scale = (c_rest["Hip"][:3, 3] - (c_rest["L_Foot"][:3, 3] + c_rest["R_Foot"][:3, 3]) / 2) @ C[:, 1]
    scale /= (b_rest["Pelvis"][:3, 3] - (b_rest["L_Ankle"][:3, 3] + b_rest["R_Ankle"][:3, 3]) / 2) @ np.array([0, 1, 0])
    scale = abs(scale)

    aj = [short(j) for j in anim.GetJointsAttr().Get()]
    a2b = [aj.index(short(j)) for j in bj]
    cname = [short(j) for j in cj]
    inv_map = {v: k for k, v in MAP.items()}

    out_path = os.path.abspath(os.path.join(OUT, f"{character}_walk.skelanim.usd"))
    ostage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageMetersPerUnit(ostage, 1.0)
    out = UsdSkel.Animation.Define(ostage, "/Walk")
    ostage.SetDefaultPrim(out.GetPrim())
    out.CreateJointsAttr(cskel.GetJointsAttr().Get())
    t0, t1 = astage.GetStartTimeCode(), astage.GetEndTimeCode()
    ostage.SetStartTimeCode(t0)
    ostage.SetEndTimeCode(t1)
    ostage.SetTimeCodesPerSecond(astage.GetTimeCodesPerSecond())

    for t in np.arange(t0, t1 + 1):
        T, Q, S = anim.GetTranslationsAttr().Get(t), anim.GetRotationsAttr().Get(t), anim.GetScalesAttr().Get(t)
        local = []
        for i, k in enumerate(a2b):
            tr = np.array(T[k], dtype=np.float64)
            if bpar[i] < 0:
                tr[2] = 0.0                                          # in place: drop the root's forward travel
            local.append(trs(tr, Q[k], S[k]))
        g = {short(j): m for j, m in zip(bj, globals_from_locals(local, bpar))}

        cg = [None] * len(cj)
        for i, name in enumerate(cname):
            pg = np.eye(4) if cpar[i] < 0 else cg[cpar[i]]
            m = pg @ c_rest_local[i]
            src = inv_map.get(name)
            if src is not None:
                D = g[src][:3, :3] @ np.linalg.inv(b_rest[src][:3, :3])
                m[:3, :3] = C @ D @ C.T @ c_bind[i][:3, :3]
                if name == "Hip":
                    m[:3, 3] = c_bind[i][:3, 3] + scale * (C @ (g[src][:3, 3] - b_rest[src][:3, 3]))
            cg[i] = m
        trans, rots, scales = [], [], []
        for i in range(len(cj)):
            pg = np.eye(4) if cpar[i] < 0 else cg[cpar[i]]
            loc = np.linalg.inv(pg) @ cg[i]
            sc = np.linalg.norm(loc[:3, :3], axis=0)
            r = loc[:3, :3] / sc
            u, _, vt = np.linalg.svd(r)
            r = u @ vt
            q = Gf.Matrix3d(*r.T.flatten().tolist()).ExtractRotation().GetQuat()
            trans.append(Gf.Vec3f(*loc[:3, 3]))
            rots.append(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
            scales.append(Gf.Vec3h(*sc))
        out.GetTranslationsAttr().Set(Vt.Vec3fArray(trans), t)
        out.GetRotationsAttr().Set(Vt.QuatfArray(rots), t)
        out.GetScalesAttr().Set(Vt.Vec3hArray(scales), t)
    ostage.GetRootLayer().Save()

    fwd = basis(c_rest, "L_Upperarm", "R_Upperarm", "Head", "Hip")[:, 2]
    w = np.array(UsdGeom.Xformable(cskel.GetPrim()).ComputeLocalToWorldTransform(0), dtype=np.float64).T[:3, :3] @ fwd
    print(f"{character}: {len(cj)} joints, {int(t1 - t0 + 1)} frames, hip scale {scale:.2f}, "
          f"faces world {np.round(w / np.linalg.norm(w), 2)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    for name in sys.argv[1:] or ["F_Business_02"]:
        bake(name)
