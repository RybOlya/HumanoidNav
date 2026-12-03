"""Convert GEAR-SONIC's G1 URDF to a USD whose links are all direct children of the robot prim.

Isaac Sim 6's URDF importer nests each link under its parent link; Isaac Lab's contact sensor and
the per-link sensors of the warehouse env expect ``Robot/<link>`` (the layout of Isaac Lab 2, which
SONIC was trained with). Links are moved up with their world pose kept; joint and material
targets are rewritten.

    pixi run isaacsim-python scripts/sonic/convert_robot.py --headless
"""

import argparse
import os
import shutil
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "humanoidnav_tasks"))
from humanoidnav_tasks.sonic import robot as sr  # noqa: E402


def convert() -> str:
    s = sr.URDF_SPAWN
    out_dir = os.path.join(sr.USD_CACHE, "urdf_import")
    shutil.rmtree(out_dir, ignore_errors=True)
    cfg = UrdfConverterCfg(
        asset_path=s.asset_path, usd_dir=out_dir, usd_file_name="g1.usda", force_usd_conversion=True,
        make_instanceable=False, fix_base=s.fix_base, merge_fixed_joints=s.merge_fixed_joints,
        replace_cylinders_with_capsules=s.replace_cylinders_with_capsules, joint_drive=s.joint_drive,
        run_asset_transformer=False,
    )
    return UrdfConverter(cfg).usd_path


def flatten(src: str, dst: str) -> None:
    stage = Usd.Stage.Open(src)
    root = stage.GetDefaultPrim().GetPath()
    xc = UsdGeom.XformCache()
    root_inv = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(root)).GetInverse()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    pose = {p.GetPath(): xc.GetLocalToWorldTransform(p) * root_inv for p in bodies}
    layer = stage.GetRootLayer()
    remap: dict[Sdf.Path, Sdf.Path] = {}
    # deepest first: a link leaves its parent before the parent itself moves
    for p in sorted(bodies, key=lambda p: -p.GetPath().pathElementCount):
        old, new = p.GetPath(), root.AppendChild(p.GetName())
        if old == new:
            continue
        assert not layer.GetPrimAtPath(new), f"{new} exists"
        Sdf.CopySpec(layer, old, layer, new)
        del layer.GetPrimAtPath(old.GetParentPath()).nameChildren[old.name]
        remap[old] = new

    def fix(path: Sdf.Path) -> Sdf.Path:
        best = None
        for old in remap:
            if path.HasPrefix(old) and (best is None or old.pathElementCount > best.pathElementCount):
                best = old
        return path.ReplacePrefix(best, remap[best]) if best is not None else path

    def visit(spec_path: Sdf.Path) -> None:
        spec = layer.GetObjectAtPath(spec_path)
        if isinstance(spec, Sdf.PrimSpec):
            for rel in spec.relationships:
                for lst in (rel.targetPathList,):
                    items = list(lst.prependedItems) + list(lst.explicitItems) + list(lst.appendedItems)
                    if any(fix(t) != t for t in items):
                        explicit = [fix(t) for t in items]
                        lst.ClearEdits()
                        lst.explicitItems = explicit
            for attr in spec.attributes:
                lst = attr.connectionPathList
                items = list(lst.prependedItems) + list(lst.explicitItems)
                if any(fix(t) != t for t in items):
                    explicit = [fix(t) for t in items]
                    lst.ClearEdits()
                    lst.explicitItems = explicit

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    stage = Usd.Stage.Open(layer)
    for old, new in remap.items():
        x = UsdGeom.Xformable(stage.GetPrimAtPath(new))
        x.ClearXformOpOrder()
        x.MakeMatrixXform().Set(Gf.Matrix4d(pose[old]))
    layer.Export(dst)

    check = Usd.Stage.Open(dst)
    xc = UsdGeom.XformCache()
    err = 0.0
    for old, new in remap.items():
        m = xc.GetLocalToWorldTransform(check.GetPrimAtPath(new))
        err = max(err, (m.ExtractTranslation() - pose[old].ExtractTranslation()).GetLength())
    bad = [str(r.GetPath()) for p in check.Traverse() for r in p.GetRelationships()
           for t in r.GetTargets() if not check.GetPrimAtPath(t.GetPrimPath())]
    print(f"[convert] {len(remap)} links moved under {root}, max pose error {err:.2e} m, "
          f"dangling targets: {len(bad)} {bad[:5]}", flush=True)
    print(f"[convert] wrote {dst}", flush=True)


if __name__ == "__main__":
    os.makedirs(sr.USD_CACHE, exist_ok=True)
    flatten(convert(), sr.FLAT_USD)
    shutil.rmtree(os.path.join(sr.USD_CACHE, "urdf_import"), ignore_errors=True)
    simulation_app.close()
