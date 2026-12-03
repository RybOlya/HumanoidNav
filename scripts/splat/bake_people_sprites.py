"""Bakes walking-person sprites for the robot camera: colour, alpha and depth per heading and walk phase.

Each Isaac People character from ``chase_view.CHARACTERS`` plays its baked walk loop (``retarget_walk.py``)
in place and is rendered by a distant, narrow camera (near-orthographic) from ``--headings`` directions
at ``--phases`` points of the loop. The output atlas is read by ``splat/obstacles.py``, which draws a
person slot as a camera-facing billboard instead of a textured box.

    pixi run isaacsim-python scripts/splat/bake_people_sprites.py --headless
writes assets/people/sprites.npz: rgba (C, H, P, h, w, 4) uint8, depth (C, H, P, h, w) float16 [m, relative
to the person's vertical axis, + towards the camera], extent (2,) [m] width and height of a sprite.
"""

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--headings", type=int, default=16)
ap.add_argument("--phases", type=int, default=24)
ap.add_argument("--px", type=int, default=128, help="sprite height in pixels (width is half)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import omni.usd  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from pxr import Usd, UsdGeom, UsdSkel  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from chase_view import CHARACTERS, PEOPLE_URL  # noqa: E402
from retarget_walk import OUT, bake  # noqa: E402

EXTENT = (1.0, 2.0)        # sprite covers 1.0 m wide x 2.0 m tall, feet at the bottom edge
DIST = 30.0                # camera distance [m]; vertical fov chosen to frame EXTENT[1]
YAW_OFFSET = math.pi / 2   # the characters face -Y at zero yaw (as in chase_view.AnimatedPeople)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
sim_utils.DomeLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0)).func("/World/Dome", sim_utils.DomeLightCfg(intensity=1500.0))
sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0).func("/World/Sun", sim_utils.DistantLightCfg(intensity=2500.0),
                                                            orientation=(0.9, 0.2, 0.35, 0.0))
H_PX, W_PX = args.px, args.px // 2
f = 100.0
vfov = 2 * math.atan(EXTENT[1] / 2 / DIST)
cam = Camera(CameraCfg(
    prim_path="/World/SpriteCam", update_period=0.0, width=W_PX, height=H_PX,
    data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=2 * f * math.tan(vfov / 2) * W_PX / H_PX,
                                     vertical_aperture=2 * f * math.tan(vfov / 2), clipping_range=(DIST - 3, DIST + 3)),
))
stage = omni.usd.get_context().get_stage()
roots, anims, keep = [], [], []
for c, name in enumerate(CHARACTERS):
    clip = os.path.join(OUT, f"{name}_walk.skelanim.usd")
    src_stage = Usd.Stage.Open(clip if os.path.exists(clip) else bake(name))
    keep.append(src_stage)
    src = UsdSkel.Animation(src_stage.GetDefaultPrim())
    root = stage.DefinePrim(f"/World/Person{c}", "Xform")
    root.GetReferences().AddReference(f"{PEOPLE_URL}/Characters/{name}/{name}.usd")
    anim = UsdSkel.Animation.Define(stage, f"/World/PersonAnim{c}")
    anim.CreateJointsAttr(src.GetJointsAttr().Get())
    skel = next(p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton))
    UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    roots.append((root, xf.AddRotateZOp()))
    anims.append((anim, src, src_stage.GetStartTimeCode(), src_stage.GetEndTimeCode()))

sim.reset()
for _ in range(200):
    sim.render()
# camera on -x looking at the person's vertical centre line
eye = torch.tensor([[-DIST, 0.0, EXTENT[1] / 2]], device=sim.device)
cam.set_world_poses_from_view(eye, torch.tensor([[0.0, 0.0, EXTENT[1] / 2]], device=sim.device))

C, NH, NP = len(CHARACTERS), args.headings, args.phases
rgba = np.zeros((C, NH, NP, H_PX, W_PX, 4), np.uint8)
depth = np.zeros((C, NH, NP, H_PX, W_PX), np.float16)
for c in range(C):
    for other, (r, _) in enumerate(roots):
        UsdGeom.Imageable(r).MakeVisible() if other == c else UsdGeom.Imageable(r).MakeInvisible()
    anim, src, t0, t1 = anims[c]
    for h in range(NH):
        # heading h: the person walks at angle 2*pi*h/NH relative to the direction towards the camera's back,
        # i.e. h = 0 walks away from the camera, h = NH/2 walks towards it
        roots[c][1].Set(math.degrees(2 * math.pi * h / NH + YAW_OFFSET))
        for p in range(NP):
            t = t0 + (p / NP) * (t1 - t0)
            anim.GetTranslationsAttr().Set(src.GetTranslationsAttr().Get(t))
            anim.GetRotationsAttr().Set(src.GetRotationsAttr().Get(t))
            anim.GetScalesAttr().Set(src.GetScalesAttr().Get(t))
            for _ in range(30 if p == 0 else 4):
                sim.render()
            cam.update(0.0, force_recompute=True)
            im = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
            dz = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
            fg = np.isfinite(dz) & (dz < DIST + 2.5)
            rgba[c, h, p, ..., :3] = im
            rgba[c, h, p, ..., 3] = fg * 255
            depth[c, h, p] = np.where(fg, DIST - dz, 0.0)
        print(f"[sprites] {CHARACTERS[c]} heading {h + 1}/{NH}", flush=True)

out = os.path.join(OUT, "sprites.npz")
np.savez_compressed(out, rgba=rgba, depth=depth, extent=np.array(EXTENT, np.float32),
                    characters=np.array(CHARACTERS))
print(f"[sprites] wrote {out}: {rgba.shape}, foreground {rgba[..., 3].mean() / 255:.2%}", flush=True)
app.close()
