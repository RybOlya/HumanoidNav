"""Third-person video of robot 0 walking through the gaussian splat (``eval_nav.py --waypoints N --chase``).

Each frame is three layers from one virtual camera that follows the robot:
  1. the splat (and the textured boxes / people the policy sees), rendered with depth;
  2. the walked path, the map's shortest route to the goal and the goal ring, drawn on the floor and
     hidden where the splat is nearer;
  3. the robot, rendered by an Isaac Sim camera at the same pose with every other USD prim hidden, so
     each pixel with geometry is robot; it is drawn where it is nearer than the splat.
The camera is pulled in towards the robot when the desired spot is inside a rack or behind one.
"""

from __future__ import annotations

import math
import os
import subprocess

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sensors import CameraCfg

from humanoidnav_tasks.manager_based.navigation.mdp.warehouse import _box_local
from humanoidnav_tasks.manager_based.navigation.splat.obstacles import composite
from humanoidnav_tasks.manager_based.navigation.splat.renderer import (
    _CV_FROM_BODY,
    CameraSpec,
    GaussianSplatRenderer,
)

# camera offset in the robot's yaw frame (x forward, y left) and look-at point, per mode
MODES = {
    "chase": {"offset": (-2.6, -1.1, 1.75), "look": (0.8, 0.0, 0.75)},
    "side": {"offset": (0.2, -2.6, 1.35), "look": (0.3, 0.0, 0.8)},
    "front": {"offset": (2.6, -0.8, 1.5), "look": (0.0, 0.0, 0.85)},
}
WALKED = (255, 150, 30)
ROUTE = (40, 210, 255)
GOAL = (60, 230, 90)
DONE = (200, 200, 200)


def add_camera(env_cfg, width: int, height: int, hfov_deg: float, fps: float) -> int:
    """Adds the Isaac camera to the scene config; returns physics steps per video frame."""
    f = 24.0
    env_cfg.scene.chase_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ChaseCam",
        update_period=0.0,
        width=width,
        height=height,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=f, horizontal_aperture=2 * f * math.tan(math.radians(hfov_deg) / 2),
            clipping_range=(0.05, 60.0),
        ),
    )
    k = max(1, round(1.0 / (fps * env_cfg.sim.dt)))
    while env_cfg.decimation % k:
        k -= 1
    env_cfg.sim.render_interval = k
    env_cfg.commands.goal.debug_vis = False
    return k


def hide_all_but_robot() -> int:
    import omni.usd
    from pxr import UsdGeom

    n = 0
    for prim in omni.usd.get_context().get_stage().Traverse():
        path = prim.GetPath().pathString
        if prim.IsA(UsdGeom.Gprim) and "/Robot/" not in path:
            UsdGeom.Imageable(prim).MakeInvisible()
            n += 1
    return n


PEOPLE_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/People"
CHARACTERS = ("F_Business_02", "male_adult_construction_05_new")


class AnimatedPeople:
    """Isaac People characters walking at the moving agents' poses (people slots only).

    Each plays Isaac's stock walk loop baked onto its own skeleton by ``retarget_walk.py``, in place,
    with the phase advanced by the distance the agent walks so the feet do not slide. The splat
    composite then skips those slots.
    """

    STRIDE_M = 2.75            # body travel over one loop of the baked walk
    YAW_OFFSET = math.pi / 2   # the characters face -Y at zero yaw

    def __init__(self, cmd):
        import omni.usd
        from pxr import Usd, UsdGeom, UsdSkel

        from humanoidnav_tasks.manager_based.navigation.splat.obstacles import DYNAMIC_SLOTS
        from retarget_walk import OUT, bake

        self.cmd, self.UsdGeom = cmd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        slots = cmd.box_slots.tolist()
        self.slots = [k for k, s in enumerate(slots) if s in DYNAMIC_SLOTS[:-1]]
        self.person = torch.zeros(len(slots), dtype=torch.bool, device=cmd.device)
        self.person[self.slots] = True
        self.items, self._stages = [], []
        for i, k in enumerate(self.slots):
            name = CHARACTERS[i % len(CHARACTERS)]
            clip = os.path.join(OUT, f"{name}_walk.skelanim.usd")
            src_stage = Usd.Stage.Open(clip if os.path.exists(clip) else bake(name))
            self._stages.append(src_stage)
            src = UsdSkel.Animation(src_stage.GetDefaultPrim())
            root = stage.DefinePrim(f"/World/ChaseHuman{k}", "Xform")
            root.GetReferences().AddReference(f"{PEOPLE_URL}/Characters/{name}/{name}.usd")
            anim = UsdSkel.Animation.Define(stage, f"/World/ChaseHumanAnim{k}")
            anim.CreateJointsAttr(src.GetJointsAttr().Get())
            skel = next(p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton))
            UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
            xf = UsdGeom.Xformable(root)
            xf.ClearXformOpOrder()
            self.items.append({"k": k, "root": root, "anim": anim, "src": src, "phase": i * 0.37, "last": None,
                               "t0": src_stage.GetStartTimeCode(), "t1": src_stage.GetEndTimeCode(),
                               "t": xf.AddTranslateOp(), "r": xf.AddRotateZOp()})
        print(f"[chase] {len(self.items)} animated people", flush=True)

    def update(self) -> None:
        cmd = self.cmd
        for it in self.items:
            k = it["k"]
            img = self.UsdGeom.Imageable(it["root"])
            if not bool(cmd.box_active[0, k]):
                img.MakeInvisible()
                it["last"] = None
                continue
            img.MakeVisible()
            xy = cmd.box_xy[0, k].cpu().numpy()
            if it["last"] is not None:
                it["phase"] = (it["phase"] + float(np.linalg.norm(xy - it["last"])) / self.STRIDE_M) % 1.0
            it["last"] = xy
            t = it["t0"] + it["phase"] * (it["t1"] - it["t0"])
            src = it["src"]
            it["anim"].GetTranslationsAttr().Set(src.GetTranslationsAttr().Get(t))
            it["anim"].GetRotationsAttr().Set(src.GetRotationsAttr().Get(t))
            it["anim"].GetScalesAttr().Set(src.GetScalesAttr().Get(t))
            it["t"].Set((float(xy[0]), float(xy[1]), 0.0))
            it["r"].Set(math.degrees(float(cmd.box_yaw[0, k]) + self.YAW_OFFSET))


class ChaseRecorder:
    def __init__(self, uenv, cmd, out_path: str, every: int, width: int, height: int, hfov_deg: float,
                 mode: str = "chase", stills_every_s: float = 5.0, max_gaussians: int = 6_000_000,
                 people: bool = True):
        from humanoidnav_tasks.manager_based.navigation.config.g1 import warehouse_env_cfg as whc

        self.env, self.cmd, self.path, self.every = uenv, cmd, out_path, every
        self.dev = uenv.device
        self.W, self.H = width, height
        self.cam = uenv.scene.sensors["chase_cam"]
        self.splat = GaussianSplatRenderer(
            os.path.join(whc._CAMERA_PARAMS["scene_dir"], "gaussians.pt"),
            CameraSpec(width=width, height=height, hfov_deg=hfov_deg, near=0.1, far=60.0),
            device=self.dev, max_gaussians=max_gaussians, chunk=1,
        )
        self.K = self.splat.K
        self.mode = MODES[mode]
        self.dt = uenv.physics_dt * every
        self.stills_every = max(1, int(round(stills_every_s / self.dt)))
        self.frames = 0
        self.writer = None
        self.last_img: np.ndarray | None = None
        self.trail: list[np.ndarray] = []
        self.reached: list[np.ndarray] = []
        self.route = None
        self.last_goal = None
        self.last_xy = None
        self.cam_pos = None
        self.cam_yaw = None
        print(f"[chase] hid {hide_all_but_robot()} non-robot prims; {1 / self.dt:.0f} fps, "
              f"{width}x{height}, {self.splat.num_gaussians / 1e6:.1f} M gaussians", flush=True)
        self.people = AnimatedPeople(cmd) if people and cmd.boxes else None
        self.pose = self._next_pose(snap=True)
        self._set_isaac_pose(*self.pose)

    # -- camera placement ------------------------------------------------------------------------
    def _free(self, xy: torch.Tensor, margin: float = 0.3) -> bool:
        nav = self.cmd.nav
        i, j = (int(v) for v in torch.floor((xy - nav.origin) / nav.res).long())
        H, W = nav.clearance.shape
        if not (0 <= i < H and 0 <= j < W):
            return False
        if not (bool(nav.free[i, j]) and float(nav.clearance[i, j]) >= margin):
            return False
        cmd = self.cmd
        if cmd.boxes and bool(cmd.box_active[0].any()):
            q = _box_local(xy.view(1, 1, 1, 2), cmd.box_xy[:1], cmd.box_yaw[:1])[0, 0]          # (K, 2)
            gap = torch.linalg.norm((q.abs() - cmd.box_half[:, :2]).clamp_min(0.0), dim=-1)
            if bool(((gap < margin + 0.3) & cmd.box_active[0]).any()):
                return False
        return True

    def _next_pose(self, snap: bool = False):
        robot = self.cmd.robot
        xy = robot.data.root_pos_w.torch[0, :2]
        yaw = float(self.cmd.robot_yaw()[0])
        if snap or self.cam_yaw is None:
            self.cam_yaw = yaw
        else:
            d = math.atan2(math.sin(yaw - self.cam_yaw), math.cos(yaw - self.cam_yaw))
            self.cam_yaw += 0.06 * d
        c, s = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        ox, oy, oz = self.mode["offset"]
        lx, ly, lz = self.mode["look"]
        look = torch.tensor([xy[0] + c * lx - s * ly, xy[1] + s * lx + c * ly, lz], device=self.dev)

        def reach(side: float):
            """Farthest free spot towards the wanted offset (inside a rack or box the view is useless)."""
            want = torch.stack([xy[0] + c * ox - s * oy * side, xy[1] + s * ox + c * oy * side])
            best, dist = xy + 1.0 * (want - xy) / (want - xy).norm(), 0.0
            for a in torch.linspace(0.0, 1.0, 26, device=self.dev)[1:]:
                p = xy + a * (want - xy)
                if not self._free(p):
                    break
                dist = float((p - xy).norm())
                if dist >= 1.0:
                    best = p
            return best, dist

        if not hasattr(self, "side"):
            self.side = 1.0
        best, dist = reach(self.side)
        other, odist = reach(-self.side)
        if odist > dist + 0.8 and not snap:
            self.side, best = -self.side, other
            self.cam_pos = None
        target = torch.cat([best, torch.tensor([oz], device=self.dev)])
        if snap or self.cam_pos is None:
            self.cam_pos = target
        else:
            self.cam_pos = self.cam_pos + 0.12 * (target - self.cam_pos)
            if not self._free(self.cam_pos[:2], 0.1):
                self.cam_pos = target
        f = look - self.cam_pos
        f = f / f.norm()
        up = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
        left = torch.linalg.cross(up, f)
        left = left / left.norm()
        R = torch.stack([f, left, torch.linalg.cross(f, left)], dim=1)       # body (x fwd, z up) -> world
        return self.cam_pos.clone(), R

    def _set_isaac_pose(self, pos: torch.Tensor, R: torch.Tensor) -> None:
        q = math_utils.quat_from_matrix(R.unsqueeze(0))                       # (x, y, z, w)
        self.cam.set_world_poses(pos.view(1, 3), q, convention="world")

    # -- drawing ---------------------------------------------------------------------------------
    def _project(self, pts: np.ndarray, pos: np.ndarray, R: np.ndarray):
        """World points (N, 3) -> pixels (N, 2), z-depth (N,)."""
        cv = (_CV_FROM_BODY.numpy() @ R.T @ (pts - pos).T).T
        z = cv[:, 2]
        K = self.K.cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * cv[:, 0] / z + K[0, 2]
            v = K[1, 1] * cv[:, 1] / z + K[1, 2]
        return np.stack([u, v], 1), z

    def _polyline(self, img, depth, pts_xy, color, width, pos, R, z=0.02, dash=0.0, step=0.04):
        if len(pts_xy) < 2:
            return
        seg = []
        for a, b in zip(pts_xy[:-1], pts_xy[1:]):
            n = max(1, int(np.linalg.norm(b - a) / step))
            seg.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
        seg.append(pts_xy[-1:])
        p = np.concatenate(seg)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        uv, zc = self._project(np.c_[p, np.full(len(p), z)], pos, R)
        ok = self._visible(uv, zc, depth)
        if dash > 0:
            ok &= (s % (2 * dash)) < dash
        for i in range(len(p) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)),
                         color, width, cv2.LINE_AA)

    def _visible(self, uv, zc, depth):
        H, W = depth.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (zc > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.full(len(zc), np.inf)
        d[inside] = depth[v[inside], u[inside]]
        return inside & (zc < d + 0.08 + 0.03 * zc)

    def _ring(self, img, depth, c_xy, r, color, width, pos, R, fill=0.0):
        a = np.linspace(0, 2 * np.pi, 72)
        ring = c_xy + r * np.c_[np.cos(a), np.sin(a)]
        if fill > 0:
            uv, zc = self._project(np.c_[ring, np.full(len(ring), 0.02)], pos, R)
            if self._visible(uv, zc, depth).mean() > 0.5:
                over = img.copy()
                cv2.fillPoly(over, [np.round(uv).astype(np.int32)], color, cv2.LINE_AA)
                cv2.addWeighted(over, fill, img, 1 - fill, 0, img)
        self._polyline(img, depth, ring, color, width, pos, R, step=0.03)

    def _pole(self, img, depth, c_xy, color, pos, R, h=1.3):
        p = np.array([[c_xy[0], c_xy[1], 0.0], [c_xy[0], c_xy[1], h]])
        uv, zc = self._project(p, pos, R)
        if not self._visible(uv[:1], zc[:1], depth)[0]:
            return
        a, b = np.round(uv).astype(int)
        cv2.line(img, tuple(a), tuple(b), color, max(2, self.W // 500), cv2.LINE_AA)
        r = max(6, int(self.K[0, 0].item() * 0.09 / max(zc[1], 0.5)))
        cv2.circle(img, tuple(b), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(b), r, (255, 255, 255), max(1, r // 5), cv2.LINE_AA)

    # -- per frame -------------------------------------------------------------------------------
    def frame(self) -> None:
        pos, R = self.pose
        cmd = self.cmd
        rgb, depth = self.splat.render(pos.view(1, 3), R.view(1, 3, 3), with_depth=True)
        if cmd.boxes:
            active = cmd.box_active[:1] & ~self.people.person if self.people is not None else cmd.box_active[:1]
            rgb, depth = composite(rgb, depth, pos.view(1, 3), R.view(1, 3, 3), self.K, cmd.box_xy[:1],
                                   cmd.box_yaw[:1], cmd.box_half, active, cmd.box_color[:1],
                                   cmd.box_pattern[:1], cmd.box_seed[:1])
        rgb, depth = self._shadow(rgb, depth, pos, R)
        img = np.ascontiguousarray((rgb[0].cpu().numpy() * 255).astype(np.uint8))
        dep = depth[0].cpu().numpy()
        dep = np.where(dep > 0.05, dep, np.inf)
        p_np, R_np = pos.cpu().numpy(), R.cpu().numpy()

        xy = cmd.robot.data.root_pos_w.torch[0, :2].cpu().numpy()
        goal = cmd.pos_command_w[0, :2].cpu().numpy()
        if self.last_xy is not None and np.linalg.norm(xy - self.last_xy) > 1.0:      # reset to a new spawn
            self.trail, self.reached, self.route = [], [], None
        if self.last_goal is not None and np.linalg.norm(goal - self.last_goal) > 0.3:
            if np.linalg.norm(xy - self.last_goal) < 0.8:
                self.reached.append(self.last_goal.copy())
                self._reached_now = True
            self.route = None
        self.last_xy, self.last_goal = xy, goal
        if not self.trail or np.linalg.norm(xy - self.trail[-1]) > 0.05:
            self.trail.append(xy.copy())
        if self.route is None or self.frames % 12 == 0:
            self.route = self._route(xy, goal)

        w = max(3, self.W // 400)
        for g in self.reached:
            self._ring(img, dep, g, 0.35, DONE, max(2, w - 1), p_np, R_np)
        self._polyline(img, dep, self.route, ROUTE, w, p_np, R_np, dash=0.18)
        self._polyline(img, dep, np.array(self.trail), WALKED, w + 1, p_np, R_np)
        self._ring(img, dep, goal, 0.5, GOAL, w, p_np, R_np, fill=0.25)
        self._pole(img, dep, goal, GOAL, p_np, R_np)
        img = self._robot(img, dep)

        if self.writer is None:
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), round(1 / self.dt),
                                          (self.W, self.H))
        self.last_img = img
        self.writer.write(np.ascontiguousarray(img[..., ::-1]))
        if self.frames % self.stills_every == 0:
            self._still(img, "t")
        if getattr(self, "_reached_now", False):
            self._reached_at = self.frames + 8
            self._reached_now = False
        if getattr(self, "_reached_at", -1) == self.frames:
            self._still(img, "reached")
        self.frames += 1
        if self.people is not None:
            self.people.update()
        self.pose = self._next_pose()
        self._set_isaac_pose(*self.pose)

    def _route(self, xy: np.ndarray, goal: np.ndarray) -> np.ndarray:
        p = self.cmd.trace_path(torch.tensor(xy, device=self.dev).view(1, 2).float(), self.cmd.goal_ids[:1])[0]
        p = p.cpu().numpy()
        d = np.linalg.norm(p - goal, axis=1)
        end = int(np.argmax(d < 0.3)) if (d < 0.3).any() else len(p) - 1
        return np.concatenate([p[: end + 1], goal[None]])

    def _shadow(self, rgb, depth, pos, R):
        """Soft contact shadow on the floor around the robot's feet (the splat knows nothing of the robot)."""
        from humanoidnav_tasks.manager_based.navigation.splat.obstacles import pixel_rays

        dirs = pixel_rays(self.K, self.W, self.H, R.view(1, 3, 3))[0]
        d = depth[0].view(-1)
        p = pos.view(1, 3) + d.clamp(max=60).unsqueeze(-1) * dirs
        foot = self.cmd.robot.data.root_pos_w.torch[0, :2]
        r = torch.linalg.norm(p[:, :2] - foot, dim=1)
        shade = 1.0 - 0.45 * torch.exp(-((r / 0.32) ** 2)) * (p[:, 2] < 0.08) * (d > 0.05)
        return (rgb.view(-1, 3) * shade.unsqueeze(-1)).view_as(rgb), depth

    def _robot(self, img: np.ndarray, splat_depth: np.ndarray) -> np.ndarray:
        out = self.cam.data.output
        rgb = out["rgb"][0, ..., :3].cpu().numpy()
        d = out["distance_to_image_plane"][0, ..., 0].cpu().numpy()
        mask = (np.isfinite(d) & (d < 50.0) & (d < splat_depth + 0.05)).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]
        return (img * (1 - mask) + rgb * mask).astype(np.uint8)

    def _still(self, img: np.ndarray, kind: str) -> None:
        name = self.path.replace(".mp4", f"_{kind}_{self.frames:05d}.png")
        cv2.imwrite(name, img[..., ::-1])

    def close(self) -> None:
        if self.writer is None:
            return
        self.writer.release()
        tmp = self.path.replace(".mp4", "_h264.mp4")
        ok = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", self.path, "-c:v", "libx264", "-pix_fmt",
             "yuv420p", "-crf", "18", "-movflags", "+faststart", tmp],
            stdin=subprocess.DEVNULL,
        ).returncode == 0
        if ok:
            os.replace(tmp, self.path)
        print(f"[chase] wrote {self.frames} frames to {self.path}", flush=True)


def install(uenv, rec: ChaseRecorder) -> None:
    """Calls ``rec.frame()`` after every rendered physics step (the camera has just been rendered)."""
    scene, orig = uenv.scene, uenv.scene.update

    def update(dt: float) -> None:
        orig(dt)
        if uenv._sim_step_counter % rec.every == 0:
            rec.frame()

    scene.update = update
