"""Box obstacles that are not part of the scan: ray casting and camera compositing.

The splat only contains what was there when the warehouse was captured. To
train and test against new obstacles, every environment gets a few boxes
(pallets, stacked cartons, low crates, a person-sized pole) that exist in
physics as kinematic bodies and are drawn into the robot camera here:
every camera ray is intersected with the boxes, and where a box is closer
than the splat's expected depth the pixel is replaced by a procedurally
textured, shaded box face. Floor pixels around a box footprint get a soft
contact shadow so boxes do not look pasted on.

Boxes are yaw-rotated cuboids resting on the floor (z = 0):
    centers (B, K, 2) world xy, yaw (B, K), half (K, 3) half extents, active (B, K)
"""

from __future__ import annotations

import math

import torch

# slot -> half extents [m]: pallet stack, carton stack, low crate, person-sized pole
SLOT_HALF_EXTENTS = ((0.6, 0.4, 0.55), (0.3, 0.3, 0.7), (0.4, 0.25, 0.25), (0.18, 0.18, 0.88))
# slot -> texture: 0 cardboard on pallet, 1 shrink wrap on pallet, 2 plastic crate, 3 safety stripes
PATTERNS = ("cardboard", "wrap", "crate", "stripes")

_LIGHT = torch.tensor([0.35, 0.25, 0.9]) / math.sqrt(0.35**2 + 0.25**2 + 0.9**2)
_CV_FROM_BODY = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def _to_local(p: torch.Tensor, centers: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World vectors ``p`` (B, R, 1, 3) -> box frames (B, R, K, 3); translation only if ``centers`` given."""
    c, s = torch.cos(yaw)[:, None, :], torch.sin(yaw)[:, None, :]
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    if centers is not None:
        x = x - centers[:, None, :, 0]
        y = y - centers[:, None, :, 1]
    return torch.stack([c * x + s * y, -s * x + c * y, z.expand_as(c * x)], dim=-1)


def ray_boxes(
    origin: torch.Tensor, dirs: torch.Tensor, centers: torch.Tensor, yaw: torch.Tensor,
    half: torch.Tensor, active: torch.Tensor, t_min: float = 0.0,
):
    """Nearest box hit along each ray.

    Args:
        origin (B, 3), dirs (B, R, 3) world frame (not necessarily unit; t is in units of ``dirs``).
    Returns:
        t (B, R) with +inf for no hit, box index (B, R), local hit point (B, R, 3), face axis (B, R).
    """
    hz = half[:, 2]
    ctr = torch.cat([centers, hz.expand(centers.shape[0], -1).unsqueeze(-1)], dim=-1)  # (B, K, 3)
    o_l = _to_local(origin[:, None, None, :], ctr[..., :2], yaw)                         # (B, 1, K, 3)
    o_l = o_l.clone()
    o_l[..., 2] = origin[:, None, None, 2] - ctr[:, None, :, 2]
    d_l = _to_local(dirs[:, :, None, :], None, yaw)                                    # (B, R, K, 3)
    d_l = torch.where(d_l.abs() < 1e-9, torch.full_like(d_l, 1e-9), d_l)
    h = half[None, None]
    t1, t2 = (-h - o_l) / d_l, (h - o_l) / d_l
    tn, tf = torch.minimum(t1, t2), torch.maximum(t1, t2)
    t_near, axis = tn.max(dim=-1)
    t_far = tf.min(dim=-1).values
    hit = (t_far >= t_near) & (t_far > t_min) & active[:, None, :]
    t = torch.where(hit, t_near.clamp_min(t_min), torch.full_like(t_near, float("inf")))
    t_best, k = t.min(dim=-1)
    gather = k.unsqueeze(-1)
    axis = axis.gather(-1, gather).squeeze(-1)
    p_l = (o_l.expand_as(d_l) + t.unsqueeze(-1).clamp(max=1e3) * d_l)
    p_l = p_l.gather(2, gather[..., None].expand(-1, -1, 1, 3)).squeeze(2)
    return t_best, k, p_l, axis


def _hash(i: torch.Tensor, j: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    return torch.frac(torch.sin(i * 12.9898 + j * 78.233 + seed * 37.719) * 43758.5453)


def _texture(p_l, axis, half_k, pattern, color, seed):
    """Albedo (N, 3) of hit points ``p_l`` (N, 3) in box frames."""
    zb = p_l[:, 2] + half_k[:, 2]                      # height above the floor
    u = torch.where(axis == 0, p_l[:, 1], p_l[:, 0])   # horizontal coordinate on the face
    v = torch.where(axis == 2, p_l[:, 1], zb)          # vertical (or second top) coordinate
    n1 = _hash(torch.floor(u * 18), torch.floor(v * 18), seed)
    n2 = _hash(torch.floor(u * 5), torch.floor(v * 5), seed + 1)
    albedo = color * (0.82 + 0.12 * n1 + 0.08 * n2).unsqueeze(-1)

    top = axis == 2
    # cardboard: tape along the top and vertical seams between cartons
    card = pattern == 0
    tape = card & (((u.abs() < 0.04) & top) | ((torch.remainder(u + 0.3, 0.6) < 0.015) & ~top))
    albedo = torch.where(tape.unsqueeze(-1), albedo * 1.25 + 0.05, albedo)
    # shrink wrap: bright, with vertical streaks
    wrap = pattern == 1
    streak = 0.85 + 0.15 * torch.sin(u * 40 + 3 * n2)
    albedo = torch.where(wrap.unsqueeze(-1), albedo * streak.unsqueeze(-1), albedo)
    # crate: horizontal ribs
    crate = pattern == 2
    rib = crate & (torch.remainder(v, 0.12) < 0.025) & ~top
    albedo = torch.where(rib.unsqueeze(-1), albedo * 0.6, albedo)
    # safety pole: yellow / black bands
    pole = pattern == 3
    band = pole & (torch.remainder(zb, 0.4) < 0.2)
    albedo = torch.where(band.unsqueeze(-1), torch.full_like(albedo, 0.08), albedo)
    # wooden pallet under cardboard / wrap
    pallet = (card | wrap) & (zb < 0.14) & ~top
    wood = torch.tensor([0.55, 0.42, 0.28], device=albedo.device) * (0.85 + 0.2 * n1).unsqueeze(-1)
    gap = pallet & (zb > 0.03) & (zb < 0.11) & (torch.remainder(u + 0.05, 0.4) > 0.12)
    albedo = torch.where(pallet.unsqueeze(-1), wood, albedo)
    albedo = torch.where(gap.unsqueeze(-1), albedo * 0.15, albedo)
    return albedo.clamp(0, 1)


def pixel_rays(K: torch.Tensor, width: int, height: int, cam_rot_w: torch.Tensor) -> torch.Tensor:
    """World ray directions (B, H*W, 3) with unit z in the camera (so t = z-depth)."""
    dev = K.device
    v, u = torch.meshgrid(torch.arange(height, device=dev) + 0.5, torch.arange(width, device=dev) + 0.5, indexing="ij")
    d_cv = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], dim=-1).view(-1, 3)
    d_body = d_cv @ _CV_FROM_BODY.to(dev)             # cv -> body (inverse = transpose)
    return torch.einsum("bij,rj->bri", cam_rot_w, d_body)


@torch.no_grad()
def composite(
    rgb: torch.Tensor, depth: torch.Tensor, cam_pos_w: torch.Tensor, cam_rot_w: torch.Tensor, K: torch.Tensor,
    centers: torch.Tensor, yaw: torch.Tensor, half: torch.Tensor, active: torch.Tensor,
    color: torch.Tensor, pattern: torch.Tensor, seed: torch.Tensor, chunk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw boxes into splat renders. rgb (B, H, W, 3), depth (B, H, W) z-depth; returns both updated."""
    B, H, W, _ = rgb.shape
    if not bool(active.any()):
        return rgb, depth
    rgb, depth = rgb.clone(), depth.clone()
    light = _LIGHT.to(rgb.device)
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        if not bool(active[sl].any()):
            continue
        dirs = pixel_rays(K, W, H, cam_rot_w[sl])
        t, k, p_l, axis = ray_boxes(cam_pos_w[sl], dirs, centers[sl], yaw[sl], half, active[sl], t_min=0.05)
        d_splat = depth[sl].view(t.shape[0], -1)
        d_splat = torch.where(d_splat > 0.05, d_splat, torch.full_like(d_splat, float("inf")))

        # contact shadow on floor pixels next to a box
        p_floor = cam_pos_w[sl, None, :] + d_splat.clamp(max=50).unsqueeze(-1) * dirs
        on_floor = (p_floor[..., 2] < 0.08) & torch.isfinite(d_splat)
        q = _to_local(p_floor.unsqueeze(2), centers[sl], yaw[sl])            # (b, R, K, 3)
        out = torch.hypot((q[..., 0].abs() - half[:, 0]).clamp_min(0), (q[..., 1].abs() - half[:, 1]).clamp_min(0))
        out = torch.where(active[sl][:, None, :], out, torch.full_like(out, 1e3)).min(dim=-1).values
        shade = torch.where(on_floor, 0.55 + 0.45 * (out / 0.35).clamp(0, 1), torch.ones_like(out))
        img = rgb[sl].view(t.shape[0], -1, 3) * shade.unsqueeze(-1)

        front = torch.isfinite(t) & (t < d_splat)
        if bool(front.any()):
            b_idx, r_idx = front.nonzero(as_tuple=True)
            kk = k[b_idx, r_idx]
            ax = axis[b_idx, r_idx]
            pl = p_l[b_idx, r_idx]
            gb = b_idx + s
            albedo = _texture(pl, ax, half[kk], pattern[gb, kk], color[gb, kk], seed[gb, kk])
            # face normal in world: local axis rotated by the box yaw, sign from the hit side
            sign = torch.sign(pl.gather(1, ax.unsqueeze(1)).squeeze(1))
            n_l = torch.zeros_like(pl)
            n_l[torch.arange(len(ax)), ax] = sign
            c, sn = torch.cos(yaw[gb, kk]), torch.sin(yaw[gb, kk])
            n_w = torch.stack([c * n_l[:, 0] - sn * n_l[:, 1], sn * n_l[:, 0] + c * n_l[:, 1], n_l[:, 2]], dim=-1)
            lambert = 0.5 + 0.5 * (n_w @ light).clamp_min(0)
            img[b_idx, r_idx] = (albedo * lambert.unsqueeze(-1)).clamp(0, 1)
            dz = depth[sl].view(t.shape[0], -1)
            dz[b_idx, r_idx] = t[b_idx, r_idx]
        rgb[sl] = img.view(-1, H, W, 3)
    return rgb, depth


def random_style(n: int, k: int, device, generator=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-box texture: pattern (n, k), base colour (n, k, 3), noise seed (n, k)."""
    def r(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    pattern = torch.tensor([0, 1, 2, 3], device=device)[:k].expand(n, k).clone()
    pattern[:, 0] = (r(n) < 0.5).long()   # the pallet slot is cardboard or wrap
    palette = torch.tensor([
        [0.63, 0.48, 0.32],   # cardboard
        [0.82, 0.83, 0.84],   # shrink wrap
        [0.15, 0.30, 0.65],   # blue crate
        [0.95, 0.75, 0.10],   # safety yellow
    ], device=device)
    crate_colors = torch.tensor([[0.15, 0.30, 0.65], [0.65, 0.15, 0.12], [0.2, 0.5, 0.25], [0.35, 0.35, 0.38]],
                                device=device)
    color = palette[pattern]
    crate = pattern == 2
    pick = torch.randint(0, 4, (n, k), device=device, generator=generator)
    color = torch.where(crate.unsqueeze(-1), crate_colors[pick], color)
    color = (color * (0.8 + 0.4 * r(n, k, 1))).clamp(0, 1)
    return pattern, color, r(n, k) * 100.0
