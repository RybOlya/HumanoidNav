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

# slot -> half extents [m]: pallet stack, carton stack, low crate, person-sized pole,
# then the optional small ones: carton, larger carton, flat tote, floor bollard
SLOT_HALF_EXTENTS = (
    (0.6, 0.4, 0.55), (0.3, 0.3, 0.7), (0.4, 0.25, 0.25), (0.18, 0.18, 0.88),
    (0.2, 0.15, 0.15), (0.25, 0.2, 0.2), (0.3, 0.2, 0.12), (0.1, 0.1, 0.25),
    (0.15, 0.25, 0.87), (0.15, 0.25, 0.87), (0.4, 0.3, 0.2),
)
# texture: 0 cardboard on pallet, 1 shrink wrap on pallet, 2 plastic crate, 3 safety stripes, 4 loose carton,
# 5 person, 6 AMR
PATTERNS = ("cardboard", "wrap", "crate", "stripes", "carton", "person", "amr")
SLOT_PATTERNS = (0, 1, 2, 3, 4, 4, 2, 3, 5, 5, 6)
# moving slots: two people and a small warehouse robot, x axis = walking direction
DYNAMIC_SLOTS = (8, 9, 10)

_LIGHT = torch.tensor([0.35, 0.25, 0.9]) / math.sqrt(0.35**2 + 0.25**2 + 0.9**2)
_CV_FROM_BODY = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

# photo textures cut from splat renders of the scanned racks (set_photo_textures); a share of the
# cardboard, wrap, crate and carton boxes uses one instead of the procedural texture
_PHOTO: dict = {"bank": None, "prob": 0.0, "tile_m": 0.8}
_PHOTO_PATTERNS = (0, 1, 2, 4)


def set_photo_textures(bank: torch.Tensor | None, prob: float, tile_m: float = 0.8) -> None:
    """``bank`` (T, S, S, 3) in [0, 1]; ``prob`` share of eligible boxes that use it; one tile spans ``tile_m``."""
    _PHOTO.update(bank=bank, prob=float(prob), tile_m=float(tile_m))


_SPRITES: dict = {"rgba": None, "depth": None, "extent": None}


def set_person_sprites(path: str | None, device) -> bool:
    """Loads the walking-person atlas of ``scripts/splat/bake_people_sprites.py``; people then draw as sprites."""
    import os

    import numpy as np

    if path is None or not os.path.exists(path):
        _SPRITES.update(rgba=None, depth=None, extent=None)
        return False
    z = np.load(path)
    _SPRITES.update(rgba=torch.as_tensor(z["rgba"], device=device), depth=torch.as_tensor(z["depth"], device=device),
                    extent=[float(e) for e in z["extent"]])
    return True


def people_sprites_on() -> bool:
    return _SPRITES["rgba"] is not None


def _sprite_layer(origin, dirs, centers, yaw, active, person, seed, phase, t_min=0.05):
    """Nearest walking-person sprite along each ray.

    A person is a vertical billboard through its centre, facing the camera, textured with the atlas frame
    for its walk phase and its heading relative to the line of sight. Returns t (b, R) (+inf: no person),
    colour (b, R, 3).
    """
    rgba, sdepth, (ew, eh) = _SPRITES["rgba"], _SPRITES["depth"], _SPRITES["extent"]
    C, NH, NP, h, w, _ = rgba.shape
    b, R, _ = dirs.shape
    t_best = torch.full((b, R), float("inf"), device=dirs.device)
    col = torch.zeros(b, R, 3, device=dirs.device)
    for k in person.nonzero().flatten().tolist():
        on = active[:, k]
        if not bool(on.any()):
            continue
        rel = centers[:, k] - origin[:, :2]                                   # (b, 2)
        az = torch.atan2(rel[:, 1], rel[:, 0])
        n = -torch.stack([torch.cos(az), torch.sin(az)], dim=-1)              # towards the camera
        right = torch.stack([torch.sin(az), -torch.cos(az)], dim=-1)
        denom = (dirs[..., :2] * n[:, None]).sum(-1)                          # (b, R)
        t = ((centers[:, k] - origin[:, :2]) * n).sum(-1, keepdim=True) / torch.where(denom.abs() < 1e-6, -1e-6, denom)
        p = origin[:, None, :] + t.unsqueeze(-1) * dirs
        s = ((p[..., :2] - centers[:, None, k]) * right[:, None]).sum(-1)
        u = (0.5 + s / ew) * w
        v = (1.0 - p[..., 2] / eh) * h
        inside = on[:, None] & (t > t_min) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        hd = torch.remainder(torch.round((yaw[:, k] - az) / (2 * math.pi / NH)), NH).long()
        ph = (torch.remainder(phase[:, k], 1.0) * NP).long().clamp(0, NP - 1)
        ch = (seed[:, k] * 3.1).long() % C
        ui, vi = u.long().clamp(0, w - 1), v.long().clamp(0, h - 1)
        bi = torch.arange(b, device=dirs.device)[:, None].expand(b, R)
        px = rgba[ch[bi], hd[bi], ph[bi], vi, ui]                             # (b, R, 4)
        dz = sdepth[ch[bi], hd[bi], ph[bi], vi, ui].float()
        hit = inside & (px[..., 3] > 127)
        t_hit = t - dz / denom.abs().clamp_min(1e-3)
        better = hit & (t_hit < t_best)
        t_best = torch.where(better, t_hit, t_best)
        col = torch.where(better.unsqueeze(-1), px[..., :3].float() / 255.0, col)
    return t_best, col


def _photo_albedo(u, v, pattern, seed, albedo):
    bank, prob = _PHOTO["bank"], _PHOTO["prob"]
    if bank is None or prob <= 0.0:
        return albedo
    eligible = torch.zeros_like(pattern, dtype=torch.bool)
    for p in _PHOTO_PATTERNS:
        eligible |= pattern == p
    use = eligible & (torch.frac(seed * 0.37) < prob)
    if not bool(use.any()):
        return albedo
    T, S = bank.shape[0], bank.shape[1]
    tid = (seed * 13.7).long() % T
    tile = _PHOTO["tile_m"]
    ui = (torch.frac(u / tile + torch.frac(seed * 0.71)) * S).long().clamp(0, S - 1)
    vi = ((1.0 - torch.frac(v / tile)) * S).long().clamp(0, S - 1)
    return torch.where(use.unsqueeze(-1), bank[tid, vi, ui], albedo)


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
    card = (pattern == 0) | (pattern == 4)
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
    albedo = _photo_albedo(u, v, pattern, seed, albedo)
    # wooden pallet under cardboard / wrap
    pallet = ((pattern == 0) | wrap) & (zb < 0.14) & ~top
    wood = torch.tensor([0.55, 0.42, 0.28], device=albedo.device) * (0.85 + 0.2 * n1).unsqueeze(-1)
    gap = pallet & (zb > 0.03) & (zb < 0.11) & (torch.remainder(u + 0.05, 0.4) > 0.12)
    albedo = torch.where(pallet.unsqueeze(-1), wood, albedo)
    albedo = torch.where(gap.unsqueeze(-1), albedo * 0.15, albedo)

    # person (x = facing direction): shoes, trousers with a gap between the legs,
    # jacket in the base colour with optional reflective stripes, skin, hair on top / back
    person = pattern == 5
    if bool(person.any()):
        dev = albedo.device
        trousers = torch.tensor([[0.12, 0.13, 0.18], [0.25, 0.25, 0.27], [0.42, 0.37, 0.28]], device=dev)
        tr = trousers[(seed * 7.13).long() % 3] * (0.9 + 0.1 * n1).unsqueeze(-1)
        skin = torch.tensor([0.80, 0.62, 0.50], device=dev) * (0.6 + 0.4 * torch.frac(seed * 0.61)).unsqueeze(-1)
        stripes = (torch.frac(seed * 0.29) < 0.5) & (((zb - 1.05).abs() < 0.03) | ((zb - 1.28).abs() < 0.03))
        out = torch.where(stripes.unsqueeze(-1), torch.full_like(albedo, 0.85), albedo)
        legs = zb < 0.85
        out = torch.where(legs.unsqueeze(-1), tr, out)
        leg_gap = legs & (zb > 0.1) & (axis == 0) & (u.abs() < 0.035)
        out = torch.where(leg_gap.unsqueeze(-1), tr * 0.35, out)
        out = torch.where((zb < 0.07).unsqueeze(-1), torch.full_like(out, 0.06), out)
        head = zb > 1.46
        out = torch.where(head.unsqueeze(-1), skin, out)
        hair = head & (top | ((axis == 0) & (p_l[:, 0] < 0)) | (zb > 1.66))
        out = torch.where(hair.unsqueeze(-1), torch.full_like(out, 0.08), out)
        albedo = torch.where(person.unsqueeze(-1), out, albedo)
    # AMR (low-deck warehouse robot): white body, dark skirt with a status light strip, dark lift deck
    amr = pattern == 6
    if bool(amr.any()):
        light = torch.tensor([0.20, 0.55, 0.95], device=albedo.device).expand_as(albedo)
        albedo = torch.where((amr & (zb < 0.12) & ~top).unsqueeze(-1), torch.full_like(albedo, 0.07), albedo)
        albedo = torch.where((amr & ~top & (zb > 0.07) & (zb < 0.09)).unsqueeze(-1), light, albedo)
        deck = amr & top & (p_l[:, 0].abs() < 0.3) & (p_l[:, 1].abs() < 0.2)
        albedo = torch.where(deck.unsqueeze(-1), torch.full_like(albedo, 0.15), albedo)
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
    phase: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw boxes into splat renders. rgb (B, H, W, 3), depth (B, H, W) z-depth; returns both updated.

    With a person atlas loaded (``set_person_sprites``) and walk ``phase`` (B, K) given, person slots are
    drawn as animated sprites; their boxes still cast the floor shadow.
    """
    B, H, W, _ = rgb.shape
    if not bool(active.any()):
        return rgb, depth
    rgb, depth = rgb.clone(), depth.clone()
    light = _LIGHT.to(rgb.device)
    person = (pattern[0] == 5) if (phase is not None and people_sprites_on()) else None
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        if not bool(active[sl].any()):
            continue
        dirs = pixel_rays(K, W, H, cam_rot_w[sl])
        box_on = active[sl] & ~person if person is not None else active[sl]
        t, k, p_l, axis = ray_boxes(cam_pos_w[sl], dirs, centers[sl], yaw[sl], half, box_on, t_min=0.05)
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
        if person is not None and bool(person.any()):
            near = torch.minimum(torch.where(front, t, torch.full_like(t, float("inf"))), d_splat)
            tp, cp = _sprite_layer(cam_pos_w[sl], dirs, centers[sl], yaw[sl], active[sl], person, seed[sl], phase[sl])
            show = torch.isfinite(tp) & (tp < near)
            img = torch.where(show.unsqueeze(-1), cp, img)
            dz = depth[sl].view(t.shape[0], -1)
            dz[show] = tp[show]
        rgb[sl] = img.view(-1, H, W, 3)
    return rgb, depth


def random_style(n: int, slots: torch.Tensor, device, generator=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-box texture for slot ids ``slots`` (k,): pattern (n, k), base colour (n, k, 3), noise seed (n, k)."""
    k = len(slots)

    def r(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    pattern = torch.tensor(SLOT_PATTERNS, device=device)[slots].expand(n, k).clone()
    pallet = (slots == 0).expand(n, k)
    pattern = torch.where(pallet, (r(n, 1) < 0.5).long().expand(n, k), pattern)   # cardboard or wrap
    palette = torch.tensor([
        [0.63, 0.48, 0.32],   # cardboard
        [0.82, 0.83, 0.84],   # shrink wrap
        [0.15, 0.30, 0.65],   # blue crate
        [0.95, 0.75, 0.10],   # safety yellow
        [0.60, 0.45, 0.30],   # loose carton
        [0.90, 0.85, 0.10],   # person jacket (replaced below)
        [0.85, 0.86, 0.87],   # AMR body
    ], device=device)
    crate_colors = torch.tensor([[0.15, 0.25, 0.45], [0.35, 0.35, 0.38], [0.22, 0.23, 0.25], [0.45, 0.46, 0.48]],
                                device=device)
    jackets = torch.tensor([[0.90, 0.85, 0.10], [0.95, 0.45, 0.08], [0.15, 0.25, 0.55], [0.60, 0.12, 0.12],
                            [0.35, 0.35, 0.38], [0.85, 0.85, 0.85]], device=device)
    color = palette[pattern]
    crate = pattern == 2
    pick = torch.randint(0, 4, (n, k), device=device, generator=generator)
    color = torch.where(crate.unsqueeze(-1), crate_colors[pick], color)
    jacket = torch.randint(0, len(jackets), (n, k), device=device, generator=generator)
    color = torch.where((pattern == 5).unsqueeze(-1), jackets[jacket], color)
    color = (color * (0.8 + 0.4 * r(n, k, 1))).clamp(0, 1)
    return pattern, color, r(n, k) * 100.0
