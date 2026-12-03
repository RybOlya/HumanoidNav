"""Change the policy inputs of a navigator checkpoint so it loads into a different observation layout.

``--start/--count`` remove entries: turning docking off removes ``goal_pose`` (4 values right after
``goal``, policy columns 12-15).

``--expand START LEN H`` turns the block [START, START + LEN) into H stacked copies, oldest first (Isaac
Lab's history order), e.g. the camera features with ``WH_CAMERA_HISTORY=3``. The trained weights go to the
newest copy and the older copies start at zero, so the converted policy acts exactly like the original
until training finds a use for the past frames. Their normalizer statistics are copied from the block.
Indices of ``--expand`` refer to the layout after the removal.

Actor and critic both start with the ``policy`` group, so the same columns change in each first MLP layer,
in the observation normalizers and in Adam's moment estimates of those layers. Everything else is kept.

    pixi run isaacsim-python scripts/splat/drop_obs_columns.py \
        --checkpoint logs/rsl_rl/g1_warehouse_nav/<run>/model_5048.pt --start 12 --count 4 --expand 15 448 3 \
        --out logs/rsl_rl/g1_warehouse_nav/<new_run>/model_5048.pt
"""

import argparse
import os

import torch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--start", type=int, default=12)
parser.add_argument("--count", type=int, default=4)
parser.add_argument("--expand", type=int, nargs=3, metavar=("START", "LEN", "H"), default=None)
args = parser.parse_args()

ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)


def drop(t: torch.Tensor) -> torch.Tensor:
    keep = torch.ones(t.shape[1], dtype=torch.bool)
    keep[args.start: args.start + args.count] = False
    return t[:, keep]


def expand(t: torch.Tensor, fill_old: str) -> torch.Tensor:
    """Columns [s, s+n) -> H copies; older copies are zeros (weights) or the same values (statistics)."""
    if args.expand is None:
        return t
    s, n, h = args.expand
    block = t[:, s: s + n]
    old = torch.zeros_like(block) if fill_old == "zero" else block
    return torch.cat([t[:, :s]] + [old] * (h - 1) + [block, t[:, s + n:]], dim=1)


def convert(t: torch.Tensor, fill_old: str) -> torch.Tensor:
    return expand(drop(t) if args.count > 0 else t, fill_old)


first_layer_shapes = []
for net in ("actor_state_dict", "critic_state_dict"):
    sd = ckpt[net]
    first_layer_shapes.append(tuple(sd["mlp.0.weight"].shape))
    sd["mlp.0.weight"] = convert(sd["mlp.0.weight"], "zero")
    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        sd[k] = convert(sd[k], "copy")
    print(f"{net}: mlp.0.weight {first_layer_shapes[-1]} -> {tuple(sd['mlp.0.weight'].shape)}")

n_opt = 0
for state in ckpt.get("optimizer_state_dict", {}).get("state", {}).values():
    for k in ("exp_avg", "exp_avg_sq"):
        if k in state and tuple(state[k].shape) in first_layer_shapes:
            state[k] = convert(state[k], "zero")
            n_opt += 1
print(f"optimizer moments changed: {n_opt} (expect 4)")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save(ckpt, args.out)
print(f"wrote {args.out} (iteration {ckpt.get('iter')})")
