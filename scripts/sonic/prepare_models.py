"""Batched copies of the released SONIC tracker ONNX models (the release is fixed to batch 1).

- model_decoder_batched.onnx: decoder with a free batch dimension.
- model_encoder_g1_batched.onnx: only the "g1" (robot motion) path of the encoder. The release
  stacks its three encoders along the batch axis and picks one by index, which mixes samples
  once the batch is larger than one, so the planner-driven g1 path is cut out.

Both are checked against the batch-1 originals on random inputs.

    pixi run python scripts/sonic/prepare_models.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import onnx
from onnx import helper, numpy_helper, utils

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def free_batch(m: onnx.ModelProto) -> int:
    """Leading dim of inputs/outputs -> "B"; leading 1 of constant Reshape shapes -> -1."""
    for v in list(m.graph.input) + list(m.graph.output):
        d = v.type.tensor_type.shape.dim
        if len(d) and d[0].dim_value == 1:
            d[0].dim_param = "B"
    del m.graph.value_info[:]
    inits = {i.name: i for i in m.graph.initializer}
    consts = {n.output[0]: n for n in m.graph.node if n.op_type == "Constant"}
    patched = 0
    for n in m.graph.node:
        if n.op_type != "Reshape":
            continue
        if n.input[1] in inits:
            t = inits[n.input[1]]
        elif n.input[1] in consts:
            t = consts[n.input[1]].attribute[0].t
        else:
            continue
        arr = numpy_helper.to_array(t)
        if arr.ndim == 1 and arr.size and arr[0] == 1 and -1 not in arr:
            arr = arr.copy()
            arr[0] = -1
            t.CopyFrom(numpy_helper.from_array(arr, t.name))
            patched += 1
    return patched


def g1_encoder(src: str, dst: str) -> None:
    tmp = dst + ".tmp"
    out = next(n.output[0] for n in onnx.load(src).graph.node if n.name == "/quantizer/Reshape_1")
    utils.extract_model(src, tmp, ["obs_dict"], [out])
    m = onnx.load(tmp)
    os.remove(tmp)
    m.graph.initializer.append(numpy_helper.from_array(np.array([-1, 64], np.int64), "tok_shape"))
    m.graph.node.append(helper.make_node("Reshape", [out, "tok_shape"], ["encoded_tokens"], name="tok_flatten"))
    del m.graph.output[:]
    m.graph.output.append(helper.make_tensor_value_info("encoded_tokens", onnx.TensorProto.FLOAT, [1, 64]))
    free_batch(m)
    onnx.save(m, dst)


def check(ref_path: str, new_path: str, dim: int, mode0: bool) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    a = ort.InferenceSession(ref_path, so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(new_path, so, providers=["CPUExecutionProvider"])
    x = (0.5 * np.random.default_rng(0).standard_normal((32, dim))).astype(np.float32)
    if mode0:
        x[:, 0] = 0.0
    ref = np.concatenate([a.run(None, {"obs_dict": x[i : i + 1]})[0] for i in range(len(x))])
    return float(np.abs(b.run(None, {"obs_dict": x})[0] - ref).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_dir", default=os.path.join(
        _ROOT, "external/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release"))
    args = ap.parse_args()
    d = args.policy_dir
    m = onnx.load(os.path.join(d, "model_decoder.onnx"))
    free_batch(m)
    onnx.save(m, os.path.join(d, "model_decoder_batched.onnx"))
    g1_encoder(os.path.join(d, "model_encoder.onnx"), os.path.join(d, "model_encoder_g1_batched.onnx"))
    err_d = check(os.path.join(d, "model_decoder.onnx"), os.path.join(d, "model_decoder_batched.onnx"), 994, False)
    err_e = check(os.path.join(d, "model_encoder.onnx"), os.path.join(d, "model_encoder_g1_batched.onnx"), 1762, True)
    print(f"decoder batched: max diff {err_d:.2e}; g1 encoder batched: max diff {err_e:.2e}")
    if max(err_d, err_e) > 1e-4:
        raise SystemExit("batched models disagree with the release")


if __name__ == "__main__":
    main()
