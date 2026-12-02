"""Estimate shared cameras and depth from the three complete Cross photographs."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from depth_anything_3.cfg import create_object
from depth_anything_3.utils.io.input_processor import InputProcessor
from depth_anything_3.utils.io.output_processor import OutputProcessor
from file_hash import digest


VIEWS = ("F", "L", "R")
REVISION = "c54c26b16ec04d218e8d584ecf4bce082a9fcc20"
CHECKPOINT_HASHES = {
    "config.json": "744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5",
    "model.safetensors": "eaf2ae06df55889ad23eb245c82e2dd2a30c0cbf7e3d873a118fa5ed27a3e421",
}


def adjust_pitch(world_to_camera, degrees):
    angle = np.deg2rad(degrees)
    sin, cos = np.sin(angle), np.cos(angle)
    rotation = np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
    result = world_to_camera.copy()
    result[:3] = rotation @ result[:3]
    return result


def load_da3_large(checkpoint):
    for name, fingerprint in CHECKPOINT_HASHES.items():
        if digest(checkpoint / name) != fingerprint:
            raise ValueError(f"{name}: expected the official DA3-LARGE checkpoint at {REVISION}")
    spec = json.loads((checkpoint / "config.json").read_text())
    if spec["model_name"] != "da3-large":
        raise ValueError("This trial expects the published DA3-LARGE checkpoint")
    network = create_object(OmegaConf.create(spec["config"])).eval()
    state = load_file(str(checkpoint / "model.safetensors"))
    if not all(key.startswith("model.") for key in state):
        raise ValueError("Unexpected checkpoint format")
    missing, unexpected = network.load_state_dict(
        {key.removeprefix("model."): value for key, value in state.items()}, strict=False,
    )
    allowed = {
        f"head.scratch.output_conv2_aux.{index}.2.{kind}"
        for index in (1, 2, 3) for kind in ("weight", "bias")
    }
    if set(missing) - allowed or unexpected:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unexpected}")
    del state
    return network.to("cuda")


def predict(source, checkpoint, output, resolution, side_pitch):
    """Run independently of any earlier reconstruction for this capture."""
    torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    paths = [source / f"{view}_img_cross.jpg" for view in VIEWS]
    sizes = []
    for path in paths:
        with Image.open(path) as photo:
            sizes.append(photo.size)
    if len(set(sizes)) != 1:
        raise ValueError("The capture triplet must have one shared frame size")
    images, _, _ = InputProcessor()(
        [str(path) for path in paths], process_res=resolution,
        process_res_method="upper_bound_resize", sequential=True,
    )
    network = load_da3_large(checkpoint)
    start = time.monotonic()
    print(f"Running DA3-LARGE on all pixels of three {images.shape[-1]} × {images.shape[-2]} frames", flush=True)
    with torch.inference_mode():
        prediction = OutputProcessor()(network(
            images[None].to("cuda"), extrinsics=None, intrinsics=None,
            ref_view_strategy="first", use_ray_pose=False,
        ))
    height, width = images.shape[-2:]
    if prediction.depth.shape != (len(VIEWS), height, width):
        raise ValueError("Predicted depth does not match the full resized frame")
    native_w, native_h = sizes[0]
    sx, sy = width / native_w, height / native_h
    frame = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    output.mkdir(parents=True, exist_ok=False)
    depth_summary = {}
    for idx, name in enumerate(VIEWS):
        depth = prediction.depth[idx].astype(np.float32)
        confidence = prediction.conf[idx].astype(np.float32)
        intrinsics = prediction.intrinsics[idx].astype(np.float64)
        w2c = np.eye(4)
        w2c[:3] = prediction.extrinsics[idx][:3]
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
        rotation = w2c[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or valid.mean() < .9:
            raise ValueError(f"Invalid pose or depth support for {name}")
        np.savez_compressed(
            output / f"{name}.npz", depth=depth, confidence=confidence, valid=valid,
            intrinsics=intrinsics, world_to_camera=adjust_pitch(w2c, (0, *side_pitch)[idx]),
            predicted_world_to_camera=w2c, native_to_frame=frame,
            native_width=native_w, native_height=native_h,
        )
        depth_summary[name] = {
            "source_sha256": digest(paths[idx]),
            "estimated_pixels": int(valid.sum()),
            "relative_depth_p01_p50_p99": np.quantile(depth[valid], [.01, .5, .99]).tolist(),
        }
    report = {
        "algorithm": "depth-anything/DA3-LARGE",
        "checkpoint_revision": REVISION,
        "native_size_wh": [native_w, native_h],
        "inference_size_wh": [width, height],
        "full_frame_resize_only": True,
        "no_semantic_mask": True,
        "pose_source": "joint full-image prediction",
        "side_camera_pitch_adjustments_degrees": list(side_pitch),
        "depth_unit": "relative",
        "device": torch.cuda.get_device_name(),
        "seconds": round(time.monotonic() - start, 2),
        "views": depth_summary,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=896)
    parser.add_argument("--side-pitch", nargs=2, type=float, default=(0., 0.), metavar=("L", "R"))
    args = parser.parse_args()
    predict(args.source, args.checkpoint, args.output, args.resolution, args.side_pitch)
