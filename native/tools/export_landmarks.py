"""One-time export on a packaging machine. Native binaries consume the verified ONNX files."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile

import torch


MANIFEST = Path(__file__).resolve().parents[1] / "models.lock"


def checksums():
    hashes = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        group, digest, path, _ = line.split()
        if group in ("export", "generated"):
            hashes[path] = digest
    return hashes


def require_digest(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def export_fan(checkpoint, path):
    model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 256, 256),
        path,
        input_names=["image"],
        output_names=["heatmaps"],
        opset_version=13,
        dynamo=False,
    )


def export_s3fd(source, checkpoint, path):
    spec = importlib.util.spec_from_file_location("s3fd_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.s3fd()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    names = ["image"] + [f"{key}{i}" for i in range(6) for key in ("scores", "offsets")]
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 680, 452),
        path,
        input_names=names[:1],
        output_names=names[1:],
        dynamic_axes={name: {2: f"{name}_height", 3: f"{name}_width"} for name in names},
        opset_version=13,
        dynamo=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_cache", type=Path)
    root = parser.parse_args().model_cache.resolve()
    sources = root / "landmark-sources"
    out = root / "landmarks-onnx"
    outputs = ("fan68.onnx", "s3fd.onnx")
    hashes = checksums()
    for name in ("2DFAN4-cd938726ad.zip", "s3fd-619a316812.pth", "net_s3fd.py"):
        require_digest(sources / name, hashes[f"landmark-sources/{name}"])
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in outputs:
        path = out / name
        if path.exists() or path.is_symlink():
            require_digest(path, hashes[f"landmarks-onnx/{name}"])
            print(f"Verified {path}")
        else:
            missing.append(name)
    if not missing:
        return
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out) as temp:
        staging = Path(temp)
        if "fan68.onnx" in missing:
            export_fan(sources / "2DFAN4-cd938726ad.zip", staging / "fan68.onnx")
        if "s3fd.onnx" in missing:
            export_s3fd(sources / "net_s3fd.py", sources / "s3fd-619a316812.pth", staging / "s3fd.onnx")
        for name in missing:
            require_digest(staging / name, hashes[f"landmarks-onnx/{name}"])
        for name in missing:
            os.replace(staging / name, out / name)
            print(f"Verified {out / name}")


if __name__ == "__main__":
    main()
