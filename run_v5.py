"""Rebuild the accepted case-9 V5 from local inputs into a new standalone bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "case9"
VIEWS = ("F", "L", "R")


def verify_inputs(depth):
    report = json.loads((depth / "report.json").read_text())
    outlines = json.loads((DATA / "head_rois.json").read_text())["photo_sha256"]
    for view in VIEWS:
        photo = DATA / "photos" / f"{view}_img_cross.jpg"
        if not (hashlib.sha256(photo.read_bytes()).hexdigest() == outlines[view]
                == report["views"][view]["source_sha256"]):
            raise ValueError(f"{view}: JPEG, head outline and depth must refer to the same photograph")


def install_viewer(model):
    references = json.loads((DATA / "reference.json").read_text())["views"]
    for view in VIEWS:
        ref = references[view]
        x, y, w, h = ref["crop_xywh"]
        with Image.open(DATA / "photos" / f"{view}_img_cross.jpg") as photo:
            photo.crop((x, y, x + w, y + h)).save(model / ref["file"], quality=93)
    for name in ("reference.json", "review_camera.json"):
        shutil.copyfile(DATA / name, model / name)
    shutil.copyfile(ROOT / "web/viewer.html", model / "viewer.html")
    shutil.copytree(ROOT / "web/vendor", model / "vendor")


def rebuild(output, checkpoint, depth_python, lighting):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new --output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v5-build-", dir=output.parent) as tmp:
        work = Path(tmp)
        bundle = work / "bundle"
        bundle.mkdir(mode=0o700)

        def stage(script, *args, python=sys.executable):
            print(f"\n== {script} ==", flush=True)
            subprocess.run([python, ROOT / "src" / script, *args], cwd=work, check=True,
                           env={**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "3"})

        depth = DATA / "depth"
        photos = DATA / "photos"
        masks = DATA / "head_rois.json"
        profile = DATA / "front_profile.json"
        if checkpoint is not None:
            depth = work / "depth"
            stage("whole_image_depth.py", "--source", photos, "--checkpoint", checkpoint,
                  "--resolution", "896", "--side-pitch", "-0.684685", "0.324631",
                  "--output", depth, python=depth_python)
        verify_inputs(depth)

        visible, crown, refined, baseline = (work / name for name in ("visible", "crown", "refined", "baseline"))
        model = bundle / "v5"
        stage("fuse_head_case9.py", "--depth", depth, "--roi", masks, "--output", visible)
        stage("complete_head_crown.py", "--input", visible, "--output", crown)
        stage("refine_case9_nose.py", "--input", crown, "--output", refined)
        stage("texture_head_case9.py", "--mesh", refined / "mesh.npz", "--inference", depth,
              "--images", photos, "--masks", masks, "--native-density", "--gutter", "14",
              "--graphcut-seams", "--seam-leveling", "--extend-crown", "--output", refined)
        stage("anchor_front_head_texture.py", "--base", refined, "--observations", profile,
              "--photos", photos, "--inference", depth, "--masks", masks, "--output", baseline)
        for name in ("mesh.npz", "camera.json", "texture_report.json"):
            shutil.copyfile(refined / name, baseline / name)
        stage("harmonize_head_texture.py", "--base", baseline, "--inference", depth, "--images", photos,
              "--masks", masks, "--frontal-profile", profile, "--output", model)
        stage("audit_head_fusion.py", "--base", baseline, "--candidate", model, "--photos", photos,
              "--masks", masks, "--review", DATA / "review_camera.json", "--output", model)
        for directory, name in ((crown, "geometry_report.json"), (refined, "nose_geometry_report.json"),
                                (refined, "texture_report.json"), (baseline, "front_texture_report.json")):
            shutil.copyfile(directory / name, model / name)
        shutil.copyfile(depth / "report.json", model / "depth_report.json")
        install_viewer(model)
        if lighting:
            stage("head_photo_appearance.py", "--model", model)
        bundle.rename(output)
    print(f"\nV5: {output / 'v5/viewer.html'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory; existing results are never overwritten.")
    parser.add_argument("--checkpoint", type=Path, help="Recompute depth with a local DA3-LARGE checkpoint instead of the saved depth.")
    parser.add_argument("--depth-python", type=Path, help="Optional separate CUDA/DA3 Python executable.")
    parser.add_argument("--with-photo-lighting", action="store_true", help="Also generate the optional capture-light materials and comparison.")
    args = parser.parse_args()
    if args.depth_python and not args.checkpoint:
        parser.error("--depth-python requires --checkpoint")
    rebuild(args.output.absolute(), args.checkpoint.resolve() if args.checkpoint else None,
            args.depth_python.absolute() if args.depth_python else sys.executable, args.with_photo_lighting)
