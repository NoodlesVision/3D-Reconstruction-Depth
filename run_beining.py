"""Rebuild local three-view Cross photo sets into a new private result tree."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def run(args):
    if args.trim_top and not args.refine_display:
        raise ValueError("--trim-top requires --refine-display")
    source, output = args.source.resolve(strict=True), args.output.absolute()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new --output outside the photograph directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    review = args.outline_review.resolve(strict=True) if args.outline_review else None
    checkpoint = args.checkpoint.resolve(strict=True)
    parser = args.parser.resolve(strict=True)
    face_mesh = args.face_mesh.resolve(strict=True) if args.face_mesh else None
    with TemporaryDirectory(prefix=".beining-build-", dir=output.parent) as tmp:
        work = Path(tmp)
        inputs, models = work / "inputs", work / "results"

        def stage(script, *arguments):
            subprocess.run([sys.executable, ROOT / "src" / script, *arguments], check=True, cwd=work,
                           env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})

        stage("beining_inputs.py", "--source", source, "--work", inputs,
              "--parser", parser, *(("--outline-review", review) if review else ()),
              *(("--skip-one",) if args.skip_one else ()))
        for k in json.loads((inputs / "batch.json").read_text())["sets"]:
            print(f"\n== Beining {k} ==", flush=True)
            stage("whole_image_depth.py", "--source", inputs / k / "photos", "--output", inputs / k / "depth",
                  "--checkpoint", checkpoint, "--resolution", "896", "--side-pitch", "0", "0")
            base = work / "photographic" / k if args.refine_display else models / k
            stage("beining_case.py", "--inputs", inputs / k, "--output", base,
                  *(("--face-mesh", face_mesh) if face_mesh else ()),
                  *(("--inspect-features", "--open-top") if args.refine_display else ()))
            if args.refine_display:
                stage("beining_display.py", "--inputs", inputs / k, "--model", base, "--output", models / k,
                      *(("--trim-top",) if args.trim_top else ()))
                stage("audit_beining_features.py", "--inputs", inputs / k, "--before", base, "--after", models / k)
                stage("audit_beining_material.py", "--inputs", inputs / k, "--before", base, "--after", models / k)
        stage("beining_delivery.py", "--inputs", inputs, "--models", models)
        if review:
            shutil.copyfile(review, models / "outline_review.json")
        models.rename(output)
    print(f"\nVerified batch: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "beining-test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Local official DA3-LARGE checkpoint")
    p.add_argument("--parser", type=Path, required=True, help="Pinned local BiSeNet ResNet-18 ONNX file")
    p.add_argument("--outline-review", type=Path, help="Optional local hash-bound fixture exclusions")
    p.add_argument("--face-mesh", type=Path, help="Optional local MediaPipe FaceMesh ONNX for difficult registrations")
    p.add_argument("--refine-display", action=argparse.BooleanOptionalAction, default=True,
                   help="Default: refine material, leaving the reconstructed crown untouched; --no-refine-display requests the historical photographic base")
    p.add_argument("--trim-top", action="store_true", help="Use the historical flat open rim instead of the original crown edge")
    p.add_argument("--skip-one", action="store_true", help="Explicitly exclude set 1 (previous batch scope)")
    a = p.parse_args()
    run(a)
