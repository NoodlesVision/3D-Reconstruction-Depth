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
    photos = getattr(args, "photos", None)
    source, output = args.source.resolve(strict=not photos), args.output.absolute()
    if not photos and not source.is_dir():
        raise NotADirectoryError(source)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new --output outside the photograph directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    review = args.outline_review.resolve(strict=True) if args.outline_review else None
    checkpoint = args.checkpoint.resolve(strict=True)
    parser = args.parser.resolve(strict=True)
    face_mesh = args.face_mesh.resolve(strict=True) if args.face_mesh else None
    cases = getattr(args, "case", None) or []
    if len(set(cases)) != len(cases) or any(not k.isascii() or not k.isdecimal() for k in cases):
        raise ValueError("Use distinct numeric case IDs")
    if photos and len(cases) != 1:
        raise ValueError("--photos requires exactly one --case")
    with TemporaryDirectory(prefix=".beining-build-", dir=output.parent) as tmp:
        work = Path(tmp)
        inputs, models = work / "inputs", work / "results"
        input_selection = None
        if photos:
            source = work / "selected"
            triplet = source / cases[0]
            triplet.mkdir(parents=True, mode=0o700)
            resolved = [photo.resolve(strict=True) for photo in photos]
            if len(resolved) != 3 or len(set(resolved)) != 3 or any(not p.is_file() for p in resolved):
                raise ValueError("Expected three distinct input photo files in F, L, R order")
            input_selection = dict(zip(("F", "L", "R"), map(str, resolved)))
            for view, photo in input_selection.items():
                shutil.copyfile(photo, triplet / f"{view}_img_cross.jpg")

        def stage(script, *arguments):
            subprocess.run([sys.executable, ROOT / "src" / script, *arguments], check=True, cwd=work,
                           env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})

        stage("beining_inputs.py", "--source", source, "--work", inputs,
              "--parser", parser, *(("--outline-review", review) if review else ()),
              *(value for case in cases for value in ("--case", case)))
        display = work / "display"
        for k in json.loads((inputs / "batch.json").read_text())["sets"]:
            print(f"\n== Beining {k} ==", flush=True)
            stage("whole_image_depth.py", "--source", inputs / k / "photos", "--output", inputs / k / "depth",
                  "--checkpoint", checkpoint, "--resolution", "896", "--side-pitch", "0", "0")
            base = work / "photographic" / k
            stage("beining_case.py", "--inputs", inputs / k, "--output", base,
                  *(("--face-mesh", face_mesh) if face_mesh else ()))
            stage("beining_display.py", "--inputs", inputs / k, "--model", base, "--output", display / k)
        stage("beining_rim.py", "--base", display, "--inputs", inputs, "--output", models)
        if review:
            shutil.copyfile(review, models / "outline_review.json")
        if input_selection:
            selected = json.loads((inputs / cases[0] / "sources.json").read_text())
            report = {view: {"source_file": path, "sha256": selected["views"][view]["sha256"]}
                      for view, path in input_selection.items()}
            (models / "input_selection.json").write_text(json.dumps({"case": cases[0], "views": report}, indent=2)+"\n")
        models.rename(output)
    print(f"\nVerified batch: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "beining-test")
    p.add_argument("--case", action="append", help="Process only this numeric case ID; repeat for several cases")
    p.add_argument("--photos", nargs=3, type=Path, metavar=("F", "L", "R"), help="Explicit source photos for one case")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Local official DA3-LARGE checkpoint")
    p.add_argument("--parser", type=Path, required=True, help="Pinned local BiSeNet ResNet-18 ONNX file")
    p.add_argument("--outline-review", type=Path, help="Optional local hash-bound fixture exclusions")
    p.add_argument("--face-mesh", type=Path, help="Optional local MediaPipe FaceMesh ONNX for difficult registrations")
    a = p.parse_args()
    run(a)
