"""Reconstruct one prepared Beining triplet with the subject-independent V5 stages."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from beining_inputs import VIEWS, write_json
from beining_camera_fit import calibrate
from complete_head_crown import UnsupportedCrown, complete_crown
from file_hash import digest
from fuse_head_case9 import reconstruct
from texture_head_case9 import project, rasterize, read_mask, read_mesh


SRC = Path(__file__).resolve().parent


def jaw_support(scene, masks, sources):
    vertices, faces, _, _ = read_mesh(scene / "mesh.npz")
    graph = coo_matrix((np.ones(faces.size, dtype=bool), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                       shape=(len(vertices), len(vertices)))
    size, polygons = read_mask(masks)
    coverage, iou = {}, {}
    for v, cam in json.loads((scene / "camera.json").read_text())["views"].items():
        wh = cam["frame_size_wh"]
        xy, z = project(vertices, np.asarray(cam["intrinsics"]), np.asarray(cam["world_to_camera"]))
        ids, _, _, _, _ = rasterize(xy.astype(np.float32), faces, *wh, z.astype(np.float32))
        observed = ids >= 0
        contour = (polygons[v]+.5)*wh/np.array(size)-.5
        head = cv2.fillPoly(np.zeros_like(ids, dtype=np.uint8), [np.rint(contour*16).astype(np.int32)], 1, shift=4) > 0
        lm = (np.array(sources[v]["landmarks68_native"])+.5)*wh/np.array(sources[v]["native_wh"])-.5
        jaw = head & (np.arange(head.shape[0])[:, None] > lm[48:55, 1].mean())
        if not jaw.any():
            raise ValueError(f"{v}: no measured lower-face silhouette")
        coverage[v] = float((observed & jaw).sum()/jaw.sum())
        iou[v] = float((observed & head).sum()/(observed | head).sum())
    return {"components": int(connected_components(graph, directed=False, return_labels=False)),
            "lower_face_mask_coverage": coverage, "head_silhouette_iou": iou}


def build(inputs, output, face_mesh=None, inspect_features=False, open_top=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not inputs.name.isascii() or not inputs.name.isdecimal():
        raise ValueError(f"Not an eligible test set: {inputs.name}")
    depth, photos = inputs / "depth", inputs / "photos"
    masks, profile = inputs / "head_rois.json", inputs / "front_profile.json"
    sources = json.loads((inputs / "sources.json").read_text())
    outlines = json.loads(masks.read_text())
    inference = json.loads((depth / "report.json").read_text())
    hashes = [digest(photos / f"{view}_img_cross.jpg") for view in VIEWS]
    if sources["case"] != inputs.name or len(set(hashes)) != 3 or inference["side_camera_pitch_adjustments_degrees"] != [0, 0]:
        raise ValueError("Expected distinct photographs, their own set ID and no borrowed pitch calibration")
    for view, sha in zip(VIEWS, hashes):
        if not (sha == inference["views"][view]["source_sha256"] == sources["views"][view]["sha256"]
                == outlines["photo_sha256"][view]):
            raise ValueError(f"{inputs.name}/{view}: source/mask/depth mismatch")
    output.parent.mkdir(exist_ok=True, parents=True, mode=0o700)

    def stage(script, *args):
        print(f"== {inputs.name}: {script} ==", flush=True)
        subprocess.run([sys.executable, SRC / script, *args], check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})

    with TemporaryDirectory(prefix=f".building-{inputs.name}-", dir=output.parent) as tmp:
        work = Path(tmp)
        depth, alignment = calibrate(inputs, depth, work / "depth", face_mesh, inspect_features=inspect_features)
        visible, base, anchor, final = (work / s for s in ("visible", "base", "anchor", "final"))
        reconstruct(depth, masks, visible, 150000, .73, 10, record_support=open_top)
        silhouette = None
        if alignment["applied"]:
            raw = jaw_support(visible, masks, sources["views"])
            silhouette = {"standard": raw, "selected": "standard"}
            if raw["components"] > 1 and min(raw["lower_face_mask_coverage"].values()) < .85:
                # Another view can veto a real jaw sample when the face moved relative to the rig.
                candidate = work / "own_outlines"
                reconstruct(depth, masks, candidate, 150000, .73, 0, record_support=open_top)
                own = jaw_support(candidate, masks, sources["views"])
                silhouette["own_outlines"] = own
                if (own["components"] == 1
                        and min(own["lower_face_mask_coverage"].values()) > min(raw["lower_face_mask_coverage"].values()) + .10
                        and all(own["head_silhouette_iou"][v] >= raw["head_silhouette_iou"][v] - .07 for v in VIEWS)):
                    visible = candidate
                    silhouette["selected"] = "own_outlines"
        camera = json.loads((visible / "camera.json").read_text())
        geom = json.loads((visible / "geometry_report.json").read_text())
        if silhouette is not None:
            geom["silhouette_validation"] = silhouette
        with np.load(visible / "mesh.npz", allow_pickle=False) as observed:
            try:
                if open_top:
                    raise UnsupportedCrown("Open display: do not infer a crown surface")
                if max(r["clipped_top_width_fraction"] for r in sources["views"].values()) > .02:
                    raise UnsupportedCrown("Head outline is cropped by the upper photo boundary")
                if sources.get("crown_occluded"):
                    raise UnsupportedCrown("Capture fixture obscures the crown in the original views")
                mesh, audit = complete_crown(observed, camera, geom)
                audit["status"] = "inferred"
            except UnsupportedCrown as exc:
                mesh = dict(observed)
                mesh["crown_face_mask"] = np.zeros(len(mesh["faces"]), dtype=bool)
                audit = {"status": "observed_only", "reason": str(exc), "added_triangles": 0}
                print(f"{inputs.name}: observed surface only: {exc}", flush=True)
        if inspect_features:
            from beining_feature_stereo import apply_surface_fit
            depth = apply_surface_fit(mesh, camera["views"], sources["views"], photos, depth, work/"photo_depth", alignment)
        if open_top:
            from beining_photo_binding import bind_photos
            depth = bind_photos(mesh, camera["views"], sources["views"], photos, depth, work/"bound_depth", alignment)
        base.mkdir()
        np.savez_compressed(base / "mesh.npz", **mesh)
        geom.update(crown_repair=audit, vertex_count=len(mesh["vertices"]), triangle_count=len(mesh["faces"]),
                    nose_correction=alignment.get("photometric_surface_fit", {}).get("applied", False))
        write_json(base / "geometry_report.json", geom)
        if (alignment.get("photometric_surface_fit", {}).get("applied") or
                any(r["applied"] for r in alignment.get("photographic_projector_check", {}).values())):
            write_json(base / "camera.json", camera)
        else:
            shutil.copyfile(visible / "camera.json", base / "camera.json")
        stage("texture_head_case9.py", "--mesh", base / "mesh.npz", "--inference", depth,
              "--images", photos, "--masks", masks, "--native-density", "--gutter", "14",
              "--graphcut-seams", "--seam-leveling", *(("--extend-crown",) if not open_top else ()), "--output", base)
        stage("anchor_front_head_texture.py", "--base", base, "--observations", profile, "--photos", photos,
              "--inference", depth, "--masks", masks, "--output", anchor)
        for name in ("mesh.npz", "camera.json", "texture_report.json"):
            shutil.copyfile(base / name, anchor / name)
        stage("harmonize_head_texture.py", "--base", anchor, "--inference", depth, "--images", photos,
              "--masks", masks, "--frontal-profile", profile, "--output", final)
        for name, folder in (("geometry_report.json", base), ("texture_report.json", base),
                             ("front_texture_report.json", anchor), ("sources.json", inputs),
                             ("front_profile.json", inputs), ("head_rois.json", inputs), ("outlines.jpg", inputs)):
            shutil.copyfile(folder / name, final / name)
        shutil.copyfile(depth / "report.json", final / "depth_report.json")
        write_json(final / "alignment_report.json", alignment)
        if alignment["applied"]:
            shutil.copytree(depth, final / "depth")
            provenance = json.loads((final/"depth_report.json").read_text())
            provenance["registration"] = alignment
            write_json(final/"depth_report.json", provenance)
            write_json(final/"depth/report.json", provenance)
        final.rename(output)
    print(f"Model ready: {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--face-mesh", type=Path, help="Local verified MediaPipe FaceMesh ONNX for difficult registrations")
    p.add_argument("--inspect-features", action="store_true", help="Also test eye and nose reprojection separately")
    p.add_argument("--open-top", action="store_true", help="Retain depth-support evidence and do not infer a crown")
    a = p.parse_args()
    build(a.inputs.resolve(), a.output.absolute(), a.face_mesh, a.inspect_features, a.open_top)
