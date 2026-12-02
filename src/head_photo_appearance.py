"""Reproduce the captured lighting on the V5 surface without switching its photographic detail."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from anchor_front_head_texture import remap_field
from audit_head_fusion import audit, filtered_render, mip_chain
from file_hash import digest
from photo_metrics import capture_inputs, comparisons, original_scene, support
from harmonize_head_texture import atlas_raster, surface_samples
from texture_head_case9 import VIEWS, primary_normals, smoothstep, write_package


def camera_weights(direction, calibrated):
    a = direction/np.linalg.norm(direction)
    b = calibrated/np.linalg.norm(calibrated, axis=1, keepdims=True)
    chord2 = np.maximum(0, 2-2*b@a)
    w = 1/np.maximum(chord2, 1e-10)**2
    angle = np.degrees(np.arccos(np.clip(1-chord2.min()/2, -1, 1)))
    return w/w.sum() * (1-smoothstep(angle, 18., 58.))


def build_lighting(mesh, crown, wh, captures, native_ids):
    vertices, faces, uv, uv_faces = mesh
    grid = np.maximum(8, np.rint(wh*min(1., 512/max(wh))).astype(int))
    ids, a, b = atlas_raster(uv, uv_faces, *grid)
    native_crown = crown[native_ids.clip(min=0)] & (native_ids >= 0)
    touches_crown = cv2.resize(native_crown.astype(np.float32), tuple(grid), interpolation=cv2.INTER_AREA)>0
    blocked = cv2.dilate(touches_crown.astype(np.uint8), np.ones((3,3),np.uint8)).astype(bool)
    surface = (ids >= 0) & ~crown[ids.clip(min=0)] & ~blocked
    points, normals = surface_samples(ids,a,b,surface, vertices, faces, primary_normals(vertices, faces))
    fields = []
    for c in captures.values():
        trust = smoothstep(c.head_distance, 3, 10)*c.sampled_surface*~c.reserved
        residual = np.clip(c.photo.astype(np.float32)-c.original_render, -60, 60)
        blur = lambda im: cv2.GaussianBlur(im, (0,0), 13., borderType=cv2.BORDER_CONSTANT)
        mass = blur(trust)
        bias = blur(residual*trust[...,None])/np.maximum(mass[...,None], 1e-6)
        xy, weight = support(points, normals, c)
        visible = smoothstep(weight, 0, .45)*smoothstep(remap_field(mass, xy), .08, .45)
        # A hard edge in a lighting residual reads as texture on the model silhouette.
        observed = (c.sampled_surface & (c.head_distance > 3)).astype(np.uint8)
        rim = cv2.distanceTransform(observed, cv2.DIST_L2, 5)
        visible *= smoothstep(remap_field(rim, xy), 4, 20)
        field = np.zeros((*ids.shape, 3), np.float32)
        field[surface] = .82*remap_field(bias, xy)*visible[:,None]
        field = cv2.GaussianBlur(field,(0,0),2.5)
        field[~surface] = 0
        fields.append(np.rint(field).clip(-48,48).astype(np.int8))
    return fields


def sample_field(field, xy, wh):
    size = np.array(field.shape[1::-1], np.float32)
    maps = (xy+.5)*size/wh.astype(np.float32)-.5
    return cv2.remap(field.astype(np.float32), maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def bake_priority(atlas, field, wh, native_ids):
    out = atlas.copy()
    for y in range(0, atlas.shape[0], 96):
        rows = np.s_[y:y+96]
        yy, xx = np.indices(native_ids[rows].shape, dtype=np.float32)
        d = sample_field(field, np.dstack((xx,yy+y)), wh)
        on = native_ids[rows] >= 0
        out[rows][on] = np.rint(atlas[rows][on]+d[on]).clip(0,255).astype(np.uint8)
    return out


def run(base):
    root = Path(__file__).resolve().parents[1]
    data = root/"case9"
    photos = data/"photos"
    output = base.parent/"photo_lighting"
    if base.name != "v5" or not base.is_dir():
        raise ValueError("--model must point to the v5 directory of a completed standalone build")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}")
    atlas, mesh, crown = original_scene(base)
    wh = np.array(atlas.shape[1::-1])
    caps = capture_inputs(base, data, atlas, mesh, crown)
    native_ids = atlas_raster(mesh[2],mesh[3],*wh)[0]
    fields = build_lighting(mesh, crown, wh, caps, native_ids)
    # Match the V5 viewer normalization: the centre of its frontal, oriented bounding box.
    pose = np.asarray(caps["F"].record["world_to_camera"])
    front = mesh[0]@pose[:3,:3].T+pose[:3,3]
    center = ((front.min(axis=0)+front.max(axis=0))/2-pose[:3,3])@pose[:3,:3]
    def direction(rec):
        p = np.asarray(rec["world_to_camera"])
        return -p[:3,3]@p[:3,:3]-center
    directions = np.array([direction(c.record) for c in caps.values()])
    shot = json.loads((base/"review_camera.json").read_text())
    weights = {v: camera_weights(direction(c.record), directions) for v,c in caps.items()}
    weights["marked"] = camera_weights(direction(shot), directions)
    def angular_render(v, xy, visible, rgb):
        field = np.einsum("i,ihwc->hwc", weights[v], fields)
        change = sample_field(field, xy, wh)
        result = rgb.copy()
        result[visible] = np.rint(rgb[visible]+change[visible]).clip(0,255).astype(np.uint8)
        return result
    with TemporaryDirectory(prefix=".v5-lighting-", dir=output.parent) as tmp:
        work = Path(tmp)
        scene = work/"result"
        scene.mkdir()
        Image.fromarray((np.concatenate(fields, axis=1).astype(int)+128).astype(np.uint8)).save(scene/"appearance.png")
        for name in ("head.obj", "head.mtl"):
            shutil.copyfile(base/name, work/name)
        native_crown = (native_ids >= 0) & crown[native_ids.clip(min=0)]
        masks = {v: {"changed": 0} for v in VIEWS}
        tex_sha, render_diff = {}, {}
        for v, field in zip(VIEWS, fields):
            image = bake_priority(atlas, field, wh, native_ids)
            if not np.array_equal(atlas[native_crown], image[native_crown]):
                raise ValueError(f"{v}: lighting leaked into inferred crown triangles")
            masks[v]["changed"] = int(np.any(atlas != image, axis=2).sum())
            if not masks[v]["changed"]:
                raise ValueError(f"{v}: local lighting produced no change")
            Image.fromarray(image).save(work/"head.png", compress_level=3)
            write_package(work)
            os.rename(work/"head_textured.zip", scene/f"photo_{v}.zip")
            os.rename(work/"head.png", work/f"{v}.png")
            tex_sha[v] = digest(work/f"{v}.png")
            c = caps[v]
            visible = np.isfinite(c.depth)
            exact = filtered_render(mip_chain(image), c.uv_xy, visible)
            approx = angular_render(v, c.uv_xy, visible, c.original_render)
            render_diff[v] = float(np.abs(exact.astype(float)-approx)[c.regions["face"]].mean())
            del image
        def levels(v):
            with Image.open(work/f"{v}.png") as im:
                return mip_chain(np.array(im))
        stats = comparisons(scene, photos, mesh, wh, caps, mip_chain(atlas), levels)
        seam_dir = scene/"lighting_audit"
        audit(base, base, photos, data/"head_rois.json", base/"review_camera.json", seam_dir,
              base/"texture_report.json", ("V5", "Angular light", "Photo reference"), angular_render)
        seam = json.loads((seam_dir/"seam_comparison.json").read_text())
        gates = {}
        for v in VIEWS:
            for area in ("head", "face", "face_reserved"):
                r = stats[v][area]
                gates[v+"_"+area] = all(r["angle"][k] < .90*r["V5"][k] for k in ("rgb_mae", "delta_E76"))
            r = stats[v]["native_cheek"]
            gates[v+"_native"] = r["angle"]["rgb_mae"] <= r["V5"]["rgb_mae"]+.5
            gates[v+"_portable_matches_display"] = render_diff[v] < .65
            gates[v+"_detail"] = seam[v]["head"]["detail_correlation"][1] >= seam[v]["head"]["detail_correlation"][0]-.01
        mark = seam["marked"]["user_marked_cheek"]
        gates["marked_detail"] = mark["detail_correlation"][1] >= .985
        gates["marked_stripe"] = mark["band_residual"][1] <= .8 and seam["marked"]["surrounding_15px"]["band_residual"][1] <= 1.35
        report = {"method": "Three low-frequency UV lighting residuals, not three reprojected photographs. Only camera-specific color changes; the native V5 detail is never switched or blended. Mean original-capture residual masked before a 13-working-pixel Gaussian. Retain 82%, taper 4-20 px from the observed mesh rim, smooth over 2.5 control texels, max channel shift 48/255. No fourth-view validation.",
                  "dimensions": fields[0].shape[1::-1], "views": stats, "gates": gates, "passes": all(gates.values()),
                  "angular_weights": {v:w.tolist() for v,w in weights.items()}, "fade_degrees": [18,58],
                  "native_variants": masks, "portable_atlas_sha256": tex_sha, "display_vs_portable_face_mae": render_diff,
                  "sources_sha256": {v:digest(photos/f"{v}_img_cross.jpg") for v in VIEWS},
                  "v5_sha256": {f:digest(base/f) for f in ("head.obj","head.mtl","head.png","mesh.npz","camera.json")},
                  "lighting_sha256": digest(scene/"appearance.png")}
        (scene/"appearance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if not report["passes"]:
            raise ValueError(f"Lighting failed acceptance: {[name for name, passed in gates.items() if not passed]}")
        shutil.copyfile(root/"web/compare.html", scene/"viewer.html")
        shutil.copyfile(root/"web/photo_appearance.js", scene/"photo_appearance.js")
        scene.rename(output)
    print("Lighting gates:", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    run(args.model.resolve())
